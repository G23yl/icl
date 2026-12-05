from __future__ import annotations

import torch
import torch.nn as nn

from simpleicl.utils.logging_config import get_logger

from .action_dit import ActionDiT
from .fastwam import FastWAM
from .helpers.loader import load_wan22_ti2v_5b_components
from .mot1 import MoT1
from .schedulers.scheduler_continuous import WanContinuousFlowMatchScheduler
from .wan_video_dit import RMSNorm, flash_attention, precompute_freqs_cis_3d, rope_apply


logger = get_logger(__name__)


class JepaVisualCrossAttention(nn.Module):
    """Cross-attention with 3D RoPE on visual keys; queries have no coordinates."""

    def __init__(self, hidden_dim: int, num_heads: int):
        super().__init__()
        self.num_heads = num_heads
        self.q_proj = nn.Linear(hidden_dim, hidden_dim)
        self.k_proj = nn.Linear(hidden_dim, hidden_dim)
        self.v_proj = nn.Linear(hidden_dim, hidden_dim)
        self.o_proj = nn.Linear(hidden_dim, hidden_dim)
        self.norm_q = RMSNorm(hidden_dim, eps=1e-6)
        self.norm_k = RMSNorm(hidden_dim, eps=1e-6)

    def forward(self, q, x, freqs):
        q = self.norm_q(self.q_proj(q))
        k = self.norm_k(self.k_proj(x))
        v = self.v_proj(x)
        k = rope_apply(k, freqs, self.num_heads)
        x = flash_attention(q=q, k=k, v=v, num_heads=self.num_heads)
        return self.o_proj(x)


class JepaQFormerBlock(nn.Module):
    """Query-only Q-Former block: self-attention, visual cross-attention, FFN.

    Uses pre-norm residual layers, as in the existing FastWAM Q-Former.
    This borrows the BLIP-2 query architecture without its text stream or weights.
    """

    def __init__(
        self,
        hidden_dim: int,
        num_heads: int,
        ffn_ratio: int = 4,
        has_cross_attention: bool = True,
    ):
        super().__init__()
        self.has_cross_attention = has_cross_attention
        self.norm1 = nn.LayerNorm(hidden_dim)
        self.self_attn = nn.MultiheadAttention(hidden_dim, num_heads, batch_first=True)
        if self.has_cross_attention:
            self.norm2 = nn.LayerNorm(hidden_dim)
            self.cross_attn = JepaVisualCrossAttention(hidden_dim, num_heads)
        self.norm3 = nn.LayerNorm(hidden_dim)
        self.ffn = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim * ffn_ratio),
            nn.GELU(),
            nn.Linear(hidden_dim * ffn_ratio, hidden_dim),
        )

    def forward(
        self,
        query_tokens: torch.Tensor,
        visual_tokens: torch.Tensor,
        freqs: torch.Tensor,
    ) -> torch.Tensor:
        h = self.norm1(query_tokens)
        query_tokens = query_tokens + self.self_attn(h, h, h, need_weights=False)[0]

        if self.has_cross_attention:
            h = self.norm2(query_tokens)
            query_tokens = query_tokens + self.cross_attn(h, visual_tokens, freqs)
        return query_tokens + self.ffn(self.norm3(query_tokens))


class JepaFeatureResampler(nn.Module):
    """Project V-JEPA features and resample them into 128 memory tokens."""

    def __init__(
        self,
        feature_dim: int = 1024,
        memory_dim: int = 3072,
        num_queries: int = 128,
        num_layers: int = 4,
        num_heads: int = 24,
        ffn_ratio: int = 4,
        cross_attn_freq: int = 2,
        patch_size: tuple[int, int, int] = (1, 2, 2),
    ):
        super().__init__()
        self.feature_dim = feature_dim
        self.memory_dim = memory_dim
        self.num_queries = num_queries
        self.head_dim = memory_dim // num_heads
        if memory_dim % num_heads or self.head_dim < 6 or (self.head_dim // 3) % 2:
            raise ValueError(
                "3D RoPE requires even dimensions for each coordinate axis"
            )
        self.input_projection = nn.Conv3d(
            feature_dim, memory_dim, kernel_size=patch_size, stride=patch_size
        )
        self.query_tokens = nn.Parameter(torch.randn(1, num_queries, memory_dim) * 0.02)
        self.blocks = nn.ModuleList(
            [
                JepaQFormerBlock(
                    hidden_dim=memory_dim,
                    num_heads=num_heads,
                    ffn_ratio=ffn_ratio,
                    has_cross_attention=(layer_index % cross_attn_freq == 0),
                )
                for layer_index in range(num_layers)
            ]
        )
        self.output_norm = nn.LayerNorm(memory_dim)

        # Keep complex frequency tables outside dtype conversions, as Wan does.
        self.rope_frequencies = precompute_freqs_cis_3d(self.head_dim)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        if features.ndim != 5:
            raise ValueError(
                "human_vjepa_features must have shape [B,T,H,W,D], "
                f"got {tuple(features.shape)}"
            )
        b, t, h, w, d = features.shape
        if d != self.feature_dim:
            raise ValueError(
                f"V-JEPA feature width must be {self.feature_dim}, got {d}"
            )

        x = features.permute(0, 4, 1, 2, 3).contiguous()
        x = self.input_projection(x.to(dtype=self.input_projection.weight.dtype))
        t, h, w = x.shape[2:]
        x = x.flatten(2).transpose(1, 2).contiguous()
        freqs_t = self.rope_frequencies[0][:t]
        freqs_h = self.rope_frequencies[1][:h]
        freqs_w = self.rope_frequencies[2][:w]
        freqs = (
            torch.cat(
                [
                    freqs_t[:, None, None, :].expand(t, h, w, -1),
                    freqs_h[None, :, None, :].expand(t, h, w, -1),
                    freqs_w[None, None, :, :].expand(t, h, w, -1),
                ],
                dim=-1,
            )
            .reshape(t * h * w, 1, -1)
            .to(x.device)
        )

        q = self.query_tokens.expand(b, -1, -1).to(dtype=x.dtype)
        for block in self.blocks:
            q = block(q, x, freqs)

        return self.output_norm(q)


class JepaFastWAM(FastWAM):
    """FastWAM with a V-JEPA resampler and gated demo attention."""

    def __init__(self, video_expert, *, jepa_resampler: nn.Module, **kwargs):
        video_expert.jepa_resampler = jepa_resampler
        super().__init__(video_expert=video_expert, **kwargs)
        self.mot = self.dit

    @classmethod
    def from_wan22_pretrained(
        cls,
        *,
        device: str = "cuda",
        torch_dtype: torch.dtype = torch.bfloat16,
        model_id: str = "Wan-AI/Wan2.2-TI2V-5B",
        tokenizer_model_id: str = "Wan-AI/Wan2.1-T2V-1.3B",
        tokenizer_max_len: int = 512,
        load_text_encoder: bool = True,
        proprio_dim: int | None = None,
        redirect_common_files: bool = True,
        video_dit_config: dict,
        action_dit_config: dict,
        action_dit_pretrained_path: str | None = None,
        skip_dit_load_from_pretrain: bool = False,
        mot_checkpoint_mixed_attn: bool = True,
        jepa_resampler_config: dict,
        video_train_shift: float = 5.0,
        video_infer_shift: float = 5.0,
        video_num_train_timesteps: int = 1000,
        action_train_shift: float = 5.0,
        action_infer_shift: float = 5.0,
        action_num_train_timesteps: int = 1000,
        loss_lambda_video: float = 1.0,
        loss_lambda_action: float = 1.0,
    ) -> JepaFastWAM:
        components = load_wan22_ti2v_5b_components(
            device=device,
            torch_dtype=torch_dtype,
            model_id=model_id,
            tokenizer_model_id=tokenizer_model_id,
            tokenizer_max_len=tokenizer_max_len,
            redirect_common_files=redirect_common_files,
            dit_config=video_dit_config,
            skip_dit_load_from_pretrain=skip_dit_load_from_pretrain,
            load_text_encoder=load_text_encoder,
        )
        action_expert = ActionDiT.from_pretrained(
            action_dit_config=action_dit_config,
            action_dit_pretrained_path=action_dit_pretrained_path,
            skip_dit_load_from_pretrain=skip_dit_load_from_pretrain,
            device=device,
            torch_dtype=torch_dtype,
        )
        if len(action_expert.blocks) != len(components.dit.blocks):
            raise ValueError(
                "ActionDiT and video DiT must have the same number of layers"
            )
        if (
            action_expert.num_heads != components.dit.num_heads
            or action_expert.attn_head_dim != components.dit.attn_head_dim
        ):
            raise ValueError("ActionDiT and video DiT attention head layout must match")

        mot = MoT1(
            {"video": components.dit, "action": action_expert},
            memory_dim=jepa_resampler_config["memory_dim"],
            demo_inner_dim=jepa_resampler_config["memory_dim"],
            demo_heads=jepa_resampler_config["num_heads"],
            mot_checkpoint_mixed_attn=mot_checkpoint_mixed_attn,
        )
        jepa_resampler = JepaFeatureResampler(**jepa_resampler_config).to(
            device=device, dtype=torch_dtype
        )

        model = cls(
            video_expert=components.dit,
            action_expert=action_expert,
            mot=mot,
            vae=components.vae,
            text_encoder=components.text_encoder,
            tokenizer=components.tokenizer,
            text_dim=int(video_dit_config["text_dim"]),
            proprio_dim=proprio_dim,
            device=device,
            torch_dtype=torch_dtype,
            video_train_shift=video_train_shift,
            video_infer_shift=video_infer_shift,
            video_num_train_timesteps=video_num_train_timesteps,
            action_train_shift=action_train_shift,
            action_infer_shift=action_infer_shift,
            action_num_train_timesteps=action_num_train_timesteps,
            loss_lambda_video=loss_lambda_video,
            loss_lambda_action=loss_lambda_action,
            jepa_resampler=jepa_resampler,
        )
        model.model_paths = {
            "video_dit": components.dit_path,
            "vae": components.vae_path,
            "text_encoder": components.text_encoder_path,
            "tokenizer": components.tokenizer_path,
        }
        return model

    def build_inputs(self, sample, tiled: bool = False):
        human_vjepa_features = sample.get("human_vjepa_features")
        if human_vjepa_features is None:
            raise ValueError(
                "JepaFastWAM requires sample['human_vjepa_features']; "
                "enable ICL and V-JEPA feature loading in the dataset configuration."
            )
        inputs = super().build_inputs(sample, tiled=tiled)
        inputs["human_vjepa_features"] = human_vjepa_features.to(
            device=self.device,
            dtype=self.torch_dtype,
            non_blocking=True,
        )
        return inputs

    def encode_demo(self, human_vjepa_features: torch.Tensor) -> torch.Tensor:
        return self.video_expert.jepa_resampler(human_vjepa_features)

    def training_loss(self, sample, tiled: bool = False):
        inputs = self.build_inputs(sample, tiled=tiled)
        demo_memory = self.encode_demo(inputs["human_vjepa_features"])
        input_latents = inputs["input_latents"]
        batch_size = input_latents.shape[0]
        context = inputs["context"]
        context_mask = inputs["context_mask"]
        action = inputs["action"]
        action_is_pad = inputs["action_is_pad"]
        image_is_pad = inputs["image_is_pad"]

        noise_video = torch.randn_like(input_latents)
        timestep_video = self.train_video_scheduler.sample_training_t(
            batch_size=batch_size,
            device=self.device,
            dtype=input_latents.dtype,
        )
        noisy_video_latents = self.train_video_scheduler.add_noise(
            input_latents, noise_video, timestep_video
        )
        target_video = self.train_video_scheduler.training_target(
            input_latents, noise_video, timestep_video
        )

        if inputs["first_frame_latents"] is not None:
            noisy_video_latents[:, :, :1] = inputs["first_frame_latents"]

        noise_action = torch.randn_like(action)
        timestep_action = self.train_action_scheduler.sample_training_t(
            batch_size=batch_size,
            device=self.device,
            dtype=action.dtype,
        )
        noisy_action = self.train_action_scheduler.add_noise(
            action, noise_action, timestep_action
        )
        target_action = self.train_action_scheduler.training_target(
            action, noise_action, timestep_action
        )

        video_pre = self.video_expert.pre_dit(
            x=noisy_video_latents,
            timestep=timestep_video,
            context=context,
            context_mask=context_mask,
            action=action,
            fuse_vae_embedding_in_latents=inputs["fuse_vae_embedding_in_latents"],
        )
        action_pre = self.action_expert.pre_dit(
            action_tokens=noisy_action,
            timestep=timestep_action,
            context=context,
            context_mask=context_mask,
        )

        attention_mask = self._build_mot_attention_mask(
            video_seq_len=video_pre["tokens"].shape[1],
            action_seq_len=action_pre["tokens"].shape[1],
            video_tokens_per_frame=int(video_pre["meta"]["tokens_per_frame"]),
            device=video_pre["tokens"].device,
        )
        tokens_out = self.mot(
            embeds_all={
                "video": video_pre["tokens"],
                "action": action_pre["tokens"],
            },
            attention_mask=attention_mask,
            freqs_all={
                "video": video_pre["freqs"],
                "action": action_pre["freqs"],
            },
            context_all={
                "video": {
                    "context": video_pre["context"],
                    "mask": video_pre["context_mask"],
                },
                "action": {
                    "context": action_pre["context"],
                    "mask": action_pre["context_mask"],
                },
            },
            t_mod_all={
                "video": video_pre["t_mod"],
                "action": action_pre["t_mod"],
            },
            demo_memory=demo_memory,
        )

        pred_video = self.video_expert.post_dit(tokens_out["video"], video_pre)
        pred_action = self.action_expert.post_dit(tokens_out["action"], action_pre)

        include_initial_video_step = inputs["first_frame_latents"] is None
        if inputs["first_frame_latents"] is not None:
            pred_video = pred_video[:, :, 1:]
            target_video = target_video[:, :, 1:]

        loss_video_per_sample = self._compute_video_loss_per_sample(
            pred_video=pred_video,
            target_video=target_video,
            image_is_pad=image_is_pad,
            include_initial_video_step=include_initial_video_step,
        )
        video_weight = self.train_video_scheduler.training_weight(timestep_video).to(
            loss_video_per_sample.device,
            dtype=loss_video_per_sample.dtype,
        )
        loss_video = (loss_video_per_sample * video_weight).mean()

        action_loss_element = torch.nn.functional.mse_loss(
            pred_action.float(), target_action.float(), reduction="none"
        )
        if action_is_pad is not None:
            valid_action = (~action_is_pad).to(
                device=action_loss_element.device,
                dtype=action_loss_element.dtype,
            )
            valid_action_count = valid_action.sum(dim=(1, 2))
            action_loss_per_sample = (action_loss_element * valid_action).sum(
                dim=(1, 2)
            ) / valid_action_count.clamp(min=1.0)
        else:
            action_loss_per_sample = action_loss_element.mean(dim=(1, 2))

        action_weight = self.train_action_scheduler.training_weight(timestep_action).to(
            action_loss_per_sample.device,
            dtype=action_loss_per_sample.dtype,
        )
        loss_action = (action_loss_per_sample * action_weight).mean()

        loss_total = (
            self.loss_lambda_video * loss_video + self.loss_lambda_action * loss_action
        )
        loss_dict = {
            "loss_video": self.loss_lambda_video * float(loss_video.detach().item()),
            "loss_action": self.loss_lambda_action * float(loss_action.detach().item()),
        }
        return loss_total, loss_dict

    @torch.no_grad()
    def _predict_action_noise_with_cache(
        self,
        latents_action,
        timestep_action,
        context,
        context_mask,
        video_kv_cache,
        attention_mask,
        video_seq_len,
        demo_memory,
    ):
        action_pre = self.action_expert.pre_dit(
            action_tokens=latents_action,
            timestep=timestep_action,
            context=context,
            context_mask=context_mask,
        )
        action_tokens = self.mot.forward_action_with_video_cache(
            action_tokens=action_pre["tokens"],
            action_freqs=action_pre["freqs"],
            action_t_mod=action_pre["t_mod"],
            action_context_payload={
                "context": action_pre["context"],
                "mask": action_pre["context_mask"],
            },
            video_kv_cache=video_kv_cache,
            attention_mask=attention_mask,
            video_seq_len=video_seq_len,
            demo_memory=demo_memory,
        )
        return self.action_expert.post_dit(action_tokens, action_pre)

    @torch.no_grad()
    def infer_action(
        self,
        prompt,
        input_image,
        action_horizon,
        human_vjepa_features,
        proprio=None,
        context=None,
        context_mask=None,
        num_inference_steps=10,
        sigma_shift=None,
        seed=None,
        rand_device="cpu",
        tiled=False,
    ):
        self.eval()
        human_vjepa_features = human_vjepa_features.to(
            device=self.device,
            dtype=self.torch_dtype,
            non_blocking=True,
        )
        demo_memory = self.encode_demo(human_vjepa_features)
        if input_image.ndim == 3:
            input_image = input_image.unsqueeze(0)
        input_image = input_image.to(device=self.device, dtype=self.torch_dtype)
        first_frame_latents = self._encode_input_image_latents_tensor(
            input_image,
            tiled=tiled,
        )
        if (
            prompt is not None and (context is not None or context_mask is not None)
        ) or (prompt is None and (context is None or context_mask is None)):
            raise ValueError("Provide either prompt or both context and context_mask")
        if prompt is not None:
            context, context_mask = self.encode_prompt(prompt)
        else:
            if context.ndim == 2:
                context = context.unsqueeze(0)
            if context_mask.ndim == 1:
                context_mask = context_mask.unsqueeze(0)
            context = context.to(device=self.device, dtype=self.torch_dtype)
            context_mask = context_mask.to(device=self.device, dtype=torch.bool)
        if proprio is not None:
            if proprio.ndim == 1:
                proprio = proprio.unsqueeze(0)
            proprio = proprio.to(device=self.device, dtype=self.torch_dtype)
            context, context_mask = self._append_proprio_to_context(
                context,
                context_mask,
                proprio,
            )

        action_generator = (
            None
            if seed is None
            else torch.Generator(device=rand_device).manual_seed(seed)
        )
        latents_action = torch.randn(
            (1, action_horizon, self.action_expert.action_dim),
            generator=action_generator,
            device=rand_device,
            dtype=torch.float32,
        ).to(device=self.device, dtype=self.torch_dtype)

        timestep_video = torch.zeros(
            (1,),
            device=self.device,
            dtype=first_frame_latents.dtype,
        )
        video_pre = self.video_expert.pre_dit(
            x=first_frame_latents,
            timestep=timestep_video,
            context=context,
            context_mask=context_mask,
            action=None,
            fuse_vae_embedding_in_latents=True,
        )
        video_seq_len = video_pre["tokens"].shape[1]
        attention_mask = self._build_mot_attention_mask(
            video_seq_len=video_seq_len,
            action_seq_len=action_horizon,
            video_tokens_per_frame=video_pre["meta"]["tokens_per_frame"],
            device=self.device,
        )
        video_kv_cache = self.mot.prefill_video_cache(
            video_tokens=video_pre["tokens"],
            video_freqs=video_pre["freqs"],
            video_t_mod=video_pre["t_mod"],
            video_context_payload={
                "context": video_pre["context"],
                "mask": video_pre["context_mask"],
            },
            video_attention_mask=attention_mask[:video_seq_len, :video_seq_len],
            demo_memory=demo_memory,
        )

        timesteps_action, deltas_action = (
            self.infer_action_scheduler.build_inference_schedule(
                num_inference_steps=num_inference_steps,
                device=self.device,
                dtype=latents_action.dtype,
                shift_override=sigma_shift,
            )
        )
        for timestep_action, delta_action in zip(timesteps_action, deltas_action):
            pred_action = self._predict_action_noise_with_cache(
                latents_action=latents_action,
                timestep_action=timestep_action.reshape(1),
                context=context,
                context_mask=context_mask,
                video_kv_cache=video_kv_cache,
                attention_mask=attention_mask,
                video_seq_len=video_seq_len,
                demo_memory=demo_memory,
            )
            latents_action = self.infer_action_scheduler.step(
                pred_action,
                delta_action,
                latents_action,
            )
        return {"action": latents_action[0].float().cpu()}

    def save_checkpoint(self, path, optimizer=None, step=None):
        # MoT owns both experts, their demo attention, and the JEPA resampler.
        payload = {"mot": self.mot.state_dict()}
        if self.proprio_encoder is not None:
            payload["proprio_encoder"] = self.proprio_encoder.state_dict()
        if optimizer is not None:
            payload["optimizer"] = optimizer.state_dict()
        if step is not None:
            payload["step"] = step
        torch.save(payload, path)

    def load_checkpoint(self, path, optimizer=None, load_action_expert=True):
        payload = torch.load(path, map_location="cpu", weights_only=True)
        if load_action_expert:
            self.mot.load_state_dict(payload["mot"], strict=True)
        else:
            # Match the trainer's video-only weight initialization path.
            logger.info(
                "Loaded only video expert from checkpoint %s (load_action_expert=False); "
                "action expert weights remain unchanged.",
                path,
            )
            video_prefix = "mixtures.video."
            video_state = {
                name[len(video_prefix) :]: value
                for name, value in payload["mot"].items()
                if name.startswith(video_prefix)
            }
            self.video_expert.load_state_dict(video_state, strict=True)

        if self.proprio_encoder is not None:
            self.proprio_encoder.load_state_dict(
                payload["proprio_encoder"], strict=True
            )
        if optimizer is not None:
            optimizer.load_state_dict(payload["optimizer"])
        return payload
