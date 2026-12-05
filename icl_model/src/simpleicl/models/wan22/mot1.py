from __future__ import annotations

from typing import Dict, Optional

import torch
import torch.nn as nn

from .mot import MoT
from .wan_video_dit import flash_attention, modulate, rope_apply


class DemoCrossAttention(nn.Module):
    """Expert-width query attends to the shared 128-token JEPA memory."""

    def __init__(
        self,
        hidden_dim: int,
        memory_dim: int = 512,
        inner_dim: int = 512,
        heads: int = 8,
    ):
        super().__init__()
        if inner_dim % heads:
            raise ValueError("demo attention inner_dim must be divisible by heads")
        self.heads = heads
        self.head_dim = inner_dim // heads
        self.norm_q = nn.LayerNorm(hidden_dim)
        self.norm_k = nn.LayerNorm(memory_dim)
        self.q = nn.Linear(hidden_dim, inner_dim, bias=False)
        self.k = nn.Linear(memory_dim, inner_dim, bias=False)
        self.v = nn.Linear(memory_dim, inner_dim, bias=False)
        self.o = nn.Linear(inner_dim, hidden_dim, bias=False)
        self.gate = nn.Parameter(torch.zeros(()))

    def forward(self, hidden: torch.Tensor, memory: torch.Tensor) -> torch.Tensor:
        # The frozen JEPA encoder/resampler may emit fp32 even when the policy
        # experts (and these projections) are bf16. LayerNorm requires its input
        # dtype to match its parameters, so align each stream at this boundary.
        hidden_dtype = hidden.dtype
        q_input = hidden.to(dtype=self.norm_q.weight.dtype)
        memory = memory.to(device=self.norm_k.weight.device, dtype=self.norm_k.weight.dtype)
        q = self.q(self.norm_q(q_input))
        normalized_memory = self.norm_k(memory)
        k = self.k(normalized_memory)
        v = self.v(normalized_memory)
        delta = flash_attention(q, k, v, num_heads=self.heads)
        update = self.o(delta).to(dtype=hidden_dtype)
        return hidden + torch.tanh(self.gate).to(hidden_dtype) * update


class MoT1(MoT):
    """MoT variant with an independent gated demonstration attention per expert/layer."""

    def __init__(
        self,
        mixtures: Dict[str, nn.Module],
        memory_dim: int = 512,
        demo_inner_dim: int = 512,
        demo_heads: int = 8,
        mot_checkpoint_mixed_attn: bool = True,
    ):
        super().__init__(mixtures, mot_checkpoint_mixed_attn=mot_checkpoint_mixed_attn)
        self.mot_checkpoint_mixed_attn = bool(mot_checkpoint_mixed_attn)
        self.memory_dim = int(memory_dim)
        self.demo_layer_indices = list(range(2, self.num_layers, 3))
        self.demo_layer_to_module = {
            layer_index: module_index
            for module_index, layer_index in enumerate(self.demo_layer_indices)
        }
        for expert in self.mixtures.values():
            expert.demo_cross_attn = nn.ModuleList(
                [
                    DemoCrossAttention(
                        expert.hidden_dim, memory_dim, demo_inner_dim, demo_heads
                    )
                    for _ in self.demo_layer_indices
                ]
            )

    def _post(
        self,
        name,
        layer_idx,
        block,
        residual_x,
        mixed_attn_out,
        gate_msa,
        shift_mlp,
        scale_mlp,
        gate_mlp,
        context_payload,
        demo_memory,
    ):
        x = block.gate(residual_x, gate_msa, block.self_attn.o(mixed_attn_out))
        if context_payload is not None and context_payload.get("context") is not None:
            context = context_payload["context"]
            mask = context_payload.get("mask")
            if mask is not None and mask.dim() == 3:
                mask = mask.unsqueeze(1)
            x = x + block.cross_attn(block.norm3(x), context, ctx_mask=mask)
        if demo_memory is None:
            raise ValueError("MoT1 requires the encoded demonstration memory")
        if layer_idx in self.demo_layer_to_module:
            demo_module_index = self.demo_layer_to_module[layer_idx]
            x = self.mixtures[name].demo_cross_attn[demo_module_index](x, demo_memory)
        x = block.gate(
            x, gate_mlp, block.ffn(modulate(block.norm2(x), shift_mlp, scale_mlp))
        )
        return x

    def forward(
        self,
        embeds_all,
        attention_mask,
        freqs_all,
        context_all,
        t_mod_all,
        demo_memory: torch.Tensor,
    ):
        # Keep the established MoT execution, with its post-block hook extended.
        if demo_memory.ndim != 3 or demo_memory.shape[1] != 128:
            raise ValueError(
                f"demo_memory must be [B,128,D], got {tuple(demo_memory.shape)}"
            )
        tokens_all = dict(embeds_all)
        for layer_idx in range(self.num_layers):
            qs, ks, vs, records, lens = [], [], [], {}, []
            for name in self.expert_order:
                expert = self.mixtures[name]
                block = expert.blocks[layer_idx]
                x = tokens_all[name]
                shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = (
                    self._split_modulation(block, t_mod_all[name])
                )
                attn_input = modulate(block.norm1(x), shift_msa, scale_msa)
                q = block.self_attn.norm_q(block.self_attn.q(attn_input))
                k = block.self_attn.norm_k(block.self_attn.k(attn_input))
                v = block.self_attn.v(attn_input)

                q = rope_apply(q, freqs_all[name], block.num_heads)
                k = rope_apply(k, freqs_all[name], block.num_heads)
                qs.append(q)
                ks.append(k)
                vs.append(v)
                lens.append(x.shape[1])
                records[name] = (block, x, gate_msa, shift_mlp, scale_mlp, gate_mlp)
            mixed = self._mixed_attention(
                torch.cat(qs, 1), torch.cat(ks, 1), torch.cat(vs, 1), attention_mask
            )
            offset = 0
            for name, length in zip(self.expert_order, lens):
                block, x, gate_msa, shift_mlp, scale_mlp, gate_mlp = records[name]
                end = offset + length
                tokens_all[name] = self._post(
                    name,
                    layer_idx,
                    block,
                    x,
                    mixed[:, offset:end],
                    gate_msa,
                    shift_mlp,
                    scale_mlp,
                    gate_mlp,
                    context_all.get(name),
                    demo_memory,
                )
                offset = end
        return tokens_all

    def prefill_video_cache(
        self,
        video_tokens,
        video_freqs,
        video_t_mod,
        video_context_payload,
        video_attention_mask,
        demo_memory: torch.Tensor,
    ):
        x = video_tokens
        caches = []
        expert = self.mixtures["video"]
        for layer_idx, block in enumerate(expert.blocks):
            shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = (
                self._split_modulation(block, video_t_mod)
            )
            inp = modulate(block.norm1(x), shift_msa, scale_msa)
            q = block.self_attn.norm_q(block.self_attn.q(inp))
            k = block.self_attn.norm_k(block.self_attn.k(inp))
            v = block.self_attn.v(inp)
            from .wan_video_dit import rope_apply

            q = rope_apply(q, video_freqs, block.num_heads)
            k = rope_apply(k, video_freqs, block.num_heads)
            mixed = self._mixed_attention(q, k, v, video_attention_mask)
            x = self._post(
                "video",
                layer_idx,
                block,
                x,
                mixed,
                gate_msa,
                shift_mlp,
                scale_mlp,
                gate_mlp,
                video_context_payload,
                demo_memory,
            )
            caches.append({"k": k, "v": v})
        return caches

    def forward_action_with_video_cache(
        self,
        action_tokens,
        action_freqs,
        action_t_mod,
        action_context_payload,
        video_kv_cache,
        attention_mask,
        video_seq_len,
        demo_memory: torch.Tensor,
    ):
        x = action_tokens
        expert = self.mixtures["action"]
        total = video_seq_len + x.shape[1]
        action_mask = attention_mask[video_seq_len:total, :total]
        for layer_idx, block in enumerate(expert.blocks):
            shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = (
                self._split_modulation(block, action_t_mod)
            )
            inp = modulate(block.norm1(x), shift_msa, scale_msa)
            q = block.self_attn.norm_q(block.self_attn.q(inp))
            k = block.self_attn.norm_k(block.self_attn.k(inp))
            v = block.self_attn.v(inp)

            q = rope_apply(q, action_freqs, block.num_heads)
            k = torch.cat(
                [
                    video_kv_cache[layer_idx]["k"],
                    rope_apply(k, action_freqs, block.num_heads),
                ],
                dim=1,
            )
            v = torch.cat([video_kv_cache[layer_idx]["v"], v], dim=1)
            mixed = self._mixed_attention(q, k, v, action_mask)
            x = self._post(
                "action",
                layer_idx,
                block,
                x,
                mixed,
                gate_msa,
                shift_mlp,
                scale_mlp,
                gate_mlp,
                action_context_payload,
                demo_memory,
            )
        return x
