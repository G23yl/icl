"""Opt-in SimpleICL inference attention diagnostics (not causal attribution).

Usage: SIMPLEICL_ATTN_MAP_DIR=runs/attention python <your inference runner> ...
Each infer/infer_joint/infer_action call writes a unique directory. Optional kwargs
attention_label='episode_001_replan_002' and attention_video=<path or RGB tensor
[B,3,T,H,W] in [-1,1]> are consumed by the wrapper, not by the model. Alternatively
set SIMPLEICL_ATTN_VIDEO_PATH to the *same sampled demo* used for conditioning.
SimpleICL gets full rollout plus direct DiT maps. Other model types get direct
DiT maps only (no Q-Former capture, rollout, summaries or overlays). The same env
switch enables both modes. Training forward never installs observers. Disabled
mode imports no plotting libraries and computes no attention diagnostics.

Direct DiT cross-attention: cross_attention.npz retains [B,query,key] per layer,
with heads and calls averaged; PNGs are under cross_attention/. Different shapes
or demo slices form separate layouts. Full-context probabilities are not renormalized.
These matrices add CPU memory proportional to all layers' query-by-context sizes.

For rollout, all heads, queries, layer calls and denoising steps are averaged (including nested
infer_action verification inside infer_joint). Video prefill is included once when
cached. stats.npz contains float32 per-head key means, entropy (nats), peak, top-5
mass and absolute selected-demo mass; manifest.json describes counts and shapes.
Rollout heatmaps are CONDITIONAL WITHIN DEMO, not absolute model reliance. They
use equal residual/attention branches, ignore FFN/value projections and MoT mixed
self-attention, and uniformly distribute Conv3d patch mass over receptive fields.
Video alignment uses linear time interpolation, not an exact VAE receptive field;
overlays play at 10 fps (diagnostic playback, not source timing). For batches, only
sample zero receives the supplied video overlay; all samples receive map/stat files.
PNG/MP4 rendering requires matplotlib, Pillow, imageio and imageio-ffmpeg. Collection
can be expensive: scores are recomputed from actual normalized Q/K in float32,
query-chunked (128), and head-mean QFormer matrices are retained on CPU.
"""
from functools import wraps
import os


def visualize_inference(fn):
    @wraps(fn)
    def wrapped(self, *args, **kwargs):
        video = kwargs.pop("attention_video", None)
        label = kwargs.pop("attention_label", fn.__name__)
        root = os.environ.get("SIMPLEICL_ATTN_MAP_DIR")
        if not root:
            return fn(self, *args, **kwargs)
        if getattr(self, "_attention_visualization_active", False):
            return fn(self, *args, **kwargs)
        collector = AttentionVisualizationCollector(self, root, label, video)
        self._attention_visualization_active = True
        try:
            with collector:
                result = fn(self, *args, **kwargs)
            collector.save()
            return result
        finally:
            del self._attention_visualization_active
    return wrapped


def summarize_attention(q, k, heads, mask=None, selected=None, matrix=False, chunk_size=128):
    """Match flash_attention's SDPA scale/mask; inputs are normalized [B,L,H*D]."""
    import torch
    q = q.detach().float().unflatten(-1, (heads, -1)).transpose(1, 2)
    k = k.detach().float().unflatten(-1, (heads, -1)).transpose(1, 2)
    # Preserve SDPA broadcasting exactly (including native [B,Q,K] masks).
    b, h, n, d = q.shape
    key = torch.zeros(b, h, k.shape[-2], device=q.device)
    metrics = torch.zeros(b, h, 4, device=q.device)
    matrices = []
    for start in range(0, n, chunk_size):
        scores = q[:, :, start:start + chunk_size] @ k.transpose(-1, -2) * d ** -0.5
        if mask is not None:
            m = mask if mask.shape[-2] == 1 else mask[..., start:start + chunk_size, :]
            scores = scores.masked_fill(~m, -torch.inf) if m.dtype == torch.bool else scores + m
        p = scores.softmax(-1).nan_to_num(0.0)
        key += p.sum(-2)
        metrics[..., 0] += -(p * p.clamp_min(torch.finfo(torch.float32).tiny).log()).sum((-1, -2))
        metrics[..., 1] += p.amax(-1).sum(-1)
        metrics[..., 2] += p.topk(min(5, p.shape[-1]), dim=-1).values.sum((-1, -2))
        if selected is not None:
            metrics[..., 3] += p[..., selected].sum((-1, -2))
        if matrix:
            matrices.append(p.mean(1).cpu())
    return {"key_mean": (key / n).cpu(), "metrics": (metrics / n).cpu(),
            "matrix": torch.cat(matrices, dim=1) if matrices else None}


def rollout(query_weights, blocks):
    """Backward through cross residual then query-self residual, in reverse order."""
    import torch
    relevance = query_weights.float()
    patches = None
    for self_attn, cross_attn in reversed(blocks):
        if cross_attn is not None:
            contribution = (relevance.unsqueeze(1) @ cross_attn).squeeze(1) * 0.5
            patches = contribution if patches is None else patches + contribution
            relevance = relevance * 0.5
        if self_attn is not None:
            relevance = (relevance + (relevance.unsqueeze(1) @ self_attn).squeeze(1)) * 0.5
    if patches is None:
        return None
    return patches / patches.sum(-1, keepdim=True).clamp_min(torch.finfo(torch.float32).tiny)


def backproject(patches, grid, latent_shape, conv):
    """Uniform receptive-field mass allocation, including stride/padding/dilation."""
    import torch
    import torch.nn.functional as F
    x = patches.reshape(-1, 1, *grid).float()
    kernel = torch.ones(1, 1, *conv.kernel_size)
    # Valid input cells per patch; padding must not swallow probability mass.
    counts = F.conv3d(torch.ones(1, 1, *latent_shape), kernel, stride=conv.stride,
                      padding=conv.padding, dilation=conv.dilation)
    base = [(grid[i] - 1) * conv.stride[i] - 2 * conv.padding[i]
            + conv.dilation[i] * (conv.kernel_size[i] - 1) + 1 for i in range(3)]
    extra = tuple(latent_shape[i] - base[i] for i in range(3))
    return F.conv_transpose3d(x / counts.clamp_min(1), kernel, stride=conv.stride,
                             padding=conv.padding, dilation=conv.dilation,
                             output_padding=extra)[:, 0]


class AttentionVisualizationCollector:
    def __init__(self, model, root, label, video=None):
        self.model, self.root, self.label = model, root, str(label)
        self.video = video if video is not None else os.environ.get("SIMPLEICL_ATTN_VIDEO_PATH")
        self.full_visualization = getattr(model.video_expert, "video_ctx_type", None) == "simpleicl"
        self.qformer = getattr(model.video_expert, "video_ctx_qformer", None) if self.full_visualization else None
        self.video_selection = None
        self.records, self.restore = {}, []
        # Keep direct DiT maps separate: nested inference can change query length.
        self.direct_maps = {}
        self.action_selection = None
        self.latent_shape = self.grid = None

    def attach(self, module, name, callback):
        existed = hasattr(module, name)
        self.restore.append((module, name, existed, getattr(module, name, None)))
        setattr(module, name, callback)

    def __enter__(self):
        try:
            self.attach(self.model.video_expert, "_attention_context_observer", self.video_context)
            self.attach(self.model.action_expert, "_attention_context_observer", self.action_context)
            if self.full_visualization and self.qformer is not None:
                self.attach(self.qformer, "_attention_geometry_observer", self.geometry)
                for i, block in enumerate(self.qformer.blocks):
                    self.observe(block.self_attn, f"qformer.{i}.self", matrix=True)
                    if block.has_cross_attn:
                        self.observe(block.cross_attn, f"qformer.{i}.cross", matrix=True)
            for source, expert in (("action", self.model.action_expert), ("video", self.model.video_expert)):
                for i, block in enumerate(expert.blocks):
                    self.observe(block.cross_attn, f"{source}.{i}.cross", source=source)
        except BaseException:
            self.__exit__(None, None, None)
            raise
        return self

    def __exit__(self, *exc):
        for module, name, existed, old in reversed(self.restore):
            if existed:
                setattr(module, name, old)
            else:
                delattr(module, name)
        self.restore.clear()

    def geometry(self, latents):
        self.latent_shape = tuple(latents.shape[-3:])
        c = self.qformer.video_ctx_embedding
        self.grid = tuple((self.latent_shape[i] + 2*c.padding[i] - c.dilation[i]*(c.kernel_size[i]-1)-1)//c.stride[i]+1 for i in range(3))

    def video_context(self, offset, count):
        self.video_selection = slice(offset, offset + count) if count else None

    def action_context(self, offset, count):
        self.action_selection = slice(offset, offset + count) if count else None

    def observe(self, module, name, matrix=False, source=None):
        def callback(q, k, mask):
            selection = (self.action_selection if source == "action" else
                         self.video_selection if source == "video" else None)
            values = summarize_attention(q, k, module.num_heads, mask, selection, matrix or source is not None)
            if source is not None:
                direct = values.pop("matrix")
                # Do not average unrelated query layouts from nested infer_action/infer_joint.
                layout = (name, tuple(direct.shape),
                          None if selection is None else (selection.start, selection.stop))
                entry = self.direct_maps.setdefault(layout, {
                    "name": name, "selected": selection, "count": 0,
                    "sum": direct.new_zeros(direct.shape),
                })
                entry["sum"] += direct
                entry["count"] += 1
            record = self.records.setdefault(name, {"count": 0, "selected": selection})
            record["count"] += 1
            for key, value in values.items():
                if value is not None:
                    if key in record:
                        record[key] += value
                    else:
                        record[key] = value
        self.attach(module, "_attention_observer", callback)

    def save(self):
        import json
        import re
        import tempfile
        from pathlib import Path
        import numpy as np
        import torch
        root = Path(self.root)
        root.mkdir(parents=True, exist_ok=True)
        folder = Path(tempfile.mkdtemp(prefix=re.sub(r"[^\w.-]", "_", self.label)[:80] + "_", dir=root))
        arrays, manifest = {}, {"label": self.label, "aggregation": "equal calls, heads and queries; includes nested verification and video prefill", "interpretation": "rollout conditional within demo, not causal attribution or absolute reliance", "metrics": ["entropy_nats", "peak", "top5_mass", "absolute_demo_mass"], "layers": {}, "latent_shape": self.latent_shape, "patch_grid": self.grid}
        for name, record in self.records.items():
            for key in ("key_mean", "metrics", "matrix"):
                if key in record:
                    record[key] /= record["count"]
                    arrays[f"{name}.{key}"] = record[key].numpy().astype(np.float32)
            s = record["selected"]
            manifest["layers"][name] = {"calls": record["count"], "demo_key_slice": [s.start, s.stop] if s else None}
        blocks = [(self.records.get(f"qformer.{i}.self", {}).get("matrix"),
                   self.records.get(f"qformer.{i}.cross", {}).get("matrix")) for i in range(len(self.qformer.blocks) if self.qformer is not None else 0)]
        maps = {}
        for source in ("action", "video"):
            weights = [r["key_mean"].mean(1)[:, r["selected"]] for n, r in self.records.items()
                       if n.startswith(source + ".") and r["selected"] is not None]
            if not weights or self.grid is None:
                continue
            weights = torch.stack(weights).mean(0)
            mass = weights.sum(-1)
            arrays[f"{source}.absolute_demo_mass"] = mass.numpy().astype(np.float32)
            manifest[f"{source}_absolute_demo_mass"] = mass.tolist()
            patches = rollout(weights / mass[:, None].clamp_min(torch.finfo(torch.float32).tiny), blocks)
            if patches is not None:
                maps[source] = backproject(patches, self.grid, self.latent_shape, self.qformer.video_ctx_embedding)
                arrays[f"{source}.conditional_latent_map"] = maps[source].numpy().astype(np.float32)
        direct_arrays = {}
        manifest["direct_cross_attention"] = []
        for index, entry in enumerate(self.direct_maps.values()):
            key = f"{entry['name']}.layout_{index}"
            direct_arrays[key] = (entry["sum"] / entry["count"]).numpy().astype(np.float32)
            selection = entry["selected"]
            manifest["direct_cross_attention"].append({
                "key": key, "source_layer": entry["name"],
                "shape": list(direct_arrays[key].shape), "calls": entry["count"],
                "demo_key_slice": [selection.start, selection.stop] if selection else None,
                "aggregation": "head mean and equal-call mean; query/key dimensions retained; no renormalization",
            })
        np.savez_compressed(folder / "cross_attention.npz", **direct_arrays)
        manifest["mode"] = "full" if self.full_visualization else "dit_only"
        if not self.full_visualization:
            manifest["interpretation"] = "direct DiT cross-attention; head/call mean; no rollout or renormalization"
        if self.full_visualization:
            np.savez_compressed(folder / "stats.npz", **arrays)
        try:
            self.render_cross_attention(folder, direct_arrays, manifest)
            if self.full_visualization:
                self.render(folder, maps, manifest)
        except Exception as exc:
            import warnings
            manifest["render_error"] = repr(exc)
            warnings.warn(f"Attention statistics saved to {folder}, rendering failed: {exc}")
        (folder / "manifest.json").write_text(json.dumps(manifest, indent=2))

    def render_cross_attention(self, folder, arrays, manifest):
        """Direct query-by-context maps, distinct from the conditional rollout."""
        import numpy as np
        from matplotlib.figure import Figure
        from matplotlib.backends.backend_agg import FigureCanvasAgg
        output = folder / "cross_attention"
        output.mkdir(exist_ok=True)
        # One probability scale per source, shared across layers/layouts/samples.
        scales = {}
        for item in manifest["direct_cross_attention"]:
            source = item["source_layer"].split(".")[0]
            scales[source] = max(scales.get(source, 0.0), float(arrays[item["key"]].max()))
        for item in manifest["direct_cross_attention"]:
            source = item["source_layer"].split(".")[0]
            item["images"] = []
            for batch, matrix in enumerate(arrays[item["key"]]):
                fig = Figure(figsize=(12, 6), layout="constrained")
                FigureCanvasAgg(fig)
                ax = fig.subplots()
                im = ax.imshow(matrix, aspect="auto", interpolation="nearest", cmap="Blues",
                               vmin=0, vmax=max(scales[source], 1e-12))
                selection = item["demo_key_slice"]
                if selection is not None:
                    start, stop = selection
                    for boundary in (start, stop):
                        if 0 < boundary < matrix.shape[1]:
                            ax.axvline(boundary - 0.5, color="#52514e", linewidth=1)
                    ax.text((start + stop - 1) / 2, 1.01, "Demo", ha="center",
                            va="bottom", transform=ax.get_xaxis_transform())
                    if stop < matrix.shape[1]:
                        ax.text((stop + matrix.shape[1] - 1) / 2, 1.01, "Text / other context",
                                ha="center", va="bottom", transform=ax.get_xaxis_transform())
                    if start:
                        ax.text((start - 1) / 2, 1.01, "Other visual context", ha="center",
                                va="bottom", transform=ax.get_xaxis_transform())
                ax.set(xlabel="Context key token index (all keys, including masked positions)",
                       ylabel="Action query token index" if source == "action" else "Video query token index (flattened time, height, width)")
                ax.set_title(f"{item['source_layer']} | sample {batch} | head mean | {item['calls']} calls averaged", pad=30)
                fig.colorbar(im, ax=ax, label="Attention probability (full-context softmax)")
                filename = f"{item['key']}.sample_{batch}.png"
                fig.savefig(output / filename, dpi=150)
                fig.clear()
                item["images"].append(f"cross_attention/{filename}")

    def render(self, folder, maps, manifest):
        import numpy as np
        from matplotlib.figure import Figure
        from matplotlib.backends.backend_agg import FigureCanvasAgg
        from matplotlib.colors import LinearSegmentedColormap
        import torch
        import torch.nn.functional as F
        # Single-hue sequential magnitude; no categorical series or rainbow.
        cmap = LinearSegmentedColormap.from_list("attention_blue", ["#eff6ff", "#2a78d6", "#173b70"])
        video = None
        if self.video is not None:
            if isinstance(self.video, (str, os.PathLike)):
                import imageio.v3 as iio
                video = iio.imread(self.video)
            else:
                v = self.video.detach().float().cpu()
                if v.ndim == 5:
                    v = v[0]
                video = ((v.permute(1, 2, 3, 0).clamp(-1, 1) + 1) * 127.5).byte().numpy()
        manifest["overlay"] = "linear temporal alignment to supplied sampled demo" if video is not None else "unavailable: no raw demo supplied"
        for source, batch_maps in maps.items():
            for b, heat in enumerate(batch_maps.numpy()):
                title = f"{source.title()} rollout · conditional within demo · sample {b}"
                fig = Figure(figsize=(10, 4), layout="constrained")
                FigureCanvasAgg(fig)
                spatial, temporal = fig.subplots(1, 2)
                im = spatial.imshow(heat.sum(0), cmap=cmap, vmin=0)
                spatial.set(xlabel="Latent width", ylabel="Latent height", title="Spatial probability (time summed)")
                fig.colorbar(im, ax=spatial, label="Conditional probability")
                temporal.plot(np.arange(len(heat)), heat.sum((1, 2)), color="#2a78d6", linewidth=2)
                temporal.set(xlabel="Latent time index", ylabel="Conditional probability", title="Temporal probability (space summed)", ylim=(0, None))
                fig.suptitle(title + f"\nAbsolute demo mass: {manifest[source + '_absolute_demo_mass'][b]:.3g}")
                fig.savefig(folder / f"{source}_{b}_summary.png", dpi=150)
                np.savetxt(folder / f"{source}_{b}_temporal.csv", np.c_[np.arange(len(heat)), heat.sum((1, 2))], delimiter=",", header="latent_time,conditional_probability", comments="")
                if video is not None and b == 0:
                    import imageio.v2 as iio
                    from PIL import Image, ImageDraw
                    resized = F.interpolate(torch.from_numpy(heat)[None, None], size=(len(video), *video.shape[1:3]), mode="trilinear", align_corners=False)[0, 0].numpy()
                    vmax = float(resized.max())
                    with iio.get_writer(folder / f"{source}_{b}_overlay.mp4", fps=10, macro_block_size=1) as writer:
                        for frame, values in zip(video, resized):
                            strength = values / vmax if vmax else values
                            color = cmap(strength)[..., :3] * 255
                            alpha = 0.55 * strength[..., None]
                            overlay = Image.fromarray(np.uint8(np.clip(frame[..., :3] * (1-alpha) + color * alpha, 0, 255)))
                            draw = ImageDraw.Draw(overlay)
                            draw.rectangle((0, 0, overlay.width, 32), fill="white")
                            draw.text((4, 2), f"{source}: conditional within demo (relative intensity)\nabsolute demo mass={manifest[source + '_absolute_demo_mass'][b]:.3g}", fill="black")
                            writer.append_data(np.asarray(overlay))
