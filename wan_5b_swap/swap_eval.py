"""
swap_eval.py — held-out validation for the Wan 5B material-transfer swap params.

Imported by BOTH train_swp.py (periodic validation) and eval_ckpt.py (baseline
numbers for an existing checkpoint), so the v4 baseline and every later phase
are produced by identical code.

Two eval modes:

  run_validation(..., mode="raw")       -> live learned params, no inference-time
                                           knobs. Measures what the MODEL learned.
  run_validation(..., mode="deployed")  -> ref_boost / sharpen_gamma / flat_max
                                           applied. Measures what SHIPS.

Track both. The gap between them is how much work the hand-tuned knobs are
doing; the goal of the phased changes is to shrink that gap.

BIN TRACKING
------------
The swap weights are per-noise-bin, so something must update CURRENT_BIN as the
sampler walks timesteps. A forward_pre_hook on pipe.dit does NOT reliably fire:
if the pipeline calls dit.forward(...) directly, or routes through
model_fn_wan_video, __call__ is bypassed and every hook is skipped. That failure
is silent -- the bin stays frozen at its initial value and every denoise step
uses one bin's weights, which makes all per-bin tuning fictional.

_install_bin_tracker patches all three plausible call paths and counts firings.
run_validation asserts the count is nonzero, so a dead tracker fails loudly
instead of producing plausible-looking garbage.
"""

import gc
import json
import os

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

import diffsynth.pipelines.wan_video as wv


# ---------------------------------------------------------------------------
# Bin tracking
# ---------------------------------------------------------------------------
def _install_bin_tracker(current_bin_ref, timestep_to_bin, pipe, counter):
    """Patch every path the pipeline might use to reach the DiT, so CURRENT_BIN
    follows the sampler's timestep. Returns the originals for restoration."""
    def _track(t):
        if t is not None:
            current_bin_ref[0] = timestep_to_bin(float(t.flatten()[0].item()))
            counter["n"] += 1

    _orig_fn = wv.model_fn_wan_video

    def _patched_fn(*a, **kw):
        _track(kw.get("timestep"))
        return _orig_fn(*a, **kw)

    wv.model_fn_wan_video = _patched_fn
    # the pipeline may have captured the function as an attribute at __init__
    for attr in ("model_fn", "model_fn_wan_video"):
        if hasattr(pipe, attr):
            setattr(pipe, attr, _patched_fn)

    # and in case it goes through dit.forward directly (bypasses all hooks)
    _orig_fwd = pipe.dit.forward

    def _patched_fwd(*a, **kw):
        t = kw.get("timestep")
        if t is None and len(a) >= 2:
            t = a[1]
        _track(t)
        return _orig_fwd(*a, **kw)

    pipe.dit.forward = _patched_fwd
    return _orig_fn, _orig_fwd


def _remove_bin_tracker(pipe, orig_fn, orig_fwd):
    """Undo _install_bin_tracker. Must run even on exception, or the patch stays
    live during subsequent training steps."""
    wv.model_fn_wan_video = orig_fn
    for attr in ("model_fn", "model_fn_wan_video"):
        if hasattr(pipe, attr):
            setattr(pipe, attr, orig_fn)
    pipe.dit.forward = orig_fwd


# ---------------------------------------------------------------------------
# Prompts must match training/inference exactly.
# ---------------------------------------------------------------------------
NEGATIVE = ("blur, low quality, static, deformed, ugly, flat, bad lighting, text, watermark, "
            "bad proportions, unnatural movement, jittery camera")
VAL_PROMPTS = [
    "A full 360 degree orbital camera rotating to the right around a sphere made of a material. "
    "Photorealistic, 3D rendering, cinematic studio lighting.",
    "A full 360 degree orbital camera rotating to the right around an object. "
    "Photorealistic, 3D rendering, high glossy reflection, cinematic studio lighting.",
    "A full 360 degree orbital camera rotating to the right around an object. "
    "Photorealistic, 3D rendering, cinematic studio lighting.",
]


# ---------------------------------------------------------------------------
# Image helpers (identical semantics to run_material_transfer.py)
# ---------------------------------------------------------------------------
def load_rgb(path, size):
    img = Image.open(path).convert("RGBA")
    bg = Image.new("RGBA", img.size, (255, 255, 255, 255))
    return Image.alpha_composite(bg, img).convert("RGB").resize(size, Image.BICUBIC)


def _fg_mask(arr):
    return arr.mean(2) < 0.9


def neutralize_mid_condition(obj_img, ref_img, strength=1.0):
    obj = np.asarray(obj_img).astype(np.float32) / 255.0
    ref = np.asarray(ref_img).astype(np.float32) / 255.0
    om, rm = _fg_mask(obj), _fg_mask(ref)
    if om.sum() < 100 or rm.sum() < 100:
        return obj_img
    gray = obj.mean(2)
    g = gray[om]
    g_n = (g - g.mean()) / (g.std() + 1e-6)
    out = obj.copy()
    for c in range(3):
        rc = ref[..., c][rm]
        out[..., c][om] = np.clip(g_n * rc.std() + rc.mean(), 0.0, 1.0)
    if strength < 1.0:
        out = strength * out + (1.0 - strength) * obj
        out[~om] = obj[~om]
    return Image.fromarray((out * 255).astype(np.uint8))


def nth_frame(folder, idx=0):
    fs = sorted(f for f in os.listdir(folder) if f.lower().endswith((".png", ".jpg", ".jpeg")))
    assert fs, f"no images in {folder}"
    return os.path.join(folder, fs[min(idx, len(fs) - 1)])


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------
def _stats(arr):
    m = _fg_mask(arr)
    if m.sum() < 100:
        return None, None, None
    g = arr.mean(2)
    gy, gx = np.gradient(g)
    ys, xs = np.where(m)
    h = max(ys.max() - ys.min(), 1)
    w = max(xs.max() - xs.min(), 1)
    return arr[m].mean(0), float(np.sqrt(gx ** 2 + gy ** 2)[m].mean() * 100), h / w


def transfer_metrics(frames, ref_img, obj_img, gt_frames=None):
    """frames: list of PIL, generated mid stream INCLUDING the conditioning frame.
    gt_frames: optional list of PIL GT material-transfer frames -> adds a direct
    pixel-space error against the intended answer.

    READ transfer_ratio AND aspect_drift TOGETHER. A high transfer_ratio with a
    large aspect_drift does not mean "material transferred well" -- it usually
    means the geometry migrated toward the reference, so the output matches the
    reference's color because it partly IS the reference. gt_rmse disambiguates:
    genuine transfer drives it down, geometry migration does not."""
    fr = np.stack([np.asarray(f).astype(np.float32) / 255.0 for f in frames[1:]])
    cols, texs, aspects = [], [], []
    for a in fr:
        c, t, asp = _stats(a)
        if c is not None:
            cols.append(c); texs.append(t); aspects.append(asp)
    if not cols:
        return {"degenerate": True}

    out_rgb = np.mean(cols, 0)
    ref_rgb, ref_tex, ref_aspect = _stats(np.asarray(ref_img).astype(np.float32) / 255.0)
    obj_rgb, _, obj_aspect = _stats(np.asarray(obj_img).astype(np.float32) / 255.0)
    d_ref = float(np.linalg.norm(out_rgb - ref_rgb))
    d_obj = float(np.linalg.norm(out_rgb - obj_rgb))
    aspects = np.array(aspects)
    drift = float(aspects[-1] - aspects[0]) if len(aspects) > 1 else 0.0
    out_tex = float(np.mean(texs))

    m = {
        "transfer_ratio": round(d_obj / (d_ref + d_obj + 1e-6), 4),
        "dist_to_ref": round(d_ref, 4),
        "dist_to_obj": round(d_obj, 4),
        "texture_ratio": round(out_tex / (ref_tex + 1e-6), 4),   # 1.0 = matches ref texture energy
        "out_texture_energy": round(out_tex, 3),
        "ref_texture_energy": round(ref_tex, 3),
        "aspect_drift": round(drift, 4),
        "obj_aspect_ratio": round(float(obj_aspect), 3),
        "ref_aspect_ratio": round(float(ref_aspect), 3),
        "shape_warning": bool(abs(drift) > 0.3),
        # a validation item whose object is already spherical cannot detect shape
        # drift at all -- flag it so it is not mistaken for a passing result
        "shape_test_valid": bool(abs(float(obj_aspect) - 1.0) > 0.25),
    }

    if gt_frames is not None:
        n = min(len(fr), len(gt_frames))
        gt = np.stack([np.asarray(g).astype(np.float32) / 255.0 for g in gt_frames[:n]])
        m["gt_rmse"] = round(float(np.sqrt(((fr[:n] - gt) ** 2).mean())), 4)
        gt_cols = [c for c, _, _ in (_stats(a) for a in gt) if c is not None]
        if gt_cols:
            m["gt_color_l2"] = round(float(np.linalg.norm(out_rgb - np.mean(gt_cols, 0))), 4)
    return m


def aggregate(per_item):
    """Mean across items for scalar metrics; worst-case for the warnings."""
    keys = ["transfer_ratio", "texture_ratio", "aspect_drift", "gt_rmse", "gt_color_l2"]
    out = {}
    for k in keys:
        vals = [d[k] for d in per_item.values() if k in d]
        if vals:
            out[k] = round(float(np.mean(vals)), 4)
    out["worst_transfer_ratio"] = round(min(
        (d["transfer_ratio"] for d in per_item.values() if "transfer_ratio" in d),
        default=float("nan")), 4)
    out["worst_gt_rmse"] = round(max(
        (d["gt_rmse"] for d in per_item.values() if "gt_rmse" in d),
        default=float("nan")), 4)
    out["max_abs_aspect_drift"] = round(max(
        (abs(d["aspect_drift"]) for d in per_item.values() if "aspect_drift" in d),
        default=float("nan")), 4)
    out["n_shape_warnings"] = sum(1 for d in per_item.values() if d.get("shape_warning"))
    out["n_shape_testable"] = sum(1 for d in per_item.values() if d.get("shape_test_valid"))
    return out


# ---------------------------------------------------------------------------
# Weight installation for "deployed" mode
# ---------------------------------------------------------------------------
DEPLOYED_KNOBS = {
    "ref_boost": [6.0, 3.0, 1.0, 1.0, 1.0],
    "sharpen_gamma": [3.0, 2.0, 1.0, 1.0, 1.0],
    "k_cap": [0.15, 0.25, 0.30, 0.40, 0.40],
    "layer_k_override": {
        0: [0.10, 0.10, 0.10, 0.05, 0.05],
        1: [0.10, 0.10, 0.10, 0.05, 0.05],
        2: [0.15, 0.15, 0.15, 0.10, 0.10],
        3: [0.15, 0.15, 0.15, 0.10, 0.10],
    },
    "frame_profile": "flat_max",
    "anchor_frames": 1,
}


def _apply_knobs(logits_b, knobs, bin_idx):
    """logits_b: [3, F_TOK] float tensor for one bin. Returns [3, F_TOK] weights."""
    w = torch.softmax(logits_b.float(), dim=0)
    boost = knobs["ref_boost"][bin_idx]
    if boost != 1.0:
        w = w.clone()
        w[0] = w[0] * boost
        w = w / w.sum(0, keepdim=True).clamp(min=1e-6)
    gamma = knobs["sharpen_gamma"][bin_idx]
    if gamma != 1.0:
        w = w ** gamma
        w = w / w.sum(0, keepdim=True).clamp(min=1e-6)
    if knobs["frame_profile"] != "learned" and w.shape[1] > 1:
        body = w[:, 1:]
        agg = body.max(dim=1).values if knobs["frame_profile"] == "flat_max" else body.mean(dim=1)
        agg = agg / agg.sum().clamp(min=1e-6)
        w = torch.cat([w[:, :1], agg.unsqueeze(1).expand_as(body)], dim=1)
    n_anchor = max(0, min(knobs["anchor_frames"], w.shape[1]))
    if n_anchor > 0:
        w = w.clone()
        w[:, :n_anchor] = torch.tensor([[0.0], [1.0], [0.0]], device=w.device).expand(3, n_anchor)
    return w


def _apply_k_cap(k_val, knobs, block_idx, bin_idx):
    cap = knobs["k_cap"][bin_idx]
    ov = knobs.get("layer_k_override", {})
    if block_idx in ov:
        cap = min(cap, ov[block_idx][bin_idx])
    return min(float(k_val), cap)


# ---------------------------------------------------------------------------
# Main validation entry point
# ---------------------------------------------------------------------------
@torch.no_grad()
def run_validation(
    pipe,
    swap_modules,
    val_items,                 # {item_name: {"ref_dir":..., "obj_dir":..., "gt_dir": optional}}
    current_bin_ref,           # the CURRENT_BIN list object from the caller
    timestep_to_bin,           # the caller's binning fn
    mode="raw",                # "raw" | "deployed"
    neutralize=True,
    num_inference_steps=20,
    num_frames=25,
    height=480, width=480,
    seed=25,
    save_dir=None,
    save_all_streams=False,    # also write the ref (videos[0]) and obj (videos[2])
                               # streams. The obj stream is the control: it is
                               # generated by the frozen model with the swap
                               # weights active but conditioned on the object,
                               # so scoring its silhouette against the SEVA obj
                               # orbit separates "base model cannot hold shape"
                               # from "the K/V swap destroys shape".
    knobs=None,
    restore_training_scheduler=True,
):
    """Runs the real sampling path on held-out items and returns aggregate metrics.

    IMPORTANT: pipe(...) resets the scheduler to a sampling schedule. If the
    caller is mid-training, restore_training_scheduler=True puts the 1000-step
    training schedule back before returning."""
    knobs = knobs or DEPLOYED_KNOBS
    size = (width, height)

    # --- snapshot module state so training resumes cleanly -------------------
    saved = [(m, getattr(m, "swp", None), getattr(m, "k_scale", None),
              getattr(m, "swapping_enabled", True)) for m in swap_modules]
    saved_bin = current_bin_ref[0]

    # --- in deployed mode, freeze knob-adjusted weights onto the modules -----
    # A pre-hook that recomputes from live logits would undo the knobs, so we
    # precompute per-bin tables and install a temporary hook that indexes them.
    handles = []
    if mode == "deployed":
        tables = {}
        for m in swap_modules:
            n_bins = m.swp_logits.shape[0]
            block_idx = int(m.name.split(".")[1])
            tables[m.name] = (
                [_apply_knobs(m.swp_logits[b].detach(), knobs, b).to(pipe.device, torch.bfloat16)
                 for b in range(n_bins)],
                [torch.tensor(
                    _apply_k_cap(torch.sigmoid(m.k_logit.detach()[b]).item(), knobs, block_idx, b),
                    device=pipe.device, dtype=torch.bfloat16)
                 for b in range(n_bins)],
            )

        def _deployed_hook(module, a):
            b = current_bin_ref[0]
            ws, ks = tables[module.name]
            module.swp = ws[b]
            module.k_scale = ks[b]
            module.swapping_enabled = True

        for m in swap_modules:
            handles.append(m.register_forward_pre_hook(_deployed_hook))

    # --- keep CURRENT_BIN in sync with the sampler's timestep ----------------
    fired = {"n": 0}
    orig_fn, orig_fwd = _install_bin_tracker(current_bin_ref, timestep_to_bin, pipe, fired)

    per_item = {}
    try:
        for name, paths in val_items.items():
            ref_img = load_rgb(nth_frame(paths["ref_dir"]), size)
            obj_img = load_rgb(nth_frame(paths["obj_dir"]), size)
            mid_cond = neutralize_mid_condition(obj_img, ref_img) if neutralize else obj_img

            torch.manual_seed(seed); torch.cuda.manual_seed(seed)
            videos = pipe(
                prompts=VAL_PROMPTS,
                negative_prompt=NEGATIVE,
                input_images=[ref_img, mid_cond, obj_img],
                height=height, width=width,
                num_frames=num_frames,
                num_inference_steps=num_inference_steps,
                seed=seed,
                swap_range=(0.0, 1.0),
            )
            mid = videos[1]

            gt_frames = None
            if paths.get("gt_dir"):
                gt_paths = sorted(f for f in os.listdir(paths["gt_dir"])
                                  if f.lower().endswith((".png", ".jpg", ".jpeg")))
                gt_frames = [load_rgb(os.path.join(paths["gt_dir"], p), size) for p in gt_paths]

            per_item[name] = transfer_metrics(mid, ref_img, obj_img, gt_frames)

            if save_dir:
                d = os.path.join(save_dir, name)  # full name: truncation breaks offline rescoring
                os.makedirs(d, exist_ok=True)
                for j, f in enumerate(mid[1:]):
                    f.save(os.path.join(d, f"{j:03d}.png"))
                # NOTE: videos must stay alive until after this block
                if save_all_streams:
                    for tag, idx in (("ref", 0), ("obj", 2)):
                        dd = os.path.join(save_dir, f"{name}__{tag}")
                        os.makedirs(dd, exist_ok=True)
                        for j, f in enumerate(videos[idx][1:]):
                            f.save(os.path.join(dd, f"{j:03d}.png"))

            del videos, mid
            torch.cuda.empty_cache(); gc.collect()
    finally:
        _remove_bin_tracker(pipe, orig_fn, orig_fwd)
        for h in handles:
            h.remove()
        for m, swp, k, en in saved:
            if swp is not None:
                m.swp = swp
            if k is not None:
                m.k_scale = k
            m.swapping_enabled = en
        current_bin_ref[0] = saved_bin
        if restore_training_scheduler:
            pipe.scheduler.set_timesteps(1000, training=True)
        torch.cuda.empty_cache(); gc.collect()

    # Hard failure, not a warning: a frozen bin makes every number below a lie.
    assert fired["n"] > 0, (
        "bin tracker never fired -- CURRENT_BIN stayed frozen for the whole sample, "
        "so every denoise step used one bin's weights and all metrics are meaningless. "
        "Inspect how the pipeline invokes the DiT (print inspect.getsource of "
        "diffsynth.pipelines.wan_video.model_fn_wan_video) and extend _install_bin_tracker."
    )
    expected = num_inference_steps * max(1, len(val_items))
    if fired["n"] < expected:
        print(f"NOTE: bin tracker fired {fired['n']}x, expected >= {expected}. "
              f"Some denoise steps may have bypassed the patched paths.")

    agg = aggregate(per_item)
    agg["_per_item"] = per_item
    agg["_mode"] = mode
    agg["_hook_fired"] = fired["n"]
    return agg


def val_csv_header(prefix="val"):
    return ",".join(f"{prefix}_{k}" for k in
                    ["transfer_ratio", "worst_transfer_ratio", "texture_ratio",
                     "max_abs_aspect_drift", "n_shape_warnings", "gt_rmse", "worst_gt_rmse",
                     "gt_color_l2"])


def val_csv_row(agg, prefix="val"):
    keys = ["transfer_ratio", "worst_transfer_ratio", "texture_ratio",
            "max_abs_aspect_drift", "n_shape_warnings", "gt_rmse", "worst_gt_rmse",
            "gt_color_l2"]
    return ",".join(str(agg.get(k, "")) for k in keys)