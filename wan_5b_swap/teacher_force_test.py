"""
teacher_force_test.py — the decisive experiment.

HYPOTHESIS
At TRAINING, the obj and ref streams' noisy inputs are add_noise(clean_latents),
i.e. the real SEVA orbit latents. The swap learned to pull K/V from streams
carrying true, geometrically-consistent 360 degree information.

At INFERENCE, run_material_transfer.py passes three single IMAGES. The obj
stream has to hallucinate its own orbit from frame 0, so its K/V carry invented
geometry -- and the mid stream attends to that. Measured per-frame silhouette
IoU decays monotonically with distance from the conditioning frame:

    metal obj   0.98 0.91 0.75 0.66 0.57 0.50 0.46 0.43 0.41 0.40 0.37
    metal mid   0.96 0.78 0.57 0.43 0.41 0.41 0.39 0.37 0.33 0.32 0.30
    sphere      1.00 1.00 1.00 0.98 0.93 0.99 1.00 1.00 1.00 1.00 1.00

(the sphere is flat because its silhouette is orientation-invariant -- there is
no unseen geometry for the model to get wrong)

But the real obj orbit EXISTS at inference: nth_frame(item_dir/obj, 0) takes
frame 0 and discards the other 20.

TEST
Pin the obj stream to the true orbit, noised to each step's sigma, instead of
letting it denoise freely. Then the mid stream attends to correct geometry.

READ
  mid IoU -> ~0.9      hypothesis confirmed. The fix is structural (feed the
                       real orbit at inference), not a training change.
  mid IoU ~unchanged   the swap destroys geometry regardless of what it attends
                       to. Back to the K/V mechanism.

Baseline mid IoU to beat: metal 0.433, cobblestones 0.494, small_rocks 0.975.

  python teacher_force_test.py --ckpt <...>.pt
  python teacher_force_test.py --ckpt <...>.pt --stream both   # also pin ref
"""

import argparse
import gc
import json
import os

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

os.environ.setdefault("MODELSCOPE_CACHE", "/data/modelscope")
os.environ.setdefault("DIFFSYNTH_MODEL_BASE_PATH", "/data/modelscope")

from diffsynth.pipelines.wan_video import ModelConfig, WanVideoPipeline
import diffsynth.pipelines.wan_video as wv

from swap_eval import (load_rgb, neutralize_mid_condition, nth_frame,
                       VAL_PROMPTS, NEGATIVE, _fg_mask)

SEVA_ROOT = "/home/keshav/FROMAT/mvpbr-main/outputs/seva"
NUM_FRAMES, H, W, SEED = 25, 480, 480, 25

VAL_ITEM_NAMES = [
    "1416_small_rocks_f2b8481ca19544ee8754e491595aa690_elev10_input_rot14_kiara_1_dawn_4k",
    "1586_cobblestones_8f211f057bb24f5db17ca659553b716b_elev10_input_rot14_kiara_1_dawn_4k",
    "1347_metal_bumpy_squares_35c17f99abdd4ff995fe8b392865a37c_elev10_input_rot14_kiara_1_dawn_4k",
]
parser = argparse.ArgumentParser()
parser.add_argument("--ckpt", required=True)
parser.add_argument("--stream", default="obj", choices=["obj", "both", "none"],
                    help="which stream(s) to pin to their true orbit; 'none' = control")
parser.add_argument("--steps", type=int, default=20)
parser.add_argument("--out", default="outputs/teacher_force")
parser.add_argument("--tag", default="", help="suffix for the results json and frame dirs; "
                                              "without it, repeat runs silently overwrite")
parser.add_argument("--pure_k", action="store_true",
                    help="override the learned mixer: route K entirely from the obj stream, "
                         "keep V native. Validated: texture_ratio 0.988 on metal, so V really "
                         "is native and attention output is not collapsing.")
parser.add_argument("--k_scale", type=float, default=1.0,
                    help="K-swap strength for --pure_k. 1.0 works on metal (IoU 0.973) but "
                         "cobblestones dissolves (fg_frac 0.164 -> 0.097). Sweep 0.5/0.7/0.9.")
parser.add_argument("--v_scale", type=float, default=0.0)
parser.add_argument("--no_swap", action="store_true",
                    help="disable the swap entirely -- pure frozen-Wan baseline. Answers the "
                         "question nothing else has: does the base model produce a real 360 "
                         "orbit from a single image at all? Use with --stream none.")
args = parser.parse_args()
assert args.ckpt.endswith(".pt")
assert VAL_ITEM_NAMES, "fill in VAL_ITEM_NAMES"


def resolve(item):
    for c in (item, item + "_orbit"):
        p = os.path.join(SEVA_ROOT, c)
        if os.path.isdir(os.path.join(p, "ref")):
            return p
    hits = [d for d in sorted(os.listdir(SEVA_ROOT)) if d.startswith(item)
            and os.path.isdir(os.path.join(SEVA_ROOT, d, "ref"))]
    assert len(hits) == 1, f"cannot resolve {item}: {hits}"
    return os.path.join(SEVA_ROOT, hits[0])


def load_orbit(folder):
    fs = sorted(f for f in os.listdir(folder) if f.lower().endswith((".png", ".jpg", ".jpeg")))[:21]
    frames = [load_rgb(os.path.join(folder, f), (W, H)) for f in fs]
    while len(frames) < NUM_FRAMES:
        frames.append(frames[-1])
    return frames


def iou_vs(gen_frames, truth_frames, offset=1):
    """gen_frames is videos[k][1:], i.e. generated frame 1 onward, which
    corresponds to ORBIT FRAME 1 onward -- hence offset=1 by default. Comparing
    against truth_frames[0:] would shift by one frame (~17 deg at 21 frames)."""
    t = truth_frames[offset:]
    n = min(len(gen_frames), len(t))
    a = np.stack([np.asarray(f).astype(np.float32) / 255.0 for f in gen_frames[:n]])
    b = np.stack([np.asarray(f).astype(np.float32) / 255.0 for f in t[:n]])
    ma, mb = a.mean(-1) < 0.9, b.mean(-1) < 0.9      # mean over CHANNELS
    per = [(ma[i] & mb[i]).sum() / ((ma[i] | mb[i]).sum() + 1e-6) for i in range(n)]
    return float(np.mean(per)), [round(float(x), 3) for x in per]


# ---------------------------------------------------------------------------
print("Loading 5B pipeline...")
pipe = WanVideoPipeline.from_pretrained(
    torch_dtype=torch.bfloat16, device="cuda",
    model_configs=[
        ModelConfig(model_id="Wan-AI/Wan2.2-TI2V-5B", origin_file_pattern="models_t5_umt5-xxl-enc-bf16.pth"),
        ModelConfig(model_id="Wan-AI/Wan2.2-TI2V-5B", origin_file_pattern="diffusion_pytorch_model*.safetensors"),
        ModelConfig(model_id="Wan-AI/Wan2.2-TI2V-5B", origin_file_pattern="Wan2.2_VAE.pth"),
    ],
    tokenizer_config=ModelConfig(model_id="Wan-AI/Wan2.1-T2V-1.3B", origin_file_pattern="google/umt5-xxl/"),
)
pipe.dit.requires_grad_(False); pipe.dit.eval()

ckpt = torch.load(args.ckpt, map_location="cpu", weights_only=False)
BIN_EDGES = list(ckpt["bin_edges"])
F_TOK = ckpt["f_tok"]


def timestep_to_bin(t):
    b = 0
    for e in BIN_EDGES:
        if t >= e:
            b += 1
    return b


CURRENT_BIN = [0]
swap_modules = []
for name, module in pipe.dit.named_modules():
    if name.endswith("self_attn.attn"):
        module.name = name
        module.swp_logits = ckpt["swp_logits"][name].to("cuda")
        module.k_logit = ckpt["k_logits"][name].to("cuda")
        module.v_scale = 1.0
        module.swapping_enabled = True
        swap_modules.append(module)
assert len(swap_modules) == 30

ANCHOR = torch.zeros(3, F_TOK, device="cuda"); ANCHOR[1, 0] = 1.0
AMASK = torch.zeros(1, F_TOK, device="cuda"); AMASK[0, 0] = 1.0


PURE_K_W = torch.zeros(3, F_TOK, device="cuda")
PURE_K_W[2] = 1.0                       # [ref, mid, obj] -> all obj
PURE_K_W = PURE_K_W * (1.0 - AMASK) + ANCHOR * AMASK   # frame 0 stays anchored to mid


def _refresh(module, a):
    if args.no_swap:
        module.swapping_enabled = False     # frozen-Wan baseline: no K/V mixing at all
        return
    module.swapping_enabled = True
    b = CURRENT_BIN[0]
    if args.pure_k:
        module.swp = PURE_K_W.to(torch.bfloat16)
        module.k_scale = torch.tensor(args.k_scale, device="cuda", dtype=torch.bfloat16)
        module.v_scale = float(args.v_scale)
        return
    w = torch.softmax(module.swp_logits[b], dim=0)
    w = w * (1.0 - AMASK) + ANCHOR * AMASK
    module.swp = w.to(torch.bfloat16)
    module.k_scale = torch.sigmoid(module.k_logit[b]).to(torch.bfloat16)
    module.v_scale = 1.0


for m in swap_modules:
    m.register_forward_pre_hook(_refresh)

# ---------------------------------------------------------------------------
# Teacher forcing: intercept every DiT call, overwrite the pinned stream's
# latents with the TRUE orbit noised to this step's sigma. Frame 0 is left
# alone -- the pipeline fuses the conditioning frame there.
# ---------------------------------------------------------------------------
PIN = {"lat": {}, "noise": {}, "fired": 0, "pinned": 0}
_orig_fn = wv.model_fn_wan_video
_orig_fwd = pipe.dit.forward


def _sigma_for(t_val):
    ts = pipe.scheduler.timesteps.to("cpu")
    i = int(torch.argmin((ts - t_val).abs()).item())
    return float(pipe.scheduler.sigmas[i])


def _apply(latents, t):
    # Bin tracking must happen on EVERY call, including --stream none, or the
    # control run silently uses one bin's weights and is not comparable to the
    # baseline. Do it before any early return.
    if t is None:
        return
    tv = float(t.flatten()[0].item())
    CURRENT_BIN[0] = timestep_to_bin(tv)
    PIN["fired"] += 1
    if latents is None or not PIN["lat"]:
        return
    s = _sigma_for(tv)
    for idx, lat in PIN["lat"].items():
        if latents.shape[0] <= idx:
            continue
        n = PIN["noise"][idx]
        noised = (1.0 - s) * lat + s * n          # flow-matching forward process
        latents[idx:idx + 1, :, 1:] = noised[:, :, 1:].to(latents.dtype)
        PIN["pinned"] += 1


def _pf(*a, **kw):
    lat = kw.get("latents", a[0] if a else None)
    _apply(lat, kw.get("timestep"))
    return _orig_fn(*a, **kw)


def _pfwd(*a, **kw):
    t = kw.get("timestep", a[1] if len(a) >= 2 else None)
    lat = kw.get("latents", a[0] if a else None)
    _apply(lat, t)
    return _orig_fwd(*a, **kw)


wv.model_fn_wan_video = _pf
for _at in ("model_fn", "model_fn_wan_video"):
    if hasattr(pipe, _at):
        setattr(pipe, _at, _pf)
pipe.dit.forward = _pfwd

# ---------------------------------------------------------------------------
os.makedirs(args.out, exist_ok=True)
results = {}
for item in VAL_ITEM_NAMES:
    seva = resolve(item)
    ref_dir, obj_dir = os.path.join(seva, "ref"), os.path.join(seva, "obj")
    ref_img = load_rgb(nth_frame(ref_dir), (W, H))
    obj_img = load_rgb(nth_frame(obj_dir), (W, H))
    mid_cond = neutralize_mid_condition(obj_img, ref_img)

    obj_orbit = load_orbit(obj_dir)
    PIN["lat"], PIN["noise"] = {}, {}
    if args.stream in ("obj", "both"):
        with torch.no_grad():
            z = pipe.vae.encode(pipe.preprocess_video(obj_orbit), device=pipe.device)
        PIN["lat"][2] = z.to(pipe.torch_dtype)
        torch.manual_seed(SEED)
        PIN["noise"][2] = torch.randn_like(PIN["lat"][2])
    if args.stream == "both":
        with torch.no_grad():
            zr = pipe.vae.encode(pipe.preprocess_video(load_orbit(ref_dir)), device=pipe.device)
        PIN["lat"][0] = zr.to(pipe.torch_dtype)
        torch.manual_seed(SEED + 1)
        PIN["noise"][0] = torch.randn_like(PIN["lat"][0])

    before = PIN["pinned"]
    torch.manual_seed(SEED); torch.cuda.manual_seed(SEED)
    videos = pipe(
        prompts=VAL_PROMPTS, negative_prompt=NEGATIVE,
        input_images=[ref_img, mid_cond, obj_img],
        height=H, width=W, num_frames=NUM_FRAMES,
        num_inference_steps=args.steps, seed=SEED, swap_range=(0.0, 1.0),
    )
    if args.stream != "none":
        assert PIN["pinned"] > before, "teacher forcing never applied -- latents not intercepted"
    assert PIN["fired"] > 0, (
        "bin tracker never fired -- CURRENT_BIN frozen, results not comparable to baseline")

    mid, obj_out = videos[1], videos[2]
    _suffix = args.stream + (f"_{args.tag}" if args.tag else "")
    d = os.path.join(args.out, f"{item}_{_suffix}")
    os.makedirs(d, exist_ok=True)
    for j, f in enumerate(mid[1:]):
        f.save(os.path.join(d, f"{j:03d}.png"))

    mid_iou, mid_curve = iou_vs(mid[1:], obj_orbit, offset=1)
    mid_iou0, _ = iou_vs(mid[1:], obj_orbit, offset=0)
    obj_iou, _ = iou_vs(obj_out[1:], obj_orbit, offset=1)
    results[item] = {"mid_iou": round(mid_iou, 4), "mid_iou_offset0": round(mid_iou0, 4),
                     "obj_iou": round(obj_iou, 4), "mid_curve": mid_curve}
    print(f"\n{item[:50]}\n  mid_iou={mid_iou:.3f} (offset0={mid_iou0:.3f})  obj_iou={obj_iou:.3f}")
    print(f"  curve: {' '.join(f'{v:.2f}' for v in mid_curve[::2])}")

    del videos, mid, obj_out
    torch.cuda.empty_cache(); gc.collect()

_rname = f"results_{args.stream}" + (f"_{args.tag}" if args.tag else "") + ".json"
with open(os.path.join(args.out, _rname), "w") as f:
    json.dump({"ckpt": args.ckpt, "stream": args.stream, "tag": args.tag,
               "pure_k": args.pure_k, "k_scale": args.k_scale, "v_scale": args.v_scale,
               "results": results}, f, indent=2)
print(f"\nBaseline mid_iou to beat: metal 0.433 | cobblestones 0.494 | small_rocks 0.975")
print(f"pin applications: {PIN['pinned']}, dit calls: {PIN['fired']}")