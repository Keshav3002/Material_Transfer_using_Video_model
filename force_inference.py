"""
run_wan_train.py — inference for Wan swap material transfer (fully fixed).

Root cause of the "nothing swaps" bug (finally found):
  DiffSynth runs the DiT through model_fn_wan_video, NOT dit.forward, and it is
  reachable by TWO references:
    (1) pipe.model_fn           (instance attribute, set at line 86)  -> normal path
    (2) wan_video.model_fn_wan_video (module global) -> temporal-tiling path (line 2118)
  Patching only one left the other un-intercepted, so swapping never ran.
  This script patches BOTH, so every denoising step sets swp + swapping_enabled
  on the executed AttentionModules.

DEBUG prints prove the swap is firing. Diagnostics:
  --force_swp 1 0 0   -> output MUST become the reference sphere (sanity check)
  --force_bin 3       -> use high-noise (strongest material) weights every step
"""

import argparse
import json
import os

import torch
import diffsynth.pipelines.wan_video as wanmod
from diffsynth.pipelines.wan_video import ModelConfig, WanVideoPipeline
from diffsynth.utils.data import save_video
from PIL import Image

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("MODELSCOPE_CACHE", "/data/modelscope")
os.environ.setdefault("DIFFSYNTH_MODEL_BASE_PATH", "/data/modelscope")


DEBUG = True   # set False once confirmed working

# ---------------------------------------------------------------------------
# Args
# ---------------------------------------------------------------------------
parser = argparse.ArgumentParser()
parser.add_argument("--ckpt", default="/home/keshav/FROMAT/DiffSynth-Studio/wan_5b_swap/wan_swap_train_v2/swap_logits_step_2000.pt")
parser.add_argument("--ref", required=True)
parser.add_argument("--obj", required=True)
parser.add_argument("--output_dir", default="outputs/wan_trained")
parser.add_argument("--hard", action="store_true")
parser.add_argument("--hard_threshold", type=float, default=0.6)
parser.add_argument("--num_frames", type=int, default=25)
parser.add_argument("--height", type=int, default=480)
parser.add_argument("--width", type=int, default=480)
parser.add_argument("--seed", type=int, default=0)
parser.add_argument("--force_bin", type=int, default=None,
                    help="force this bin (0..N-1) for all steps; 3 = high noise = strongest material")
parser.add_argument("--force_swp", type=float, nargs=3, default=None,
                    help="override ALL layers with [ref mid obj]; --force_swp 1 0 0 must yield the reference")
args = parser.parse_args()

PROMPTS = [
    "A full 360 degree orbital camera rotating to the right around a sphere made of a material. "
    "Photorealistic, 3D rendering, cinematic studio lighting.",
    "A full 360 degree orbital camera rotating to the right around an object. "
    "Photorealistic, 3D rendering, high glossy reflection, cinematic studio lighting.",
    "A full 360 degree orbital camera rotating to the right around an object. "
    "Photorealistic, 3D rendering, cinematic studio lighting.",
]
NEGATIVE = ("blur, low quality, static, deformed, ugly, flat, bad lighting, text, watermark, "
            "bad proportions, unnatural movement, jittery camera")

# ---------------------------------------------------------------------------
# Load pipeline
# ---------------------------------------------------------------------------
print("Loading 5B pipeline...")
pipe = WanVideoPipeline.from_pretrained(
    torch_dtype=torch.bfloat16,
    device="cuda",
    model_configs=[
        ModelConfig(model_id="Wan-AI/Wan2.2-TI2V-5B", origin_file_pattern="models_t5_umt5-xxl-enc-bf16.pth"),
        ModelConfig(model_id="Wan-AI/Wan2.2-TI2V-5B", origin_file_pattern="diffusion_pytorch_model*.safetensors"),
        ModelConfig(model_id="Wan-AI/Wan2.2-TI2V-5B", origin_file_pattern="Wan2.2_VAE.pth"),
    ],
    tokenizer_config=ModelConfig(model_id="Wan-AI/Wan2.1-T2V-1.3B", origin_file_pattern="google/umt5-xxl/"),
)

# ---------------------------------------------------------------------------
# Load checkpoint (per-layer [N_BINS, 3] logits)
# ---------------------------------------------------------------------------
ckpt = torch.load(args.ckpt, map_location="cpu")
BIN_EDGES = ckpt.get("_bin_edges", torch.tensor([250.0, 500.0, 750.0])).tolist()
N_BINS = len(BIN_EDGES) + 1
print(f"Checkpoint: {N_BINS} bins, edges={BIN_EDGES}")


def timestep_to_bin(t_val):
    b = 0
    for edge in BIN_EDGES:
        if t_val >= edge:
            b += 1
    return b


def resolve(logits_row):
    w = torch.softmax(logits_row.float(), dim=0)
    if args.hard:
        if w[1] > args.hard_threshold:
            return [0.0, 1.0, 0.0]
        return [1.0, 0.0, 0.0] if w[0] > w[2] else [0.0, 0.0, 1.0]
    return w.tolist()


layer_bin_w = {}
swap_layers = []
for name, module in pipe.dit.named_modules():
    if name.endswith("self_attn.attn"):
        assert name in ckpt, f"ckpt missing {name}"
        layer_bin_w[name] = [resolve(ckpt[name][b]) for b in range(N_BINS)]
        module.name = name
        module.swapping_enabled = False          # start off; patched fn turns it on per step
        swap_layers.append((name, module))
print(f"Matched {len(swap_layers)} swap layers")
assert len(swap_layers) == 30, f"expected 30, got {len(swap_layers)}"

print("\nResolved weights (material-ish layers):")
for name, _ in swap_layers:
    if int(name.split(".")[1]) in (14, 23, 26, 28):
        print("  " + name + ": " + "  ".join(
            f"b{b}={[round(x,2) for x in layer_bin_w[name][b]]}" for b in range(N_BINS)))

# ---------------------------------------------------------------------------
# Patch BOTH model_fn references (normal path + temporal-tiling path)
# ---------------------------------------------------------------------------
_orig_model_fn = wanmod.model_fn_wan_video
_ctr = {"n": 0}


def patched_model_fn(*a, **kw):
    # locate the timestep tensor among args/kwargs
    t = kw.get("timestep", None)
    if t is None:
        for x in a:
            if torch.is_tensor(x) and x.dtype != torch.bool and x.ndim <= 1 and x.numel() <= 8:
                t = x
                break
    t_val = float(t.flatten()[0].item()) if torch.is_tensor(t) else 999.0
    # b = args.force_bin if args.force_bin is not None else timestep_to_bin(t_val)

    # for name, module in swap_layers:
    #     module.swp = list(args.force_swp) if args.force_swp is not None else layer_bin_w[name][b]
    #     module.swapping_enabled = True
    b = args.force_bin if args.force_bin is not None else timestep_to_bin(t_val)

    for name, module in swap_layers:
        if args.force_swp is not None:
            # manual override still applies everywhere (for your force tests)
            module.swp = list(args.force_swp)
            module.swapping_enabled = True
        elif b >= 3:
            # high-noise bins (2,3) = shape phase -> DON'T swap, protect geometry
            module.swapping_enabled = False
        else:
            # low-noise bins (0,1) = appearance phase -> swap
            module.swp = layer_bin_w[name][b]
            module.swapping_enabled = True

    if DEBUG and _ctr["n"] < 3:
        m = swap_layers[28][1]
        print(f"[STEP {_ctr['n']}] t={t_val:.1f} bin={b} "
              f"block28.swp={[round(x,3) for x in m.swp]} enabled={m.swapping_enabled}")
    _ctr["n"] += 1
    return _orig_model_fn(*a, **kw)


wanmod.model_fn_wan_video = patched_model_fn   # module global -> temporal-tiling path
pipe.model_fn = patched_model_fn               # instance attr  -> normal path
mode = (f"FORCED swp={args.force_swp}" if args.force_swp is not None
        else (f"forced bin {args.force_bin}" if args.force_bin is not None else "per-step bins"))
print(f"\nPatched BOTH model_fn references ({mode}, {'hard thr=' + str(args.hard_threshold) if args.hard else 'soft'})\n")

# ---------------------------------------------------------------------------
# Images
# ---------------------------------------------------------------------------
def load_image(path):
    img = Image.open(path).convert("RGBA")
    bg = Image.new("RGBA", img.size, (255, 255, 255, 255))
    return Image.alpha_composite(bg, img).convert("RGB").resize((args.width, args.height), Image.BICUBIC)


input_images = [load_image(args.ref), load_image(args.obj), load_image(args.obj)]
print(f"ref: {args.ref}\nobj: {args.obj}")

# ---------------------------------------------------------------------------
# Generate
# ---------------------------------------------------------------------------
os.makedirs(args.output_dir, exist_ok=True)
print("\nGenerating...")
videos = pipe(
    prompts=PROMPTS,
    negative_prompt=NEGATIVE,
    input_images=input_images,
    height=args.height,
    width=args.width,
    num_frames=args.num_frames,
    seed=args.seed,
)

print(f"\nDenoising steps intercepted: {_ctr['n']}")
if _ctr["n"] == 0:
    print("!!! STILL 0 — neither model_fn reference was called. Send me lines 2060-2120 of "
          "wan_video.py and we'll patch the exact invocation.")

# ---------------------------------------------------------------------------
# Save
# ---------------------------------------------------------------------------
save_video(videos[1], os.path.join(args.output_dir, "vid_mid.mp4"), fps=25, quality=5)
save_video(videos[0], os.path.join(args.output_dir, "vid_ref.mp4"), fps=25, quality=5)
save_video(videos[2], os.path.join(args.output_dir, "vid_obj.mp4"), fps=25, quality=5)
frames_dir = os.path.join(args.output_dir, "pred")
os.makedirs(frames_dir, exist_ok=True)
for i, frame in enumerate(videos[1]):
    frame.save(os.path.join(frames_dir, f"{i:03d}.png"))
with open(os.path.join(args.output_dir, "applied_weights.json"), "w") as f:
    json.dump({n: layer_bin_w[n] for n, _ in swap_layers}, f, indent=2)
print(f"\nSaved to {args.output_dir}")