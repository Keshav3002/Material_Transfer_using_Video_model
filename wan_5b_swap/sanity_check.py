# """
# sanity_check_swap.py — verify the swap plumbing works at inference, no training needed.

# Generates the 3-stream video twice:
#   run 1: swapping disabled everywhere            -> baseline mid video
#   run 2: ALL 30 self-attn layers forced to full  -> mid video should look strongly
#          reference swap  swp=[1,0,0], v_scale=1     reference-like (sphere material
#                                                     everywhere = SUCCESS signal)

# Also probes, once per run, the batch size that actually reaches AttentionModule
# and whether swapping fired — so if the batch != 3 guard is silently skipping,
# you'll see it printed immediately.

# Usage (from repo root):
#   python wan_5b_swap/sanity_check_swap.py --ref /path/material.png --obj /path/object.png

# Interpretation:
#   - run2 mid looks like the reference material sphere (even over-transferred/blobby):
#       plumbing OK -> the problem is training incentives, retrain with the leak fix.
#   - run2 mid == run1 mid (unchanged):
#       plumbing BROKEN. Check the printed probe lines:
#         * "batch=6" or "batch=1" -> streams are not batched as 3 in one forward
#         * "swap fired: False"    -> hooks/flags not reaching the modules
#   - run2 changed but only slightly: check that all 30 layers printed as armed,
#       and that swap_range covers the whole schedule (it does by default here).
# """

# import argparse
# import os

# import torch
# from PIL import Image

# from diffsynth.pipelines.wan_video import ModelConfig, WanVideoPipeline
# from diffsynth.models.wan_video_dit import AttentionModule
# from diffsynth.utils.data import save_video

# os.environ.setdefault("MODELSCOPE_CACHE", "/data/modelscope")
# os.environ.setdefault("DIFFSYNTH_MODEL_BASE_PATH", "/data/modelscope")

# parser = argparse.ArgumentParser()
# parser.add_argument("--ref", required=True, help="reference material image")
# parser.add_argument("--obj", required=True, help="object image")
# parser.add_argument("--output_dir", default="outputs/sanity_check")
# parser.add_argument("--height", type=int, default=480)
# parser.add_argument("--width", type=int, default=480)
# parser.add_argument("--num_frames", type=int, default=25)
# parser.add_argument("--seed", type=int, default=0)
# parser.add_argument("--k_scale", type=float, default=0.3)
# parser.add_argument("--skip_baseline", action="store_true")
# args = parser.parse_args()
# os.makedirs(args.output_dir, exist_ok=True)

# PROMPTS = [
#     "A full 360 degree orbital camera rotating to the right around a sphere made of a material. "
#     "Photorealistic, 3D rendering, cinematic studio lighting.",
#     "A full 360 degree orbital camera rotating to the right around an object. "
#     "Photorealistic, 3D rendering, high glossy reflection, cinematic studio lighting.",
#     "A full 360 degree orbital camera rotating to the right around an object. "
#     "Photorealistic, 3D rendering, cinematic studio lighting.",
# ]
# NEGATIVE = ("blur, low quality, static, deformed, ugly, flat, bad lighting, text, watermark, "
#             "bad proportions, unnatural movement, jittery camera")

# print("Loading 5B pipeline...")
# pipe = WanVideoPipeline.from_pretrained(
#     torch_dtype=torch.bfloat16,
#     device="cuda",
#     model_configs=[
#         ModelConfig(model_id="Wan-AI/Wan2.2-TI2V-5B", origin_file_pattern="models_t5_umt5-xxl-enc-bf16.pth"),
#         ModelConfig(model_id="Wan-AI/Wan2.2-TI2V-5B", origin_file_pattern="diffusion_pytorch_model*.safetensors"),
#         ModelConfig(model_id="Wan-AI/Wan2.2-TI2V-5B", origin_file_pattern="Wan2.2_VAE.pth"),
#     ],
#     tokenizer_config=ModelConfig(model_id="Wan-AI/Wan2.1-T2V-1.3B", origin_file_pattern="google/umt5-xxl/"),
# )

# # ---------------------------------------------------------------------------
# # Collect the 30 swap-capable modules
# # ---------------------------------------------------------------------------
# swap_modules = []
# for name, module in pipe.dit.named_modules():
#     if name.endswith("self_attn.attn"):
#         assert isinstance(module, AttentionModule), f"{name} is not the patched AttentionModule!"
#         module.name = name
#         swap_modules.append(module)
# print(f"Found {len(swap_modules)} self-attn AttentionModules (expected 30)")
# assert len(swap_modules) == 30

# # ---------------------------------------------------------------------------
# # Probe: print, a few times per run, the batch size reaching attention and
# # whether the swap condition would fire. Attached to the FIRST layer only.
# # ---------------------------------------------------------------------------
# PROBE = {"printed": 0, "label": "?"}


# def _probe_hook(module, hook_args):
#     if PROBE["printed"] < 3:
#         q = hook_args[0]
#         b = q.shape[0]
#         armed = module.swapping_enabled and module.swp is not None
#         will_fire = armed and b == 3
#         print(f"[PROBE run={PROBE['label']}] batch={b}  armed={armed}  swap fired: {will_fire}")
#         if armed and b != 3:
#             print(f"[PROBE] !!! batch is {b}, not 3 -> the guard SKIPS swapping. "
#                   "The 3 streams are not batched together in one forward "
#                   "(CFG doubling or per-stream forwards). This is the bug.")
#         PROBE["printed"] += 1


# swap_modules[0].register_forward_pre_hook(_probe_hook)


# def set_swap(enabled):
#     for m in swap_modules:
#         m.swapping_enabled = enabled
#         if enabled:
#             m.swp = [1.0, 0.0, 0.0]   # full reference
#             m.k_scale = args.k_scale
#             m.v_scale = 1.0
#         else:
#             m.swp = None


# def load_image(path):
#     img = Image.open(path).convert("RGBA")
#     bg = Image.new("RGBA", img.size, (255, 255, 255, 255))
#     return Image.alpha_composite(bg, img).convert("RGB").resize((args.width, args.height), Image.BICUBIC)


# ref_img = load_image(args.ref)
# obj_img = load_image(args.obj)
# input_images = [ref_img, obj_img, obj_img]


# def generate(tag):
#     PROBE["printed"] = 0
#     PROBE["label"] = tag
#     videos = pipe(
#         prompts=PROMPTS,
#         negative_prompt=NEGATIVE,
#         input_images=input_images,
#         height=args.height,
#         width=args.width,
#         num_frames=args.num_frames,
#         seed=args.seed,
#         swap_range=(0.0, 1.0),
#     )
#     for i, nm in enumerate(["ref", "mid", "obj"]):
#         save_video(videos[i], os.path.join(args.output_dir, f"{tag}_{nm}.mp4"), fps=15, quality=5)
#     videos[1][args.num_frames // 2].save(os.path.join(args.output_dir, f"{tag}_mid_midframe.png"))
#     print(f"saved {tag}_*.mp4 in {args.output_dir}")
#     return videos


# if not args.skip_baseline:
#     print("\n=== RUN 1: swap OFF (baseline) ===")
#     set_swap(False)
#     generate("baseline")

# print("\n=== RUN 2: swap ON, ALL layers full-reference [1,0,0], v_scale=1.0 ===")
# set_swap(True)
# generate("forced_ref")

# print(
#     "\nDone. Compare in", args.output_dir, ":\n"
#     "  baseline_mid.mp4   vs   forced_ref_mid.mp4\n\n"
#     "  forced_ref_mid strongly reference/material-like (even blobby): PLUMBING OK\n"
#     "  forced_ref_mid identical to baseline_mid: plumbing broken -> read [PROBE] lines above\n"
# )

"""
eval_ckpt.py — score an existing checkpoint on the held-out set.

Run this on swap_v4_step_4000.pt FIRST to get the baseline every later phase
is compared against. Uses the same swap_eval code path as training-time
validation, so the numbers are directly comparable.

  python wan_5b_swap/eval_ckpt.py --ckpt outputs/wan_swap_train_v4/models/swap_v4_step_4000.pt
  python wan_5b_swap/eval_ckpt.py --ckpt <...> --mode deployed
  python wan_5b_swap/eval_ckpt.py --ckpt <...> --mode raw --no_neutralize
"""

import argparse
import json
import os

import torch

os.environ.setdefault("MODELSCOPE_CACHE", "/data/modelscope")
os.environ.setdefault("DIFFSYNTH_MODEL_BASE_PATH", "/data/modelscope")

from diffsynth.pipelines.wan_video import ModelConfig, WanVideoPipeline
from swap_eval import run_validation, DEPLOYED_KNOBS

SEVA_ROOT = "/home/keshav/FROMAT/mvpbr-main/outputs/seva"
TARGET_ROOT = "/home/keshav/FROMAT/mvpbr-main/outputs/targets"

# Held-out items. Must match VAL_ITEMS in train_swp.py exactly.
VAL_ITEM_NAMES = [
    "1416_small_rocks_f2b8481ca19544ee8754e491595aa690_elev10_input_rot14_kiara_1_dawn_4k",
    "1586_cobblestones_8f211f057bb24f5db17ca659553b716b_elev10_input_rot14_kiara_1_dawn_4k",
    "1347_metal_bumpy_squares_35c17f99abdd4ff995fe8b392865a37c_elev10_input_rot14_kiara_1_dawn_4k",
]

parser = argparse.ArgumentParser()
parser.add_argument("--ckpt", required=True)
parser.add_argument("--mode", default="raw", choices=["raw", "deployed", "both"])
parser.add_argument("--no_neutralize", action="store_true")
parser.add_argument("--steps", type=int, default=20)
parser.add_argument("--out", default="outputs/val_baseline")
parser.add_argument("--save_all_streams", action="store_true",
                    help="also save the ref and obj streams; the obj stream is the "
                         "control for whether the base model can hold shape at all")
args = parser.parse_args()

pipe = WanVideoPipeline.from_pretrained(
    torch_dtype=torch.bfloat16, device="cuda",
    model_configs=[
        ModelConfig(model_id="Wan-AI/Wan2.2-TI2V-5B", origin_file_pattern="models_t5_umt5-xxl-enc-bf16.pth"),
        ModelConfig(model_id="Wan-AI/Wan2.2-TI2V-5B", origin_file_pattern="diffusion_pytorch_model*.safetensors"),
        ModelConfig(model_id="Wan-AI/Wan2.2-TI2V-5B", origin_file_pattern="Wan2.2_VAE.pth"),
    ],
    tokenizer_config=ModelConfig(model_id="Wan-AI/Wan2.1-T2V-1.3B", origin_file_pattern="google/umt5-xxl/"),
)
pipe.dit.requires_grad_(False)
pipe.dit.eval()

ckpt = torch.load(args.ckpt, map_location="cpu")
BIN_EDGES = list(ckpt["bin_edges"])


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

# raw mode needs the training-style hook that reads live logits
F_TOK = ckpt["f_tok"]
ANCHOR = torch.zeros(3, F_TOK, device="cuda"); ANCHOR[1, 0] = 1.0
ANCHOR_MASK = torch.zeros(1, F_TOK, device="cuda"); ANCHOR_MASK[0, 0] = 1.0


def _refresh_swp(module, a):
    b = CURRENT_BIN[0]
    w = torch.softmax(module.swp_logits[b], dim=0)
    w = w * (1.0 - ANCHOR_MASK) + ANCHOR * ANCHOR_MASK
    module.swp = w.to(torch.bfloat16)
    module.k_scale = torch.sigmoid(module.k_logit[b]).to(torch.bfloat16)
    module.v_scale = 1.0


for m in swap_modules:
    m.register_forward_pre_hook(_refresh_swp)

assert VAL_ITEM_NAMES, "Fill in VAL_ITEM_NAMES with your held-out items."
val_items = {
    n: {"ref_dir": os.path.join(SEVA_ROOT, n + "_orbit", "ref"),
        "obj_dir": os.path.join(SEVA_ROOT, n + "_orbit", "obj"),
        "gt_dir": os.path.join(TARGET_ROOT, n) if os.path.isdir(os.path.join(TARGET_ROOT, n)) else None}
    for n in VAL_ITEM_NAMES
}

os.makedirs(args.out, exist_ok=True)
modes = ["raw", "deployed"] if args.mode == "both" else [args.mode]
results = {}
for mode in modes:
    agg = run_validation(
        pipe, swap_modules, val_items, CURRENT_BIN, timestep_to_bin,
        mode=mode, neutralize=not args.no_neutralize,
        num_inference_steps=args.steps,
        save_dir=os.path.join(args.out, f"{os.path.basename(args.ckpt)}_{mode}"),
        save_all_streams=args.save_all_streams,
        restore_training_scheduler=False,
    )
    results[mode] = agg
    print(f"\n=== {mode} ===")
    print(json.dumps({k: v for k, v in agg.items() if not k.startswith("_")}, indent=2))
    for item, m in agg["_per_item"].items():
        print(f"  {item[:60]:<60} tr={m.get('transfer_ratio')} "
              f"tex={m.get('texture_ratio')} drift={m.get('aspect_drift')}")

with open(os.path.join(args.out, "baseline.json"), "w") as f:
    json.dump({"ckpt": args.ckpt, "results": results}, f, indent=2)
print(f"\nBaseline written to {os.path.join(args.out, 'baseline.json')}")