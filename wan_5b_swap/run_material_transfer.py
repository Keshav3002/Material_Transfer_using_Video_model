# """
# run_material_transfer.py — Wan2.2-TI2V-5B object-material transfer, batch driver.

# Takes the useful patterns from the mvpbr/SEVA test driver (declarative DATA_POINTS
# with per-pair overrides, DEFAULTS merge, deterministic per-point seeding,
# skip-if-exists, pred/000.png output layout) and combines them with the swap
# machinery tuned in this repo:

#   * per-bin ref_boost / sharpen_gamma / k_cap  (overridable PER PAIR)
#   * frame_profile flat_max            -> material at full strength from frame 1,
#                                          no ramp-in across the orbit
#   * NEUTRALIZED MID CONDITIONING      -> the key fix for high-contrast pairs.
#     The mid stream is normally conditioned on the object's own image, which
#     bakes the object's material (esp. brightness) into every frame; a convex
#     K/V mix then cannot travel a large color gap (measured: wood cup val=176
#     -> target val=60 was unreachable). Here the mid condition image is rebuilt
#     from the object's LUMINANCE only (geometry/shading preserved, corr 0.99,
#     silhouette identical) and re-statisticized to the reference's per-channel
#     mean/std. Material removed, geometry intact, gap pre-closed.

#   * writes frames to <out>/<dir_name>/pred/000.png..020.png (mvpbr layout, so
#     existing eval tooling works), plus vid_mid.mp4 and metrics.json with
#     objective transfer numbers (color distance to ref vs obj, texture energy).

# Pipeline and swap params are loaded ONCE and reused across all data points.

# Usage:
#   python wan_5b_swap/run_material_transfer.py --ckpt <swap_v4_step_4000.pt>
#   python wan_5b_swap/run_material_transfer.py --ckpt <...> --no_neutralize   # A/B the fix
# """

# import argparse
# import gc
# import json
# import os
# import random

# import numpy as np
# import torch
# import torch.nn.functional as F
# from PIL import Image

# from diffsynth.pipelines.wan_video import ModelConfig, WanVideoPipeline
# from diffsynth.utils.data import save_video

# os.environ.setdefault("MODELSCOPE_CACHE", "/data/modelscope")
# os.environ.setdefault("DIFFSYNTH_MODEL_BASE_PATH", "/data/modelscope")

# # ---------------------------------------------------------------------------
# # Data points — edit these. Per-pair keys override DEFAULTS.
# # Set image paths either via DATA_DIR + names, or explicit *_image_path keys.
# # ---------------------------------------------------------------------------
# DATA_DIR = "/home/keshav/FROMAT/mvpbr-main/outputs/seva"

# DEFAULTS = {
#     # swap knobs, per noise bin (low -> high noise)
#     "ref_boost": [6.0, 3.0, 1.0, 1.0, 1.0],
#     "sharpen_gamma": [3.0, 2.0, 1.0, 1.0, 1.0],
#     "k_cap": [0.15, 0.25, 0.30, 0.40, 0.40],
#     "frame_profile": "flat_max",      # learned | flat_max | flat_mean
#     "anchor_frames": 1,
#     # conditioning
#     "neutralize_mid": True,
#     "neutralize_strength": 1.0,       # 0..1 blend toward the neutralized image
#     # generation
#     "num_frames": 25,
#     "height": 480,
#     "width": 480,
#     "seed": 25,
#     "obj_frame_idx": 16,
#     "ref_frame_idx": 0,
# }

# DATA_POINTS = [
#     {"item": "1581_cobblestones_22b468e9c6ea460086dca7e8c9839ae6_elev10_input_rot14_kiara_1_dawn_4k_orbit"},

#     # per-pair overrides, e.g. a high-contrast pair that needs more push:
#     # {"item": "<cup_item_dir>", "ref_boost": [8.0, 4.0, 1.0, 1.0, 1.0]},
#     # {"item": "<some_item>", "neutralize_mid": False},          # A/B one pair
#     # {"item": "<some_item>", "frame_profile": "learned"},
# ]

# # ---------------------------------------------------------------------------
# parser = argparse.ArgumentParser()
# parser.add_argument("--ckpt", required=True)
# parser.add_argument("--output_dir", default="outputs/material_transfer")
# parser.add_argument("--data_dir", default=DATA_DIR)
# parser.add_argument("--no_neutralize", action="store_true", help="force neutralize_mid off everywhere (A/B)")
# parser.add_argument("--overwrite", action="store_true", help="regenerate even if outputs exist")
# parser.add_argument("--save_all_streams", action="store_true")
# args = parser.parse_args()

# NEGATIVE = ("blur, low quality, static, deformed, ugly, flat, bad lighting, text, watermark, "
#             "bad proportions, unnatural movement, jittery camera")
# PROMPTS = [
#     "A full 360 degree orbital camera rotating to the right around a sphere made of a material. "
#     "Photorealistic, 3D rendering, cinematic studio lighting.",
#     "A full 360 degree orbital camera rotating to the right around an object. "
#     "Photorealistic, 3D rendering, high glossy reflection, cinematic studio lighting.",
#     "A full 360 degree orbital camera rotating to the right around an object. "
#     "Photorealistic, 3D rendering, cinematic studio lighting.",
# ]

# # ---------------------------------------------------------------------------
# # Image helpers
# # ---------------------------------------------------------------------------
# def load_rgb(path, size):
#     img = Image.open(path).convert("RGBA")
#     bg = Image.new("RGBA", img.size, (255, 255, 255, 255))
#     return Image.alpha_composite(bg, img).convert("RGB").resize(size, Image.BICUBIC)


# def _fg_mask(arr):
#     return arr.mean(2) < 0.9


# def neutralize_mid_condition(obj_img, ref_img, strength=1.0):
#     """Rebuild the object image from its luminance only, re-statisticized to the
#     reference's per-channel mean/std. Removes the object's material while
#     preserving geometry/shading (validated: shading corr 0.99, silhouette identical)."""
#     obj = np.asarray(obj_img).astype(np.float32) / 255.0
#     ref = np.asarray(ref_img).astype(np.float32) / 255.0
#     om, rm = _fg_mask(obj), _fg_mask(ref)
#     if om.sum() < 100 or rm.sum() < 100:
#         return obj_img  # degenerate mask, leave untouched
#     gray = obj.mean(2)
#     g = gray[om]
#     g_n = (g - g.mean()) / (g.std() + 1e-6)
#     out = obj.copy()
#     for c in range(3):
#         rc = ref[..., c][rm]
#         out[..., c][om] = np.clip(g_n * rc.std() + rc.mean(), 0.0, 1.0)
#     if strength < 1.0:
#         out = strength * out + (1.0 - strength) * obj
#         out[~om] = obj[~om]
#     return Image.fromarray((out * 255).astype(np.uint8))


# def transfer_metrics(frames, ref_img, obj_img):
#     """Objective read on how far the output moved from object toward reference."""
#     def stats(arr):
#         m = _fg_mask(arr)
#         if m.sum() < 100:
#             return None, None
#         g = arr.mean(2)
#         gy, gx = np.gradient(g)
#         return arr[m].mean(0), float(np.sqrt(gx ** 2 + gy ** 2)[m].mean() * 100)

#     fr = np.stack([np.asarray(f).astype(np.float32) / 255.0 for f in frames[1:]])
#     cols, texs = [], []
#     for a in fr:
#         c, t = stats(a)
#         if c is not None:
#             cols.append(c); texs.append(t)
#     out_rgb = np.mean(cols, 0)
#     ref_rgb, ref_tex = stats(np.asarray(ref_img).astype(np.float32) / 255.0)
#     obj_rgb, _ = stats(np.asarray(obj_img).astype(np.float32) / 255.0)
#     d_ref = float(np.linalg.norm(out_rgb - ref_rgb))
#     d_obj = float(np.linalg.norm(out_rgb - obj_rgb))
#     return {
#         "out_mean_rgb": [round(float(x), 4) for x in out_rgb],
#         "ref_mean_rgb": [round(float(x), 4) for x in ref_rgb],
#         "obj_mean_rgb": [round(float(x), 4) for x in obj_rgb],
#         "dist_to_ref": round(d_ref, 4),
#         "dist_to_obj": round(d_obj, 4),
#         "transfer_ratio": round(d_obj / (d_ref + d_obj + 1e-6), 4),  # >0.5 = closer to reference
#         "out_texture_energy": round(float(np.mean(texs)), 3),
#         "ref_texture_energy": round(ref_tex, 3),
#     }


# # ---------------------------------------------------------------------------
# # Pipeline (loaded once)
# # ---------------------------------------------------------------------------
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

# ckpt = torch.load(args.ckpt, map_location="cpu")
# BIN_EDGES = list(ckpt["bin_edges"])
# N_BINS = len(BIN_EDGES) + 1
# PATCH_T = int(ckpt["patch_t"])
# print(f"ckpt: {N_BINS} bins, edges={BIN_EDGES}, F_tok train={ckpt['f_tok']}")


# def timestep_to_bin(t):
#     b = 0
#     for e in BIN_EDGES:
#         if t >= e:
#             b += 1
#     return b


# swap_modules = []
# for name, module in pipe.dit.named_modules():
#     if name.endswith("self_attn.attn"):
#         module.name = name
#         module.v_scale = 1.0
#         swap_modules.append(module)
# assert len(swap_modules) == 30, f"expected 30 swap layers, got {len(swap_modules)}"

# CURRENT_T = [1000.0]
# LAYER_W = {}    # name -> [per-bin [3,F] tensors]
# LAYER_K = {}    # name -> [per-bin float]


# def _dit_pre_hook(dit, a, kw):
#     t = kw.get("timestep", None)
#     if t is None and len(a) >= 2:
#         t = a[1]
#     if t is not None:
#         CURRENT_T[0] = float(t.flatten()[0].item())


# def _layer_pre_hook(module, a):
#     b = timestep_to_bin(CURRENT_T[0])
#     module.swp = LAYER_W[module.name][b]
#     module.k_scale = LAYER_K[module.name][b]
#     module.swapping_enabled = True


# pipe.dit.register_forward_pre_hook(_dit_pre_hook, with_kwargs=True)
# for m in swap_modules:
#     m.register_forward_pre_hook(_layer_pre_hook)


# def interp_frames(w, f_new):
#     if w.shape[1] == f_new:
#         return w
#     body = F.interpolate(w[:, 1:].unsqueeze(0), size=f_new - 1, mode="linear", align_corners=True).squeeze(0)
#     body = body / body.sum(0, keepdim=True).clamp(min=1e-6)
#     return torch.cat([w[:, :1], body], dim=1)


# def install_weights(cfg, f_tok_infer):
#     """Resolve learned logits -> usable weights under this data point's knobs."""
#     boosts, gammas, kcaps = cfg["ref_boost"], cfg["sharpen_gamma"], cfg["k_cap"]
#     for m in swap_modules:
#         logits = ckpt["swp_logits"][m.name]     # [N_BINS, 3, F_train]
#         klog = ckpt["k_logits"][m.name]
#         ws, ks = [], []
#         for b in range(N_BINS):
#             w = torch.softmax(logits[b].float(), dim=0)
#             if boosts[b] != 1.0:
#                 w[0] = w[0] * boosts[b]
#                 w = w / w.sum(0, keepdim=True).clamp(min=1e-6)
#             if gammas[b] != 1.0:
#                 w = w ** gammas[b]
#                 w = w / w.sum(0, keepdim=True).clamp(min=1e-6)
#             if cfg["frame_profile"] != "learned" and w.shape[1] > 1:
#                 body = w[:, 1:]
#                 agg = body.max(dim=1).values if cfg["frame_profile"] == "flat_max" else body.mean(dim=1)
#                 agg = agg / agg.sum().clamp(min=1e-6)
#                 w[:, 1:] = agg.unsqueeze(1).expand_as(body)
#             n_anchor = max(0, min(cfg["anchor_frames"], w.shape[1]))
#             if n_anchor > 0:
#                 w[:, :n_anchor] = torch.tensor([[0.0], [1.0], [0.0]]).expand(3, n_anchor)
#             ws.append(interp_frames(w, f_tok_infer).to("cuda", torch.bfloat16))
#             ks.append(min(torch.sigmoid(klog[b]).item(), kcaps[b]))
#         LAYER_W[m.name] = ws
#         LAYER_K[m.name] = ks


# # ---------------------------------------------------------------------------
# # Main loop
# # ---------------------------------------------------------------------------
# def nth_frame(folder, idx):
#     fs = sorted(f for f in os.listdir(folder) if f.lower().endswith((".png", ".jpg", ".jpeg")))
#     assert fs, f"no images in {folder}"
#     return os.path.join(folder, fs[min(idx, len(fs) - 1)])


# os.makedirs(args.output_dir, exist_ok=True)
# print(f"\n{len(DATA_POINTS)} data point(s)\n")

# for i, dp in enumerate(DATA_POINTS):
#     cfg = DEFAULTS.copy()
#     cfg.update(dp)
#     if args.no_neutralize:
#         cfg["neutralize_mid"] = False

#     item = cfg["item"]
#     item_dir = os.path.join(args.data_dir, item)
#     ref_path = cfg.get("reference_image_path") or nth_frame(os.path.join(item_dir, "ref"), cfg["ref_frame_idx"])
#     obj_path = cfg.get("object_image_path") or nth_frame(os.path.join(item_dir, "obj"), cfg["obj_frame_idx"])

#     tag = "neutral" if cfg["neutralize_mid"] else "raw"
#     dir_name = f"{item}_{tag}_fp-{cfg['frame_profile']}"
#     out_dir = os.path.join(args.output_dir, dir_name)
#     pred_dir = os.path.join(out_dir, "pred")
#     last_frame = os.path.join(pred_dir, f"{cfg['num_frames'] - 2:03d}.png")

#     if os.path.exists(last_frame) and not args.overwrite:
#         print(f"[{i+1}/{len(DATA_POINTS)}] skip (exists): {dir_name}")
#         continue
#     os.makedirs(pred_dir, exist_ok=True)

#     torch.manual_seed(cfg["seed"]); np.random.seed(cfg["seed"])
#     torch.cuda.manual_seed(cfg["seed"]); random.seed(cfg["seed"])

#     size = (cfg["width"], cfg["height"])
#     ref_img = load_rgb(ref_path, size)
#     obj_img = load_rgb(obj_path, size)
#     mid_cond = neutralize_mid_condition(obj_img, ref_img, cfg["neutralize_strength"]) \
#         if cfg["neutralize_mid"] else obj_img
#     mid_cond.save(os.path.join(out_dir, "mid_condition_used.png"))

#     f_lat = (cfg["num_frames"] - 1) // 4 + 1
#     install_weights(cfg, f_lat // PATCH_T)

#     print(f"[{i+1}/{len(DATA_POINTS)}] {dir_name}\n"
#           f"    boost={cfg['ref_boost']} gamma={cfg['sharpen_gamma']} k_cap={cfg['k_cap']}\n"
#           f"    frame_profile={cfg['frame_profile']} anchor={cfg['anchor_frames']} neutralize={cfg['neutralize_mid']}")

#     videos = pipe(
#         prompts=PROMPTS,
#         negative_prompt=NEGATIVE,
#         input_images=[ref_img, mid_cond, obj_img],   # mid gets the neutralized condition
#         height=cfg["height"],
#         width=cfg["width"],
#         num_frames=cfg["num_frames"],
#         seed=cfg["seed"],
#         swap_range=(0.0, 1.0),
#     )

#     mid = videos[1]
#     for j, frame in enumerate(mid[1:]):
#         frame.save(os.path.join(pred_dir, f"{j:03d}.png"))
#     save_video(mid, os.path.join(out_dir, "vid_mid.mp4"), fps=15, quality=5)
#     if args.save_all_streams:
#         save_video(videos[0], os.path.join(out_dir, "vid_ref.mp4"), fps=15, quality=5)
#         save_video(videos[2], os.path.join(out_dir, "vid_obj.mp4"), fps=15, quality=5)

#     metrics = transfer_metrics(mid, ref_img, obj_img)
#     with open(os.path.join(out_dir, "metrics.json"), "w") as f:
#         json.dump({"config": {k: v for k, v in cfg.items()},
#                    "ckpt": args.ckpt, "ref_path": ref_path, "obj_path": obj_path,
#                    "metrics": metrics}, f, indent=2)
#     print(f"    -> dist_to_ref={metrics['dist_to_ref']} dist_to_obj={metrics['dist_to_obj']} "
#           f"transfer_ratio={metrics['transfer_ratio']} texture={metrics['out_texture_energy']} "
#           f"(ref {metrics['ref_texture_energy']})")

#     del videos, mid
#     torch.cuda.empty_cache(); gc.collect()

# print("\nDone. transfer_ratio > 0.5 means the output is closer to the reference than the object.")

# """
# run_material_transfer.py — Wan2.2-TI2V-5B object-material transfer, batch driver.

# Takes the useful patterns from the mvpbr/SEVA test driver (declarative DATA_POINTS
# with per-pair overrides, DEFAULTS merge, deterministic per-point seeding,
# skip-if-exists, pred/000.png output layout) and combines them with the swap
# machinery tuned in this repo:

#   * per-bin ref_boost / sharpen_gamma / k_cap  (overridable PER PAIR)
#   * frame_profile flat_max            -> material at full strength from frame 1,
#                                          no ramp-in across the orbit
#   * NEUTRALIZED MID CONDITIONING      -> the key fix for high-contrast pairs.
#     The mid stream is normally conditioned on the object's own image, which
#     bakes the object's material (esp. brightness) into every frame; a convex
#     K/V mix then cannot travel a large color gap (measured: wood cup val=176
#     -> target val=60 was unreachable). Here the mid condition image is rebuilt
#     from the object's LUMINANCE only (geometry/shading preserved, corr 0.99,
#     silhouette identical) and re-statisticized to the reference's per-channel
#     mean/std. Material removed, geometry intact, gap pre-closed.

#   * writes frames to <out>/<dir_name>/pred/000.png..020.png (mvpbr layout, so
#     existing eval tooling works), plus vid_mid.mp4 and metrics.json with
#     objective transfer numbers (color distance to ref vs obj, texture energy).

# Pipeline and swap params are loaded ONCE and reused across all data points.

# Usage:
#   python wan_5b_swap/run_material_transfer.py --ckpt <swap_v4_step_4000.pt>
#   python wan_5b_swap/run_material_transfer.py --ckpt <...> --no_neutralize   # A/B the fix
# """

# import argparse
# import gc
# import json
# import os
# import random

# import numpy as np
# import torch
# import torch.nn.functional as F
# from PIL import Image

# from diffsynth.pipelines.wan_video import ModelConfig, WanVideoPipeline
# from diffsynth.utils.data import save_video

# os.environ.setdefault("MODELSCOPE_CACHE", "/data/modelscope")
# os.environ.setdefault("DIFFSYNTH_MODEL_BASE_PATH", "/data/modelscope")

# # ---------------------------------------------------------------------------
# # Data points — edit these. Per-pair keys override DEFAULTS.
# # Set image paths either via DATA_DIR + names, or explicit *_image_path keys.
# # ---------------------------------------------------------------------------
# DATA_DIR = "/home/keshav/FROMAT/mvpbr-main/outputs/seva"

# DEFAULTS = {
#     # swap knobs, per noise bin (low -> high noise)
#     "ref_boost": [6.0, 3.0, 1.0, 1.0, 1.0],
#     "sharpen_gamma": [3.0, 2.0, 1.0, 1.0, 1.0],
#     "k_cap": [0.15, 0.25, 0.30, 0.40, 0.40],
#     "frame_profile": "flat_max",     # learned | flat_max | flat_mean
#                                        # flat_max broadcasts each layer's PEAK per-frame
#                                        # weight to every frame -- if that peak is a
#                                        # training-noise spike, every frame inherits it.
#                                        # flat_mean is the safer default.
#     "anchor_frames": 1,
#     # Per-layer K-scale override: caps k_scale for specific block indices regardless
#     # of the per-bin k_cap. Targets the early, high-noise layers identified as
#     # geometry-migration risks (e.g. L00 bin3 learned ref=0.667/k=0.94, L03 bin4
#     # k=0.84) -- these decide overall SHAPE, so keep their attention geometry native.
#     # {block_idx: [cap_bin0, ..., cap_bin4]}
#     "layer_k_override": {
#         0: [0.10, 0.10, 0.10, 0.05, 0.05],
#         1: [0.10, 0.10, 0.10, 0.05, 0.05],
#         2: [0.15, 0.15, 0.15, 0.10, 0.10],
#         3: [0.15, 0.15, 0.15, 0.10, 0.10],
#     },
#     # conditioning
#     "neutralize_mid": True,
#     "neutralize_strength": 1.0,       # 0..1 blend toward the neutralized image
#     # generation
#     "num_frames": 25,
#     "height": 480,
#     "width": 480,
#     "seed": 25,
#     "obj_frame_idx": 0,
#     "ref_frame_idx": 0,
# }

# DATA_POINTS = [
#     {"item": "1684_leather_tiles_e9123d73d667417596ec0ea7c9ffd34c_elev10_input_rot14_kiara_1_dawn_4k_orbit"},

#     # per-pair overrides, e.g. a high-contrast pair that needs more push:
#     # {"item": "<cup_item_dir>", "ref_boost": [8.0, 4.0, 1.0, 1.0, 1.0]},
#     # {"item": "<some_item>", "neutralize_mid": False},          # A/B one pair
#     # {"item": "<some_item>", "frame_profile": "learned"},
# ]

# # ---------------------------------------------------------------------------
# parser = argparse.ArgumentParser()
# parser.add_argument("--ckpt", required=True)
# parser.add_argument("--output_dir", default="outputs/material_transfer")
# parser.add_argument("--data_dir", default=DATA_DIR)
# parser.add_argument("--no_neutralize", action="store_true", help="force neutralize_mid off everywhere (A/B)")
# parser.add_argument("--overwrite", action="store_true", help="regenerate even if outputs exist")
# parser.add_argument("--save_all_streams", action="store_true")
# args = parser.parse_args()

# NEGATIVE = ("blur, low quality, static, deformed, ugly, flat, bad lighting, text, watermark, "
#             "bad proportions, unnatural movement, jittery camera")
# PROMPTS = [
#     "A full 360 degree orbital camera rotating to the right around a sphere made of a material. "
#     "Photorealistic, 3D rendering, cinematic studio lighting.",
#     "A full 360 degree orbital camera rotating to the right around an object. "
#     "Photorealistic, 3D rendering, high glossy reflection, cinematic studio lighting.",
#     "A full 360 degree orbital camera rotating to the right around an object. "
#     "Photorealistic, 3D rendering, cinematic studio lighting.",
# ]

# # ---------------------------------------------------------------------------
# # Image helpers
# # ---------------------------------------------------------------------------
# def load_rgb(path, size):
#     img = Image.open(path).convert("RGBA")
#     bg = Image.new("RGBA", img.size, (255, 255, 255, 255))
#     return Image.alpha_composite(bg, img).convert("RGB").resize(size, Image.BICUBIC)


# def _fg_mask(arr):
#     return arr.mean(2) < 0.9


# def neutralize_mid_condition(obj_img, ref_img, strength=1.0):
#     """Rebuild the object image from its luminance only, re-statisticized to the
#     reference's per-channel mean/std. Removes the object's material while
#     preserving geometry/shading (validated: shading corr 0.99, silhouette identical)."""
#     obj = np.asarray(obj_img).astype(np.float32) / 255.0
#     ref = np.asarray(ref_img).astype(np.float32) / 255.0
#     om, rm = _fg_mask(obj), _fg_mask(ref)
#     if om.sum() < 100 or rm.sum() < 100:
#         return obj_img  # degenerate mask, leave untouched
#     gray = obj.mean(2)
#     g = gray[om]
#     g_n = (g - g.mean()) / (g.std() + 1e-6)
#     out = obj.copy()
#     for c in range(3):
#         rc = ref[..., c][rm]
#         out[..., c][om] = np.clip(g_n * rc.std() + rc.mean(), 0.0, 1.0)
#     if strength < 1.0:
#         out = strength * out + (1.0 - strength) * obj
#         out[~om] = obj[~om]
#     return Image.fromarray((out * 255).astype(np.uint8))


# def transfer_metrics(frames, ref_img, obj_img):
#     """Objective read on how far the output moved from object toward reference,
#     plus a shape-drift check: does the silhouette's aspect ratio / footprint
#     stay close to the object's across the orbit, or drift toward the reference's?"""
#     def stats(arr):
#         m = _fg_mask(arr)
#         if m.sum() < 100:
#             return None, None, None
#         g = arr.mean(2)
#         gy, gx = np.gradient(g)
#         ys, xs = np.where(m)
#         h, w = ys.max() - ys.min(), max(xs.max() - xs.min(), 1)
#         return arr[m].mean(0), float(np.sqrt(gx ** 2 + gy ** 2)[m].mean() * 100), h / w

#     fr = np.stack([np.asarray(f).astype(np.float32) / 255.0 for f in frames[1:]])
#     cols, texs, aspects = [], [], []
#     for a in fr:
#         c, t, asp = stats(a)
#         if c is not None:
#             cols.append(c); texs.append(t); aspects.append(asp)
#     out_rgb = np.mean(cols, 0)
#     ref_rgb, ref_tex, ref_aspect = stats(np.asarray(ref_img).astype(np.float32) / 255.0)
#     obj_rgb, _, obj_aspect = stats(np.asarray(obj_img).astype(np.float32) / 255.0)
#     d_ref = float(np.linalg.norm(out_rgb - ref_rgb))
#     d_obj = float(np.linalg.norm(out_rgb - obj_rgb))
#     aspects = np.array(aspects)
#     # drift: does aspect ratio move away from the object's own first-frame value
#     # over the course of the orbit (toward the reference's, e.g. a sphere -> 1.0)?
#     aspect_drift = float(aspects[-1] - aspects[0]) if len(aspects) > 1 else 0.0
#     return {
#         "out_mean_rgb": [round(float(x), 4) for x in out_rgb],
#         "ref_mean_rgb": [round(float(x), 4) for x in ref_rgb],
#         "obj_mean_rgb": [round(float(x), 4) for x in obj_rgb],
#         "dist_to_ref": round(d_ref, 4),
#         "dist_to_obj": round(d_obj, 4),
#         "transfer_ratio": round(d_obj / (d_ref + d_obj + 1e-6), 4),  # >0.5 = closer to reference
#         "out_texture_energy": round(float(np.mean(texs)), 3),
#         "ref_texture_energy": round(ref_tex, 3),
#         "obj_aspect_ratio": round(float(obj_aspect), 3),
#         "ref_aspect_ratio": round(float(ref_aspect), 3),
#         "out_aspect_first_frame": round(float(aspects[0]), 3) if len(aspects) else None,
#         "out_aspect_last_frame": round(float(aspects[-1]), 3) if len(aspects) else None,
#         "aspect_drift_across_orbit": round(aspect_drift, 3),
#         "shape_warning": bool(abs(aspect_drift) > 0.3),  # flag likely K-driven geometry migration
#     }


# # ---------------------------------------------------------------------------
# # Pipeline (loaded once)
# # ---------------------------------------------------------------------------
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

# ckpt = torch.load(args.ckpt, map_location="cpu")
# BIN_EDGES = list(ckpt["bin_edges"])
# N_BINS = len(BIN_EDGES) + 1
# PATCH_T = int(ckpt["patch_t"])
# print(f"ckpt: {N_BINS} bins, edges={BIN_EDGES}, F_tok train={ckpt['f_tok']}")


# def timestep_to_bin(t):
#     b = 0
#     for e in BIN_EDGES:
#         if t >= e:
#             b += 1
#     return b


# swap_modules = []
# for name, module in pipe.dit.named_modules():
#     if name.endswith("self_attn.attn"):
#         module.name = name
#         module.v_scale = 1.0
#         swap_modules.append(module)
# assert len(swap_modules) == 30, f"expected 30 swap layers, got {len(swap_modules)}"

# CURRENT_T = [1000.0]
# LAYER_W = {}    # name -> [per-bin [3,F] tensors]
# LAYER_K = {}    # name -> [per-bin float]


# def _dit_pre_hook(dit, a, kw):
#     t = kw.get("timestep", None)
#     if t is None and len(a) >= 2:
#         t = a[1]
#     if t is not None:
#         CURRENT_T[0] = float(t.flatten()[0].item())


# def _layer_pre_hook(module, a):
#     b = timestep_to_bin(CURRENT_T[0])
#     module.swp = LAYER_W[module.name][b]
#     module.k_scale = LAYER_K[module.name][b]
#     module.swapping_enabled = True


# pipe.dit.register_forward_pre_hook(_dit_pre_hook, with_kwargs=True)
# for m in swap_modules:
#     m.register_forward_pre_hook(_layer_pre_hook)


# def interp_frames(w, f_new):
#     if w.shape[1] == f_new:
#         return w
#     body = F.interpolate(w[:, 1:].unsqueeze(0), size=f_new - 1, mode="linear", align_corners=True).squeeze(0)
#     body = body / body.sum(0, keepdim=True).clamp(min=1e-6)
#     return torch.cat([w[:, :1], body], dim=1)


# def install_weights(cfg, f_tok_infer):
#     """Resolve learned logits -> usable weights under this data point's knobs."""
#     boosts, gammas, kcaps = cfg["ref_boost"], cfg["sharpen_gamma"], cfg["k_cap"]
#     layer_override = cfg.get("layer_k_override", {})
#     for m in swap_modules:
#         block_idx = int(m.name.split(".")[1])
#         logits = ckpt["swp_logits"][m.name]     # [N_BINS, 3, F_train]
#         klog = ckpt["k_logits"][m.name]
#         ws, ks = [], []
#         for b in range(N_BINS):
#             w = torch.softmax(logits[b].float(), dim=0)
#             if boosts[b] != 1.0:
#                 w[0] = w[0] * boosts[b]
#                 w = w / w.sum(0, keepdim=True).clamp(min=1e-6)
#             if gammas[b] != 1.0:
#                 w = w ** gammas[b]
#                 w = w / w.sum(0, keepdim=True).clamp(min=1e-6)
#             if cfg["frame_profile"] != "learned" and w.shape[1] > 1:
#                 body = w[:, 1:]
#                 agg = body.max(dim=1).values if cfg["frame_profile"] == "flat_max" else body.mean(dim=1)
#                 agg = agg / agg.sum().clamp(min=1e-6)
#                 w[:, 1:] = agg.unsqueeze(1).expand_as(body)
#             n_anchor = max(0, min(cfg["anchor_frames"], w.shape[1]))
#             if n_anchor > 0:
#                 w[:, :n_anchor] = torch.tensor([[0.0], [1.0], [0.0]]).expand(3, n_anchor)
#             ws.append(interp_frames(w, f_tok_infer).to("cuda", torch.bfloat16))
#             k_cap_effective = kcaps[b]
#             if block_idx in layer_override:
#                 k_cap_effective = min(k_cap_effective, layer_override[block_idx][b])
#             ks.append(min(torch.sigmoid(klog[b]).item(), k_cap_effective))
#         LAYER_W[m.name] = ws
#         LAYER_K[m.name] = ks


# # ---------------------------------------------------------------------------
# # Main loop
# # ---------------------------------------------------------------------------
# def nth_frame(folder, idx):
#     fs = sorted(f for f in os.listdir(folder) if f.lower().endswith((".png", ".jpg", ".jpeg")))
#     assert fs, f"no images in {folder}"
#     return os.path.join(folder, fs[min(idx, len(fs) - 1)])


# os.makedirs(args.output_dir, exist_ok=True)
# print(f"\n{len(DATA_POINTS)} data point(s)\n")

# for i, dp in enumerate(DATA_POINTS):
#     cfg = DEFAULTS.copy()
#     cfg.update(dp)
#     if args.no_neutralize:
#         cfg["neutralize_mid"] = False

#     item = cfg["item"]
#     item_dir = os.path.join(args.data_dir, item)
#     ref_path = cfg.get("reference_image_path") or nth_frame(os.path.join(item_dir, "ref"), cfg["ref_frame_idx"])
#     obj_path = cfg.get("object_image_path") or nth_frame(os.path.join(item_dir, "obj"), cfg["obj_frame_idx"])

#     tag = "neutral" if cfg["neutralize_mid"] else "raw"
#     dir_name = f"{item}_{tag}_fp-{cfg['frame_profile']}"
#     out_dir = os.path.join(args.output_dir, dir_name)
#     pred_dir = os.path.join(out_dir, "pred")
#     last_frame = os.path.join(pred_dir, f"{cfg['num_frames'] - 2:03d}.png")

#     if os.path.exists(last_frame) and not args.overwrite:
#         print(f"[{i+1}/{len(DATA_POINTS)}] skip (exists): {dir_name}")
#         continue
#     os.makedirs(pred_dir, exist_ok=True)

#     torch.manual_seed(cfg["seed"]); np.random.seed(cfg["seed"])
#     torch.cuda.manual_seed(cfg["seed"]); random.seed(cfg["seed"])

#     size = (cfg["width"], cfg["height"])
#     ref_img = load_rgb(ref_path, size)
#     obj_img = load_rgb(obj_path, size)
#     mid_cond = neutralize_mid_condition(obj_img, ref_img, cfg["neutralize_strength"]) \
#         if cfg["neutralize_mid"] else obj_img
#     mid_cond.save(os.path.join(out_dir, "mid_condition_used.png"))

#     f_lat = (cfg["num_frames"] - 1) // 4 + 1
#     install_weights(cfg, f_lat // PATCH_T)

#     print(f"[{i+1}/{len(DATA_POINTS)}] {dir_name}\n"
#           f"    boost={cfg['ref_boost']} gamma={cfg['sharpen_gamma']} k_cap={cfg['k_cap']}\n"
#           f"    frame_profile={cfg['frame_profile']} anchor={cfg['anchor_frames']} neutralize={cfg['neutralize_mid']}")

#     videos = pipe(
#         prompts=PROMPTS,
#         negative_prompt=NEGATIVE,
#         input_images=[ref_img, mid_cond, obj_img],   # mid gets the neutralized condition
#         height=cfg["height"],
#         width=cfg["width"],
#         num_frames=cfg["num_frames"],
#         seed=cfg["seed"],
#         swap_range=(0.0, 1.0),
#     )

#     mid = videos[1]
#     for j, frame in enumerate(mid[1:]):
#         frame.save(os.path.join(pred_dir, f"{j:03d}.png"))
#     save_video(mid, os.path.join(out_dir, "vid_mid.mp4"), fps=15, quality=5)
#     if args.save_all_streams:
#         save_video(videos[0], os.path.join(out_dir, "vid_ref.mp4"), fps=15, quality=5)
#         save_video(videos[2], os.path.join(out_dir, "vid_obj.mp4"), fps=15, quality=5)

#     metrics = transfer_metrics(mid, ref_img, obj_img)
#     with open(os.path.join(out_dir, "metrics.json"), "w") as f:
#         json.dump({"config": {k: v for k, v in cfg.items()},
#                    "ckpt": args.ckpt, "ref_path": ref_path, "obj_path": obj_path,
#                    "metrics": metrics}, f, indent=2)
#     print(f"    -> dist_to_ref={metrics['dist_to_ref']} dist_to_obj={metrics['dist_to_obj']} "
#           f"transfer_ratio={metrics['transfer_ratio']} texture={metrics['out_texture_energy']} "
#           f"(ref {metrics['ref_texture_energy']})")
#     print(f"    -> aspect ratio: obj={metrics['obj_aspect_ratio']} ref={metrics['ref_aspect_ratio']} "
#           f"| output frame1->last: {metrics['out_aspect_first_frame']} -> {metrics['out_aspect_last_frame']} "
#           f"(drift={metrics['aspect_drift_across_orbit']:+.3f})"
#           + ("   !!! SHAPE WARNING: geometry likely migrating toward reference" if metrics["shape_warning"] else ""))

#     del videos, mid
#     torch.cuda.empty_cache(); gc.collect()

# print("\nDone. transfer_ratio > 0.5 means the output is closer to the reference than the object.")



# """
# run_material_transfer.py — Wan2.2-TI2V-5B object-material transfer.

# VALIDATED CONFIGURATION (this is now the default)
# -------------------------------------------------
# Determined empirically on a 3-item held-out set. The winning setup uses NONE of
# the trained swap parameters:

#   1. PINNED OBJ ORBIT. The obj stream is pinned to the real SEVA orbit latents,
#      noised to each step's sigma, instead of being left to hallucinate an orbit
#      from a single frame. The orbit was always on disk; the old code took
#      nth_frame(obj, 0) and discarded the other 20 frames. That was the single
#      largest defect in the pipeline.

#   2. PURE-K ROUTING. swp = [0, 1, 0] at the anchored frame 0, [0, 0, 1] (all
#      obj) elsewhere -- K carries GEOMETRY from the object. k_scale = 0.7.

#   3. NATIVE V + NEUTRALIZED CONDITIONING. v_scale = 0.0 leaves V native; the
#      material's COLOUR arrives via neutralize_mid_condition, which restatisticizes
#      the conditioning image to the reference's per-channel mean/std. Colour was
#      never coming from the learned V mix -- the learned mix was interfering with
#      it (gt_color_l2 0.245 -> 0.047 on metal once removed).

# MEASURED (held-out, vs ground truth, foreground-masked)
#                         learned (v4)      pure-K k=0.7
#   metal   gt_rmse_fg        0.581            0.244
#           silhouette_iou    0.433            0.980
#           gt_color_l2       0.245            0.049
#   rocks   gt_rmse_fg        0.193            0.200
#           silhouette_iou    0.975            0.975
#   cobble  gt_rmse_fg        0.451            0.463
#           silhouette_iou    0.494            0.454   (see KNOWN LIMITATION)

# k_scale has a broad plateau on metal from 0.7 to 1.0 (iou 0.980/0.980/0.973)
# and a cliff below (0.686 at k=0.5). 0.7 is preferred over 0.9 because
# cobblestones stays stable there (aspect_drift -0.027 vs -1.499 at k=0.9).

# KNOWN LIMITATION
# Objects with a high silhouette aspect ratio fail. Confirmed points: aspect 1.0
# works, 1.553 works, 2.384 fails. The failure is NOT k_scale-related -- fg_frac
# sits at ~0.10 against a true 0.164 across every k, and the per-frame IoU curve
# opens at 0.82 on the FIRST generated frame (metal opens at 0.99). The model
# renders a compact blob rather than a tall thin object from frame 1 onward. This
# is a representational limit, not attention routing or temporal drift.

#   python run_material_transfer.py --ckpt <swap_v4_step_4000.pt>
#   python run_material_transfer.py --ckpt <...> --routing learned   # old behaviour
#   python run_material_transfer.py --ckpt <...> --no_pin            # A/B the orbit pin
#   python run_material_transfer.py --ckpt <...> --k_scale 0.9
# """

# import argparse
# import gc
# import json
# import os
# import random

# import numpy as np
# import torch
# import torch.nn.functional as F
# from PIL import Image

# from diffsynth.pipelines.wan_video import ModelConfig, WanVideoPipeline
# from diffsynth.utils.data import save_video
# import diffsynth.pipelines.wan_video as wv

# os.environ.setdefault("MODELSCOPE_CACHE", "/data/modelscope")
# os.environ.setdefault("DIFFSYNTH_MODEL_BASE_PATH", "/data/modelscope")

# DATA_DIR = "/home/keshav/FROMAT/mvpbr-main/outputs/seva"

# DEFAULTS = {
#     # --- routing (validated config) ---------------------------------------
#     "routing": "pure_k",        # pure_k | learned
#     "k_scale": 0.7,             # plateau 0.7-1.0; cliff below 0.7
#     "v_scale": 0.0,             # 0.0 = native V (verified: texture_ratio 0.99,
#                                 #  so attention is NOT collapsing to residual)
#     "pin_obj_orbit": True,      # feed the real SEVA orbit to the obj stream

#     # --- conditioning ------------------------------------------------------
#     "neutralize_mid": True,     # this is where COLOUR comes from -- do not disable
#     "neutralize_strength": 1.0,

#     # --- legacy knobs: only used when routing == "learned" -----------------
#     # Retained for A/B only. These were tuned against transfer_ratio, a proxy
#     # that disagrees with ground truth; ref_boost=6.0 pushed output AWAY from
#     # the reference (dist_to_ref 0.294 -> 0.674 on metal).
#     "ref_boost": [6.0, 3.0, 1.0, 1.0, 1.0],
#     "sharpen_gamma": [3.0, 2.0, 1.0, 1.0, 1.0],
#     "k_cap": [0.15, 0.25, 0.30, 0.40, 0.40],
#     "frame_profile": "flat_max",
#     "anchor_frames": 1,
#     "layer_k_override": {
#         0: [0.10, 0.10, 0.10, 0.05, 0.05],
#         1: [0.10, 0.10, 0.10, 0.05, 0.05],
#         2: [0.15, 0.15, 0.15, 0.10, 0.10],
#         3: [0.15, 0.15, 0.15, 0.10, 0.10],
#     },

#     # --- generation --------------------------------------------------------
#     "num_frames": 25,
#     "num_inference_steps": 20,
#     "height": 480,
#     "width": 480,
#     "seed": 25,
#     "obj_frame_idx": 0,
#     "ref_frame_idx": 0,
# }

# DATA_POINTS = [
#     {"item": "1581_cobblestones_22b468e9c6ea460086dca7e8c9839ae6_elev10_input_rot14_kiara_1_dawn_4k_orbit"},
#     # {"item": "<some_item>", "k_scale": 0.9},
#     # {"item": "<some_item>", "routing": "learned"},     # A/B one pair
# ]

# # ---------------------------------------------------------------------------
# parser = argparse.ArgumentParser()
# parser.add_argument("--ckpt", required=True)
# parser.add_argument("--output_dir", default="outputs/material_transfer")
# parser.add_argument("--data_dir", default=DATA_DIR)
# parser.add_argument("--routing", default=None, choices=["pure_k", "learned"])
# parser.add_argument("--k_scale", type=float, default=None)
# parser.add_argument("--no_pin", action="store_true", help="do NOT pin the obj orbit (A/B)")
# parser.add_argument("--no_neutralize", action="store_true")
# parser.add_argument("--overwrite", action="store_true")
# parser.add_argument("--save_all_streams", action="store_true")
# parser.add_argument("--steps", type=int, default=None)
# args = parser.parse_args()

# assert args.ckpt.endswith(".pt"), (
#     f"expected a .pt checkpoint, got {args.ckpt} -- the .json sidecar is a summary, "
#     f"not loadable weights")

# NEGATIVE = ("blur, low quality, static, deformed, ugly, flat, bad lighting, text, watermark, "
#             "bad proportions, unnatural movement, jittery camera")
# PROMPTS = [
#     "A full 360 degree orbital camera rotating to the right around a sphere made of a material. "
#     "Photorealistic, 3D rendering, cinematic studio lighting.",
#     "A full 360 degree orbital camera rotating to the right around an object. "
#     "Photorealistic, 3D rendering, high glossy reflection, cinematic studio lighting.",
#     "A full 360 degree orbital camera rotating to the right around an object. "
#     "Photorealistic, 3D rendering, cinematic studio lighting.",
# ]


# # ---------------------------------------------------------------------------
# # Image helpers
# # ---------------------------------------------------------------------------
# def load_rgb(path, size):
#     img = Image.open(path).convert("RGBA")
#     bg = Image.new("RGBA", img.size, (255, 255, 255, 255))
#     return Image.alpha_composite(bg, img).convert("RGB").resize(size, Image.BICUBIC)


# def _fg_mask(arr):
#     return arr.mean(2) < 0.9


# def load_orbit(folder, size, num_frames):
#     """Full orbit, padded to num_frames by repeating the last frame."""
#     fs = sorted(f for f in os.listdir(folder)
#                 if f.lower().endswith((".png", ".jpg", ".jpeg")))[:21]
#     assert fs, f"no images in {folder}"
#     frames = [load_rgb(os.path.join(folder, f), size) for f in fs]
#     while len(frames) < num_frames:
#         frames.append(frames[-1])
#     return frames


# def neutralize_mid_condition(obj_img, ref_img, strength=1.0):
#     """Rebuild the object image from its luminance only, restatisticized to the
#     reference's per-channel mean/std. THIS IS THE COLOUR PATH -- with v_scale=0
#     the learned V mix contributes nothing, and colour reaches the output via
#     this conditioning image. Geometry/shading preserved (shading corr 0.99)."""
#     obj = np.asarray(obj_img).astype(np.float32) / 255.0
#     ref = np.asarray(ref_img).astype(np.float32) / 255.0
#     om, rm = _fg_mask(obj), _fg_mask(ref)
#     if om.sum() < 100 or rm.sum() < 100:
#         return obj_img
#     gray = obj.mean(2)
#     g = gray[om]
#     g_n = (g - g.mean()) / (g.std() + 1e-6)
#     out = obj.copy()
#     for c in range(3):
#         rc = ref[..., c][rm]
#         out[..., c][om] = np.clip(g_n * rc.std() + rc.mean(), 0.0, 1.0)
#     if strength < 1.0:
#         out = strength * out + (1.0 - strength) * obj
#         out[~om] = obj[~om]
#     return Image.fromarray((out * 255).astype(np.uint8))


# def transfer_metrics(frames, ref_img, obj_img, obj_orbit=None):
#     """READ transfer_ratio AND silhouette/aspect TOGETHER. transfer_ratio alone
#     is a proxy that assumes the answer has the reference SPHERE's mean colour;
#     it disagrees with ground truth and should not be optimised against."""
#     def stats(arr):
#         m = _fg_mask(arr)
#         if m.sum() < 100:
#             return None, None, None
#         g = arr.mean(2)
#         gy, gx = np.gradient(g)
#         ys, xs = np.where(m)
#         h, w = max(ys.max() - ys.min(), 1), max(xs.max() - xs.min(), 1)
#         return arr[m].mean(0), float(np.sqrt(gx ** 2 + gy ** 2)[m].mean() * 100), h / w

#     fr = np.stack([np.asarray(f).astype(np.float32) / 255.0 for f in frames[1:]])
#     cols, texs, aspects = [], [], []
#     for a in fr:
#         c, t, asp = stats(a)
#         if c is not None:
#             cols.append(c); texs.append(t); aspects.append(asp)
#     out_rgb = np.mean(cols, 0)
#     ref_rgb, ref_tex, ref_aspect = stats(np.asarray(ref_img).astype(np.float32) / 255.0)
#     obj_rgb, _, obj_aspect = stats(np.asarray(obj_img).astype(np.float32) / 255.0)
#     d_ref = float(np.linalg.norm(out_rgb - ref_rgb))
#     d_obj = float(np.linalg.norm(out_rgb - obj_rgb))
#     aspects = np.array(aspects)
#     drift = float(aspects[-1] - aspects[0]) if len(aspects) > 1 else 0.0

#     m = {
#         "dist_to_ref": round(d_ref, 4),
#         "dist_to_obj": round(d_obj, 4),
#         "transfer_ratio": round(d_obj / (d_ref + d_obj + 1e-6), 4),
#         "texture_ratio": round(float(np.mean(texs)) / (ref_tex + 1e-6), 4),
#         "out_texture_energy": round(float(np.mean(texs)), 3),
#         "ref_texture_energy": round(ref_tex, 3),
#         "obj_aspect_ratio": round(float(obj_aspect), 3),
#         "aspect_drift_across_orbit": round(drift, 3),
#         "shape_warning": bool(abs(drift) > 0.3),
#         "shape_test_valid": bool(abs(float(obj_aspect) - 1.0) > 0.25),
#         # aspect > ~2.0 is the documented failure regime
#         "high_aspect_risk": bool(float(obj_aspect) > 2.0),
#     }
#     if obj_orbit is not None:
#         # silhouette IoU vs the object's own orbit: the direct shape number,
#         # immune to the orbit-closure assumption in aspect_drift
#         truth = np.stack([np.asarray(f).astype(np.float32) / 255.0 for f in obj_orbit[1:]])
#         n = min(len(fr), len(truth))
#         a, b = fr[:n].mean(-1) < 0.9, truth[:n].mean(-1) < 0.9
#         ious = [(a[i] & b[i]).sum() / ((a[i] | b[i]).sum() + 1e-6) for i in range(n)]
#         m["silhouette_iou"] = round(float(np.mean(ious)), 4)
#         m["silhouette_iou_first_frame"] = round(float(ious[0]), 4)
#     return m


# # ---------------------------------------------------------------------------
# # Pipeline
# # ---------------------------------------------------------------------------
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

# ckpt = torch.load(args.ckpt, map_location="cpu", weights_only=False)
# BIN_EDGES = list(ckpt["bin_edges"])
# N_BINS = len(BIN_EDGES) + 1
# PATCH_T = int(ckpt["patch_t"])
# F_TOK_TRAIN = int(ckpt["f_tok"])
# print(f"ckpt: {N_BINS} bins, edges={BIN_EDGES}, F_tok train={F_TOK_TRAIN}")


# def timestep_to_bin(t):
#     b = 0
#     for e in BIN_EDGES:
#         if t >= e:
#             b += 1
#     return b


# swap_modules = []
# for name, module in pipe.dit.named_modules():
#     if name.endswith("self_attn.attn"):
#         module.name = name
#         module.v_scale = 1.0
#         swap_modules.append(module)
# assert len(swap_modules) == 30, f"expected 30 swap layers, got {len(swap_modules)}"

# CURRENT_T = [1000.0]
# LAYER_W = {}
# LAYER_K = {}
# CFG = {}          # active data point config, set per item

# # ---------------------------------------------------------------------------
# # Bin tracking + obj-orbit pinning.
# # A forward_pre_hook on pipe.dit is NOT sufficient -- if the pipeline reaches the
# # DiT via model_fn_wan_video or dit.forward(), __call__ is bypassed and the hook
# # silently never runs, freezing CURRENT_T at 1000.0 (top bin) for every step.
# # Patch all three paths and count firings.
# # ---------------------------------------------------------------------------
# PIN = {"lat": None, "noise": None, "fired": 0, "pinned": 0}
# _orig_fn = wv.model_fn_wan_video
# _orig_fwd = pipe.dit.forward


# def _sigma_for(t_val):
#     ts = pipe.scheduler.timesteps.to("cpu")
#     i = int(torch.argmin((ts - t_val).abs()).item())
#     return float(pipe.scheduler.sigmas[i])


# def _intercept(latents, t):
#     if t is None:
#         return
#     CURRENT_T[0] = float(t.flatten()[0].item())
#     PIN["fired"] += 1
#     if latents is None or PIN["lat"] is None or latents.shape[0] <= 2:
#         return
#     s = _sigma_for(CURRENT_T[0])
#     noised = (1.0 - s) * PIN["lat"] + s * PIN["noise"]       # flow-matching forward
#     latents[2:3, :, 1:] = noised[:, :, 1:].to(latents.dtype)  # frame 0 = fused cond
#     PIN["pinned"] += 1


# def _patched_fn(*a, **kw):
#     _intercept(kw.get("latents", a[0] if a else None), kw.get("timestep"))
#     return _orig_fn(*a, **kw)


# def _patched_fwd(*a, **kw):
#     t = kw.get("timestep", a[1] if len(a) >= 2 else None)
#     _intercept(kw.get("latents", a[0] if a else None), t)
#     return _orig_fwd(*a, **kw)


# wv.model_fn_wan_video = _patched_fn
# for _at in ("model_fn", "model_fn_wan_video"):
#     if hasattr(pipe, _at):
#         setattr(pipe, _at, _patched_fn)
# pipe.dit.forward = _patched_fwd


# def _layer_pre_hook(module, a):
#     if CFG.get("routing") == "pure_k":
#         module.swp = PURE_K_W
#         module.k_scale = K_SCALE_T
#         module.v_scale = float(CFG["v_scale"])
#     else:
#         b = timestep_to_bin(CURRENT_T[0])
#         module.swp = LAYER_W[module.name][b]
#         module.k_scale = LAYER_K[module.name][b]
#         module.v_scale = 1.0
#     module.swapping_enabled = True


# for m in swap_modules:
#     m.register_forward_pre_hook(_layer_pre_hook)


# # ---------------------------------------------------------------------------
# # Weight construction
# # ---------------------------------------------------------------------------
# def build_pure_k(f_tok, k_scale):
#     """swp = [ref, mid, obj]. Frame 0 stays anchored to mid (the fused
#     conditioning frame); every other frame routes K entirely from obj."""
#     w = torch.zeros(3, f_tok)
#     w[2, :] = 1.0
#     w[:, 0] = torch.tensor([0.0, 1.0, 0.0])
#     return (w.to("cuda", torch.bfloat16),
#             torch.tensor(k_scale, device="cuda", dtype=torch.bfloat16))


# def interp_frames(w, f_new):
#     if w.shape[1] == f_new:
#         return w
#     body = F.interpolate(w[:, 1:].unsqueeze(0), size=f_new - 1, mode="linear",
#                          align_corners=True).squeeze(0)
#     body = body / body.sum(0, keepdim=True).clamp(min=1e-6)
#     return torch.cat([w[:, :1], body], dim=1)


# def install_learned_weights(cfg, f_tok_infer):
#     boosts, gammas, kcaps = cfg["ref_boost"], cfg["sharpen_gamma"], cfg["k_cap"]
#     layer_override = cfg.get("layer_k_override", {})
#     for m in swap_modules:
#         block_idx = int(m.name.split(".")[1])
#         logits = ckpt["swp_logits"][m.name]
#         klog = ckpt["k_logits"][m.name]
#         ws, ks = [], []
#         for b in range(N_BINS):
#             w = torch.softmax(logits[b].float(), dim=0)
#             if boosts[b] != 1.0:
#                 w[0] = w[0] * boosts[b]
#                 w = w / w.sum(0, keepdim=True).clamp(min=1e-6)
#             if gammas[b] != 1.0:
#                 w = w ** gammas[b]
#                 w = w / w.sum(0, keepdim=True).clamp(min=1e-6)
#             if cfg["frame_profile"] != "learned" and w.shape[1] > 1:
#                 body = w[:, 1:]
#                 agg = body.max(dim=1).values if cfg["frame_profile"] == "flat_max" else body.mean(dim=1)
#                 agg = agg / agg.sum().clamp(min=1e-6)
#                 w[:, 1:] = agg.unsqueeze(1).expand_as(body)
#             n_anchor = max(0, min(cfg["anchor_frames"], w.shape[1]))
#             if n_anchor > 0:
#                 w[:, :n_anchor] = torch.tensor([[0.0], [1.0], [0.0]]).expand(3, n_anchor)
#             ws.append(interp_frames(w, f_tok_infer).to("cuda", torch.bfloat16))
#             cap = kcaps[b]
#             if block_idx in layer_override:
#                 cap = min(cap, layer_override[block_idx][b])
#             ks.append(min(torch.sigmoid(klog[b]).item(), cap))
#         LAYER_W[m.name] = ws
#         LAYER_K[m.name] = ks


# def nth_frame(folder, idx):
#     fs = sorted(f for f in os.listdir(folder) if f.lower().endswith((".png", ".jpg", ".jpeg")))
#     assert fs, f"no images in {folder}"
#     return os.path.join(folder, fs[min(idx, len(fs) - 1)])


# # ---------------------------------------------------------------------------
# # Main loop
# # ---------------------------------------------------------------------------
# os.makedirs(args.output_dir, exist_ok=True)
# print(f"\n{len(DATA_POINTS)} data point(s)\n")

# for i, dp in enumerate(DATA_POINTS):
#     cfg = DEFAULTS.copy()
#     cfg.update(dp)
#     if args.routing:
#         cfg["routing"] = args.routing
#     if args.k_scale is not None:
#         cfg["k_scale"] = args.k_scale
#     if args.steps is not None:
#         cfg["num_inference_steps"] = args.steps
#     if args.no_pin:
#         cfg["pin_obj_orbit"] = False
#     if args.no_neutralize:
#         cfg["neutralize_mid"] = False
#     CFG.clear(); CFG.update(cfg)

#     item = cfg["item"]
#     item_dir = os.path.join(args.data_dir, item)
#     ref_dir, obj_dir = os.path.join(item_dir, "ref"), os.path.join(item_dir, "obj")
#     ref_path = cfg.get("reference_image_path") or nth_frame(ref_dir, cfg["ref_frame_idx"])
#     obj_path = cfg.get("object_image_path") or nth_frame(obj_dir, cfg["obj_frame_idx"])

#     tag = f"{cfg['routing']}-k{cfg['k_scale']}" if cfg["routing"] == "pure_k" else "learned"
#     tag += "_pin" if cfg["pin_obj_orbit"] else "_nopin"
#     tag += "" if cfg["neutralize_mid"] else "_raw"
#     dir_name = f"{item}_{tag}"
#     out_dir = os.path.join(args.output_dir, dir_name)
#     pred_dir = os.path.join(out_dir, "pred")
#     last_frame = os.path.join(pred_dir, f"{cfg['num_frames'] - 2:03d}.png")

#     if os.path.exists(last_frame) and not args.overwrite:
#         print(f"[{i+1}/{len(DATA_POINTS)}] skip (exists): {dir_name}")
#         continue
#     os.makedirs(pred_dir, exist_ok=True)

#     torch.manual_seed(cfg["seed"]); np.random.seed(cfg["seed"])
#     torch.cuda.manual_seed(cfg["seed"]); random.seed(cfg["seed"])

#     size = (cfg["width"], cfg["height"])
#     ref_img = load_rgb(ref_path, size)
#     obj_img = load_rgb(obj_path, size)
#     mid_cond = neutralize_mid_condition(obj_img, ref_img, cfg["neutralize_strength"]) \
#         if cfg["neutralize_mid"] else obj_img
#     mid_cond.save(os.path.join(out_dir, "mid_condition_used.png"))

#     # --- obj-orbit pinning ------------------------------------------------
#     obj_orbit = load_orbit(obj_dir, size, cfg["num_frames"])
#     if cfg["pin_obj_orbit"]:
#         with torch.no_grad():
#             z = pipe.vae.encode(pipe.preprocess_video(obj_orbit), device=pipe.device)
#         PIN["lat"] = z.to(pipe.torch_dtype)
#         torch.manual_seed(cfg["seed"])
#         PIN["noise"] = torch.randn_like(PIN["lat"])
#     else:
#         PIN["lat"] = PIN["noise"] = None

#     # --- weights -----------------------------------------------------------
#     f_lat = (cfg["num_frames"] - 1) // 4 + 1
#     f_tok = f_lat // PATCH_T
#     if cfg["routing"] == "pure_k":
#         PURE_K_W, K_SCALE_T = build_pure_k(f_tok, cfg["k_scale"])
#     else:
#         install_learned_weights(cfg, f_tok)

#     print(f"[{i+1}/{len(DATA_POINTS)}] {dir_name}\n"
#           f"    routing={cfg['routing']} k_scale={cfg['k_scale']} v_scale={cfg['v_scale']} "
#           f"pin_obj_orbit={cfg['pin_obj_orbit']} neutralize={cfg['neutralize_mid']}")

#     fired0, pinned0 = PIN["fired"], PIN["pinned"]
#     videos = pipe(
#         prompts=PROMPTS,
#         negative_prompt=NEGATIVE,
#         input_images=[ref_img, mid_cond, obj_img],
#         height=cfg["height"],
#         width=cfg["width"],
#         num_frames=cfg["num_frames"],
#         num_inference_steps=cfg["num_inference_steps"],
#         seed=cfg["seed"],
#         swap_range=(0.0, 1.0),
#     )

#     assert PIN["fired"] > fired0, (
#         "bin tracker never fired -- CURRENT_T frozen, per-bin weights meaningless. "
#         "Inspect how the pipeline reaches the DiT.")
#     if cfg["pin_obj_orbit"]:
#         assert PIN["pinned"] > pinned0, "obj-orbit pinning never applied"
#     print(f"    dit calls={PIN['fired']-fired0}  pins applied={PIN['pinned']-pinned0}")

#     mid = videos[1]
#     for j, frame in enumerate(mid[1:]):
#         frame.save(os.path.join(pred_dir, f"{j:03d}.png"))
#     save_video(mid, os.path.join(out_dir, "vid_mid.mp4"), fps=15, quality=5)
#     if args.save_all_streams:
#         save_video(videos[0], os.path.join(out_dir, "vid_ref.mp4"), fps=15, quality=5)
#         save_video(videos[2], os.path.join(out_dir, "vid_obj.mp4"), fps=15, quality=5)

#     metrics = transfer_metrics(mid, ref_img, obj_img, obj_orbit)
#     with open(os.path.join(out_dir, "metrics.json"), "w") as f:
#         json.dump({"config": {k: v for k, v in cfg.items()},
#                    "ckpt": args.ckpt, "ref_path": ref_path, "obj_path": obj_path,
#                    "dit_calls": PIN["fired"] - fired0,
#                    "pins_applied": PIN["pinned"] - pinned0,
#                    "metrics": metrics}, f, indent=2)

#     print(f"    -> silhouette_iou={metrics.get('silhouette_iou')} "
#           f"(frame1={metrics.get('silhouette_iou_first_frame')})  "
#           f"dist_to_ref={metrics['dist_to_ref']} texture_ratio={metrics['texture_ratio']}")
#     print(f"    -> obj_aspect={metrics['obj_aspect_ratio']} "
#           f"drift={metrics['aspect_drift_across_orbit']:+.3f}"
#           + ("   !!! SHAPE WARNING" if metrics["shape_warning"] else ""))
#     if metrics["high_aspect_risk"]:
#         print("    -> NOTE: obj aspect > 2.0 is the documented failure regime "
#               "(compact blob rendered instead of an elongated object)")

#     del videos, mid
#     torch.cuda.empty_cache(); gc.collect()

# print("\nDone. Reference numbers (held-out, pure_k k=0.7):")
# print("  metal  silhouette_iou 0.980  gt_rmse_fg 0.244")
# print("  rocks  silhouette_iou 0.975  gt_rmse_fg 0.200")
# print("  cobble silhouette_iou 0.454  (aspect 2.384 -- known limitation)")


"""
run_material_transfer.py — Wan2.2-TI2V-5B object-material transfer.

VALIDATED CONFIGURATION (this is now the default)
-------------------------------------------------
Determined empirically on a 3-item held-out set. The winning setup uses NONE of
the trained swap parameters:

  1. PINNED OBJ ORBIT. The obj stream is pinned to the real SEVA orbit latents,
     noised to each step's sigma, instead of being left to hallucinate an orbit
     from a single frame. The orbit was always on disk; the old code took
     nth_frame(obj, 0) and discarded the other 20 frames. That was the single
     largest defect in the pipeline.

  2. PURE-K ROUTING. swp = [0, 1, 0] at the anchored frame 0, [0, 0, 1] (all
     obj) elsewhere -- K carries GEOMETRY from the object. k_scale = 0.7.

  3. NATIVE V + NEUTRALIZED CONDITIONING. v_scale = 0.0 leaves V native; the
     material's COLOUR arrives via neutralize_mid_condition, which restatisticizes
     the conditioning image to the reference's per-channel mean/std. Colour was
     never coming from the learned V mix -- the learned mix was interfering with
     it (gt_color_l2 0.245 -> 0.047 on metal once removed).

  4. MID MOTION SCAFFOLD (rotation fix). The mid stream is pinned, during the
     HIGH-NOISE phase only, to the neutralized obj orbit (the same orbit run
     through neutralize_mid_condition frame-by-frame, so it already carries the
     reference's colour statistics, not the object's original material). A video's
     motion layout is decided in the first few high-sigma steps -- but at those
     sigmas the pinned obj stream is ~pure noise, so obj-K carries no orbit
     information exactly when motion gets locked in; the TI2V image prior wins
     and the output holds the conditioning frame (perfect material, zero
     rotation). The scaffold injects the rotation directly into those
     layout-forming steps, then releases at mid_release_sigma so the last part
     of denoising refines material unconstrained (pure-K + native V +
     neutralized conditioning finish exactly as before, on a rotating layout).
     mid_release_sigma is the rotation-vs-texture dial: too high (0.85+) and
     rotation can still slip; too low (0.3) and the output over-adheres to the
     recoloured orbit. Sweep 0.5 / 0.6 / 0.7.

MEASURED (held-out, vs ground truth, foreground-masked)
                        learned (v4)      pure-K k=0.7
  metal   gt_rmse_fg        0.581            0.244
          silhouette_iou    0.433            0.980
          gt_color_l2       0.245            0.049
  rocks   gt_rmse_fg        0.193            0.200
          silhouette_iou    0.975            0.975
  cobble  gt_rmse_fg        0.451            0.463
          silhouette_iou    0.494            0.454   (see KNOWN LIMITATION)

k_scale has a broad plateau on metal from 0.7 to 1.0 (iou 0.980/0.980/0.973)
and a cliff below (0.686 at k=0.5). 0.7 is preferred over 0.9 because
cobblestones stays stable there (aspect_drift -0.027 vs -1.499 at k=0.9).

KNOWN LIMITATION
Objects with a high silhouette aspect ratio fail. Confirmed points: aspect 1.0
works, 1.553 works, 2.384 fails. The failure is NOT k_scale-related -- fg_frac
sits at ~0.10 against a true 0.164 across every k, and the per-frame IoU curve
opens at 0.82 on the FIRST generated frame (metal opens at 0.99). The model
renders a compact blob rather than a tall thin object from frame 1 onward. This
is a representational limit, not attention routing or temporal drift. NOTE: a
compact blob is rotation-invariant, so on high-aspect items "not rotating" and
this limitation are easy to conflate -- validate the motion scaffold on an
aspect ~1 item first.

  python run_material_transfer.py --ckpt <swap_v4_step_4000.pt>
  python run_material_transfer.py --ckpt <...> --routing learned      # old behaviour
  python run_material_transfer.py --ckpt <...> --no_pin               # A/B the orbit pin
  python run_material_transfer.py --ckpt <...> --no_mid_scaffold      # A/B the motion scaffold
  python run_material_transfer.py --ckpt <...> --mid_release_sigma 0.5
  python run_material_transfer.py --ckpt <...> --k_scale 0.9
"""

import argparse
import gc
import json
import os
import random

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from diffsynth.pipelines.wan_video import ModelConfig, WanVideoPipeline
from diffsynth.utils.data import save_video
import diffsynth.pipelines.wan_video as wv

os.environ.setdefault("MODELSCOPE_CACHE", "/data/modelscope")
os.environ.setdefault("DIFFSYNTH_MODEL_BASE_PATH", "/data/modelscope")

DATA_DIR = "/home/keshav/FROMAT/mvpbr-main/outputs/seva"

DEFAULTS = {
    # --- routing (validated config) ---------------------------------------
    "routing": "pure_k",        # pure_k | learned
    "k_scale": 0.7,             # plateau 0.7-1.0; cliff below 0.7
    "v_scale": 0.0,             # 0.0 = native V (verified: texture_ratio 0.99,
                                #  so attention is NOT collapsing to residual)
    "pin_obj_orbit": True,      # feed the real SEVA orbit to the obj stream

    # --- motion scaffold (rotation fix) ------------------------------------
    "pin_mid_scaffold": True,   # pin MID to the neutralized obj orbit at high noise
    "mid_release_sigma": 0.6,   # release below this sigma; rotation-vs-texture dial

    # --- conditioning ------------------------------------------------------
    "neutralize_mid": True,     # this is where COLOUR comes from -- do not disable
    "neutralize_strength": 1.0,

    # --- legacy knobs: only used when routing == "learned" -----------------
    # Retained for A/B only. These were tuned against transfer_ratio, a proxy
    # that disagrees with ground truth; ref_boost=6.0 pushed output AWAY from
    # the reference (dist_to_ref 0.294 -> 0.674 on metal).
    "ref_boost": [6.0, 3.0, 1.0, 1.0, 1.0],
    "sharpen_gamma": [3.0, 2.0, 1.0, 1.0, 1.0],
    "k_cap": [0.15, 0.25, 0.30, 0.40, 0.40],
    "frame_profile": "flat_max",
    "anchor_frames": 1,
    "layer_k_override": {
        0: [0.10, 0.10, 0.10, 0.05, 0.05],
        1: [0.10, 0.10, 0.10, 0.05, 0.05],
        2: [0.15, 0.15, 0.15, 0.10, 0.10],
        3: [0.15, 0.15, 0.15, 0.10, 0.10],
    },

    # --- generation --------------------------------------------------------
    # 21 = orbit length on disk. Padding to 25 repeats the last frame, which
    # appends a STATIC tail that reinforces "don't move" -- keep 21 unless the
    # orbit itself is longer.
    "num_frames": 21,
    "num_inference_steps": 20,
    "height": 480,
    "width": 480,
    "seed": 25,
    "obj_frame_idx": 0,
    "ref_frame_idx": 0,
}

DATA_POINTS = [
    # {"item": "acg_fabric_009_09649321adfe4a0586777e914262b8a2_elev10_input_rot14_kiara_1_dawn_4k_orbit"},
    # {"item": "acg_plastic_009_61ddb9ea73dd4b6e80f4dba689cb3ce9_elev10_input_rot14_kiara_1_dawn_4k_orbit"},
    {"item": "test"},
    # {"item": "<some_item>", "k_scale": 0.9},
    # {"item": "<some_item>", "routing": "learned"},     # A/B one pair
    # {"item": "<some_item>", "mid_release_sigma": 0.5}, # per-item scaffold tuning
]

# ---------------------------------------------------------------------------
parser = argparse.ArgumentParser()
parser.add_argument("--ckpt", required=True)
parser.add_argument("--output_dir", default="outputs/material_transfer")
parser.add_argument("--data_dir", default=DATA_DIR)
parser.add_argument("--routing", default=None, choices=["pure_k", "learned"])
parser.add_argument("--k_scale", type=float, default=None)
parser.add_argument("--no_pin", action="store_true", help="do NOT pin the obj orbit (A/B)")
parser.add_argument("--no_mid_scaffold", action="store_true",
                    help="do NOT pin the mid motion scaffold (A/B the rotation fix)")
parser.add_argument("--mid_release_sigma", type=float, default=None,
                    help="sigma below which the mid scaffold releases (default 0.6)")
parser.add_argument("--no_neutralize", action="store_true")
parser.add_argument("--overwrite", action="store_true")
parser.add_argument("--save_all_streams", action="store_true")
parser.add_argument("--steps", type=int, default=None)
args = parser.parse_args()

assert args.ckpt.endswith(".pt"), (
    f"expected a .pt checkpoint, got {args.ckpt} -- the .json sidecar is a summary, "
    f"not loadable weights")

NEGATIVE = ("blur, low quality, static, deformed, ugly, flat, bad lighting, text, watermark, "
            "bad proportions, unnatural movement, jittery camera")
PROMPTS = [
    "A full 360 degree orbital camera rotating to the right around a sphere made of a material. "
    "Photorealistic, 3D rendering, cinematic studio lighting.",
    "A full 360 degree orbital camera rotating to the right around an object. "
    "Photorealistic, 3D rendering, high glossy reflection, cinematic studio lighting.",
    "A full 360 degree orbital camera rotating to the right around an object. "
    "Photorealistic, 3D rendering, cinematic studio lighting.",
]


# ---------------------------------------------------------------------------
# Image helpers
# ---------------------------------------------------------------------------
def load_rgb(path, size):
    img = Image.open(path).convert("RGBA")
    bg = Image.new("RGBA", img.size, (255, 255, 255, 255))
    return Image.alpha_composite(bg, img).convert("RGB").resize(size, Image.BICUBIC)


def _fg_mask(arr):
    return arr.mean(2) < 0.9


def load_orbit(folder, size, num_frames):
    """Full orbit, padded to num_frames by repeating the last frame."""
    fs = sorted(f for f in os.listdir(folder)
                if f.lower().endswith((".png", ".jpg", ".jpeg")))[:21]
    assert fs, f"no images in {folder}"
    frames = [load_rgb(os.path.join(folder, f), size) for f in fs]
    while len(frames) < num_frames:
        frames.append(frames[-1])
    return frames


def neutralize_mid_condition(obj_img, ref_img, strength=1.0):
    """Rebuild the object image from its luminance only, restatisticized to the
    reference's per-channel mean/std. THIS IS THE COLOUR PATH -- with v_scale=0
    the learned V mix contributes nothing, and colour reaches the output via
    this conditioning image. Geometry/shading preserved (shading corr 0.99)."""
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


def transfer_metrics(frames, ref_img, obj_img, obj_orbit=None):
    """READ transfer_ratio AND silhouette/aspect TOGETHER. transfer_ratio alone
    is a proxy that assumes the answer has the reference SPHERE's mean colour;
    it disagrees with ground truth and should not be optimised against."""
    def stats(arr):
        m = _fg_mask(arr)
        if m.sum() < 100:
            return None, None, None
        g = arr.mean(2)
        gy, gx = np.gradient(g)
        ys, xs = np.where(m)
        h, w = max(ys.max() - ys.min(), 1), max(xs.max() - xs.min(), 1)
        return arr[m].mean(0), float(np.sqrt(gx ** 2 + gy ** 2)[m].mean() * 100), h / w

    fr = np.stack([np.asarray(f).astype(np.float32) / 255.0 for f in frames[1:]])
    cols, texs, aspects = [], [], []
    for a in fr:
        c, t, asp = stats(a)
        if c is not None:
            cols.append(c); texs.append(t); aspects.append(asp)
    out_rgb = np.mean(cols, 0)
    ref_rgb, ref_tex, ref_aspect = stats(np.asarray(ref_img).astype(np.float32) / 255.0)
    obj_rgb, _, obj_aspect = stats(np.asarray(obj_img).astype(np.float32) / 255.0)
    d_ref = float(np.linalg.norm(out_rgb - ref_rgb))
    d_obj = float(np.linalg.norm(out_rgb - obj_rgb))
    aspects = np.array(aspects)
    drift = float(aspects[-1] - aspects[0]) if len(aspects) > 1 else 0.0

    m = {
        "dist_to_ref": round(d_ref, 4),
        "dist_to_obj": round(d_obj, 4),
        "transfer_ratio": round(d_obj / (d_ref + d_obj + 1e-6), 4),
        "texture_ratio": round(float(np.mean(texs)) / (ref_tex + 1e-6), 4),
        "out_texture_energy": round(float(np.mean(texs)), 3),
        "ref_texture_energy": round(ref_tex, 3),
        "obj_aspect_ratio": round(float(obj_aspect), 3),
        "aspect_drift_across_orbit": round(drift, 3),
        "shape_warning": bool(abs(drift) > 0.3),
        "shape_test_valid": bool(abs(float(obj_aspect) - 1.0) > 0.25),
        # aspect > ~2.0 is the documented failure regime
        "high_aspect_risk": bool(float(obj_aspect) > 2.0),
    }
    if obj_orbit is not None:
        # silhouette IoU vs the object's own orbit: the direct shape number,
        # immune to the orbit-closure assumption in aspect_drift
        truth = np.stack([np.asarray(f).astype(np.float32) / 255.0 for f in obj_orbit[1:]])
        n = min(len(fr), len(truth))
        a, b = fr[:n].mean(-1) < 0.9, truth[:n].mean(-1) < 0.9
        ious = [(a[i] & b[i]).sum() / ((a[i] | b[i]).sum() + 1e-6) for i in range(n)]
        m["silhouette_iou"] = round(float(np.mean(ious)), 4)
        m["silhouette_iou_first_frame"] = round(float(ious[0]), 4)
        # motion check: per-frame IoU of the OUTPUT against ITS OWN first frame.
        # A static video scores ~1.0 everywhere; a real orbit dips in the middle
        # and recovers. self_iou_min < ~0.85 indicates actual rotation.
        self_ious = [(a[i] & a[0]).sum() / ((a[i] | a[0]).sum() + 1e-6) for i in range(n)]
        m["self_iou_min"] = round(float(np.min(self_ious)), 4)
        m["is_static_suspect"] = bool(float(np.min(self_ious)) > 0.92)
    return m


# ---------------------------------------------------------------------------
# Pipeline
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

ckpt = torch.load(args.ckpt, map_location="cpu", weights_only=False)
BIN_EDGES = list(ckpt["bin_edges"])
N_BINS = len(BIN_EDGES) + 1
PATCH_T = int(ckpt["patch_t"])
F_TOK_TRAIN = int(ckpt["f_tok"])
print(f"ckpt: {N_BINS} bins, edges={BIN_EDGES}, F_tok train={F_TOK_TRAIN}")


def timestep_to_bin(t):
    b = 0
    for e in BIN_EDGES:
        if t >= e:
            b += 1
    return b


swap_modules = []
for name, module in pipe.dit.named_modules():
    if name.endswith("self_attn.attn"):
        module.name = name
        module.v_scale = 1.0
        swap_modules.append(module)
assert len(swap_modules) == 30, f"expected 30 swap layers, got {len(swap_modules)}"

CURRENT_T = [1000.0]
LAYER_W = {}
LAYER_K = {}
CFG = {}          # active data point config, set per item

# ---------------------------------------------------------------------------
# Bin tracking + obj-orbit pinning + mid motion scaffold.
# A forward_pre_hook on pipe.dit is NOT sufficient -- if the pipeline reaches the
# DiT via model_fn_wan_video or dit.forward(), __call__ is bypassed and the hook
# silently never runs, freezing CURRENT_T at 1000.0 (top bin) for every step.
# Patch all three paths and count firings.
#
# WHY THE MID SCAFFOLD EXISTS: motion layout is decided in the first few
# high-sigma steps; at those sigmas the pinned obj stream is ~pure noise, so
# obj-K carries no orbit information exactly when motion is locked in -> the
# TI2V prior holds the conditioning frame (material perfect, rotation zero).
# Pinning MID to the NEUTRALIZED orbit during those steps injects the rotation
# where it counts, then releasing (< mid_release_sigma) lets pure-K + native V
# finish the material unconstrained.
# ---------------------------------------------------------------------------
PIN = {"lat": None, "noise": None, "mid_lat": None, "mid_noise": None,
       "fired": 0, "pinned": 0, "mid_pinned": 0}
_orig_fn = wv.model_fn_wan_video
_orig_fwd = pipe.dit.forward


def _sigma_for(t_val):
    ts = pipe.scheduler.timesteps.to("cpu")
    i = int(torch.argmin((ts - t_val).abs()).item())
    return float(pipe.scheduler.sigmas[i])


def _intercept(latents, t):
    if t is None:
        return
    CURRENT_T[0] = float(t.flatten()[0].item())
    PIN["fired"] += 1
    if latents is None or latents.shape[0] <= 2:
        return
    s = _sigma_for(CURRENT_T[0])
    # obj stream: always pinned to the real orbit (noised to sigma_t)
    if PIN["lat"] is not None:
        noised = (1.0 - s) * PIN["lat"] + s * PIN["noise"]       # flow-matching forward
        latents[2:3, :, 1:] = noised[:, :, 1:].to(latents.dtype)  # frame 0 = fused cond
        PIN["pinned"] += 1
    # mid stream: scaffolded to the NEUTRALIZED orbit at high noise only
    if PIN["mid_lat"] is not None and s >= float(CFG.get("mid_release_sigma", 0.6)):
        nm = (1.0 - s) * PIN["mid_lat"] + s * PIN["mid_noise"]
        latents[1:2, :, 1:] = nm[:, :, 1:].to(latents.dtype)      # frame 0 = fused cond
        PIN["mid_pinned"] += 1


def _patched_fn(*a, **kw):
    _intercept(kw.get("latents", a[0] if a else None), kw.get("timestep"))
    return _orig_fn(*a, **kw)


def _patched_fwd(*a, **kw):
    t = kw.get("timestep", a[1] if len(a) >= 2 else None)
    _intercept(kw.get("latents", a[0] if a else None), t)
    return _orig_fwd(*a, **kw)


wv.model_fn_wan_video = _patched_fn
for _at in ("model_fn", "model_fn_wan_video"):
    if hasattr(pipe, _at):
        setattr(pipe, _at, _patched_fn)
pipe.dit.forward = _patched_fwd


def _layer_pre_hook(module, a):
    if CFG.get("routing") == "pure_k":
        module.swp = PURE_K_W
        module.k_scale = K_SCALE_T
        module.v_scale = float(CFG["v_scale"])
    else:
        b = timestep_to_bin(CURRENT_T[0])
        module.swp = LAYER_W[module.name][b]
        module.k_scale = LAYER_K[module.name][b]
        module.v_scale = 1.0
    module.swapping_enabled = True


for m in swap_modules:
    m.register_forward_pre_hook(_layer_pre_hook)


# ---------------------------------------------------------------------------
# Weight construction
# ---------------------------------------------------------------------------
def build_pure_k(f_tok, k_scale):
    """swp = [ref, mid, obj]. Frame 0 stays anchored to mid (the fused
    conditioning frame); every other frame routes K entirely from obj."""
    w = torch.zeros(3, f_tok)
    w[2, :] = 1.0
    w[:, 0] = torch.tensor([0.0, 1.0, 0.0])
    return (w.to("cuda", torch.bfloat16),
            torch.tensor(k_scale, device="cuda", dtype=torch.bfloat16))


def interp_frames(w, f_new):
    if w.shape[1] == f_new:
        return w
    body = F.interpolate(w[:, 1:].unsqueeze(0), size=f_new - 1, mode="linear",
                         align_corners=True).squeeze(0)
    body = body / body.sum(0, keepdim=True).clamp(min=1e-6)
    return torch.cat([w[:, :1], body], dim=1)


def install_learned_weights(cfg, f_tok_infer):
    boosts, gammas, kcaps = cfg["ref_boost"], cfg["sharpen_gamma"], cfg["k_cap"]
    layer_override = cfg.get("layer_k_override", {})
    for m in swap_modules:
        block_idx = int(m.name.split(".")[1])
        logits = ckpt["swp_logits"][m.name]
        klog = ckpt["k_logits"][m.name]
        ws, ks = [], []
        for b in range(N_BINS):
            w = torch.softmax(logits[b].float(), dim=0)
            if boosts[b] != 1.0:
                w[0] = w[0] * boosts[b]
                w = w / w.sum(0, keepdim=True).clamp(min=1e-6)
            if gammas[b] != 1.0:
                w = w ** gammas[b]
                w = w / w.sum(0, keepdim=True).clamp(min=1e-6)
            if cfg["frame_profile"] != "learned" and w.shape[1] > 1:
                body = w[:, 1:]
                agg = body.max(dim=1).values if cfg["frame_profile"] == "flat_max" else body.mean(dim=1)
                agg = agg / agg.sum().clamp(min=1e-6)
                w[:, 1:] = agg.unsqueeze(1).expand_as(body)
            n_anchor = max(0, min(cfg["anchor_frames"], w.shape[1]))
            if n_anchor > 0:
                w[:, :n_anchor] = torch.tensor([[0.0], [1.0], [0.0]]).expand(3, n_anchor)
            ws.append(interp_frames(w, f_tok_infer).to("cuda", torch.bfloat16))
            cap = kcaps[b]
            if block_idx in layer_override:
                cap = min(cap, layer_override[block_idx][b])
            ks.append(min(torch.sigmoid(klog[b]).item(), cap))
        LAYER_W[m.name] = ws
        LAYER_K[m.name] = ks


def nth_frame(folder, idx):
    fs = sorted(f for f in os.listdir(folder) if f.lower().endswith((".png", ".jpg", ".jpeg")))
    assert fs, f"no images in {folder}"
    return os.path.join(folder, fs[min(idx, len(fs) - 1)])


# ---------------------------------------------------------------------------
# Main loop
# ---------------------------------------------------------------------------
os.makedirs(args.output_dir, exist_ok=True)
print(f"\n{len(DATA_POINTS)} data point(s)\n")

for i, dp in enumerate(DATA_POINTS):
    cfg = DEFAULTS.copy()
    cfg.update(dp)
    if args.routing:
        cfg["routing"] = args.routing
    if args.k_scale is not None:
        cfg["k_scale"] = args.k_scale
    if args.steps is not None:
        cfg["num_inference_steps"] = args.steps
    if args.no_pin:
        cfg["pin_obj_orbit"] = False
    if args.no_mid_scaffold:
        cfg["pin_mid_scaffold"] = False
    if args.mid_release_sigma is not None:
        cfg["mid_release_sigma"] = args.mid_release_sigma
    if args.no_neutralize:
        cfg["neutralize_mid"] = False
    CFG.clear(); CFG.update(cfg)

    item = cfg["item"]
    item_dir = os.path.join(args.data_dir, item)
    ref_dir, obj_dir = os.path.join(item_dir, "ref"), os.path.join(item_dir, "obj")
    ref_path = cfg.get("reference_image_path") or nth_frame(ref_dir, cfg["ref_frame_idx"])
    obj_path = cfg.get("object_image_path") or nth_frame(obj_dir, cfg["obj_frame_idx"])

    tag = f"{cfg['routing']}-k{cfg['k_scale']}" if cfg["routing"] == "pure_k" else "learned"
    tag += "_pin" if cfg["pin_obj_orbit"] else "_nopin"
    tag += f"_scaf{cfg['mid_release_sigma']}" if cfg["pin_mid_scaffold"] else "_noscaf"
    tag += "" if cfg["neutralize_mid"] else "_raw"
    dir_name = f"{item}_{tag}"
    out_dir = os.path.join(args.output_dir, dir_name)
    pred_dir = os.path.join(out_dir, "pred")
    last_frame = os.path.join(pred_dir, f"{cfg['num_frames'] - 2:03d}.png")

    if os.path.exists(last_frame) and not args.overwrite:
        print(f"[{i+1}/{len(DATA_POINTS)}] skip (exists): {dir_name}")
        continue
    os.makedirs(pred_dir, exist_ok=True)

    torch.manual_seed(cfg["seed"]); np.random.seed(cfg["seed"])
    torch.cuda.manual_seed(cfg["seed"]); random.seed(cfg["seed"])

    size = (cfg["width"], cfg["height"])
    ref_img = load_rgb(ref_path, size)
    obj_img = load_rgb(obj_path, size)
    mid_cond = neutralize_mid_condition(obj_img, ref_img, cfg["neutralize_strength"]) \
        if cfg["neutralize_mid"] else obj_img
    mid_cond.save(os.path.join(out_dir, "mid_condition_used.png"))

    # --- obj-orbit pinning ------------------------------------------------
    obj_orbit = load_orbit(obj_dir, size, cfg["num_frames"])
    if cfg["pin_obj_orbit"]:
        with torch.no_grad():
            z = pipe.vae.encode(pipe.preprocess_video(obj_orbit), device=pipe.device)
        PIN["lat"] = z.to(pipe.torch_dtype)
        torch.manual_seed(cfg["seed"])
        PIN["noise"] = torch.randn_like(PIN["lat"])
    else:
        PIN["lat"] = PIN["noise"] = None

    # --- mid motion scaffold (rotation fix) --------------------------------
    # Neutralize the WHOLE orbit so the scaffold carries the reference's colour
    # statistics + the orbit's rotation, never the object's original material.
    if cfg["pin_mid_scaffold"]:
        neut_orbit = [neutralize_mid_condition(f, ref_img, cfg["neutralize_strength"])
                      for f in obj_orbit]
        with torch.no_grad():
            zm = pipe.vae.encode(pipe.preprocess_video(neut_orbit), device=pipe.device)
        PIN["mid_lat"] = zm.to(pipe.torch_dtype)
        torch.manual_seed(cfg["seed"] + 1)
        PIN["mid_noise"] = torch.randn_like(PIN["mid_lat"])
    else:
        PIN["mid_lat"] = PIN["mid_noise"] = None

    # --- weights -----------------------------------------------------------
    f_lat = (cfg["num_frames"] - 1) // 4 + 1
    f_tok = f_lat // PATCH_T
    if cfg["routing"] == "pure_k":
        PURE_K_W, K_SCALE_T = build_pure_k(f_tok, cfg["k_scale"])
    else:
        install_learned_weights(cfg, f_tok)

    print(f"[{i+1}/{len(DATA_POINTS)}] {dir_name}\n"
          f"    routing={cfg['routing']} k_scale={cfg['k_scale']} v_scale={cfg['v_scale']} "
          f"pin_obj_orbit={cfg['pin_obj_orbit']} mid_scaffold={cfg['pin_mid_scaffold']}"
          f"(release@{cfg['mid_release_sigma']}) neutralize={cfg['neutralize_mid']}")

    fired0, pinned0, mid0 = PIN["fired"], PIN["pinned"], PIN["mid_pinned"]
    videos = pipe(
        prompts=PROMPTS,
        negative_prompt=NEGATIVE,
        input_images=[ref_img, mid_cond, obj_img],
        height=cfg["height"],
        width=cfg["width"],
        num_frames=cfg["num_frames"],
        num_inference_steps=cfg["num_inference_steps"],
        seed=cfg["seed"],
        swap_range=(0.0, 1.0),
    )

    assert PIN["fired"] > fired0, (
        "bin tracker never fired -- CURRENT_T frozen, per-bin weights meaningless. "
        "Inspect how the pipeline reaches the DiT.")
    if cfg["pin_obj_orbit"]:
        assert PIN["pinned"] > pinned0, "obj-orbit pinning never applied"
    if cfg["pin_mid_scaffold"]:
        assert PIN["mid_pinned"] > mid0, (
            "mid scaffold never applied -- either mid_release_sigma is above the whole "
            "sigma schedule (check scheduler.sigmas) or the latents batch was <3 streams")
    print(f"    dit calls={PIN['fired']-fired0}  obj pins={PIN['pinned']-pinned0}  "
          f"mid pins={PIN['mid_pinned']-mid0}")

    mid = videos[1]
    for j, frame in enumerate(mid[1:]):
        frame.save(os.path.join(pred_dir, f"{j:03d}.png"))
    save_video(mid, os.path.join(out_dir, "vid_mid.mp4"), fps=15, quality=5)
    if args.save_all_streams:
        save_video(videos[0], os.path.join(out_dir, "vid_ref.mp4"), fps=15, quality=5)
        save_video(videos[2], os.path.join(out_dir, "vid_obj.mp4"), fps=15, quality=5)

    metrics = transfer_metrics(mid, ref_img, obj_img, obj_orbit)
    with open(os.path.join(out_dir, "metrics.json"), "w") as f:
        json.dump({"config": {k: v for k, v in cfg.items()},
                   "ckpt": args.ckpt, "ref_path": ref_path, "obj_path": obj_path,
                   "dit_calls": PIN["fired"] - fired0,
                   "obj_pins_applied": PIN["pinned"] - pinned0,
                   "mid_pins_applied": PIN["mid_pinned"] - mid0,
                   "metrics": metrics}, f, indent=2)

    print(f"    -> silhouette_iou={metrics.get('silhouette_iou')} "
          f"(frame1={metrics.get('silhouette_iou_first_frame')})  "
          f"dist_to_ref={metrics['dist_to_ref']} texture_ratio={metrics['texture_ratio']}")
    print(f"    -> self_iou_min={metrics.get('self_iou_min')} "
          + ("!!! STATIC SUSPECT (no rotation detected)" if metrics.get("is_static_suspect") else "(rotation present)"))
    print(f"    -> obj_aspect={metrics['obj_aspect_ratio']} "
          f"drift={metrics['aspect_drift_across_orbit']:+.3f}"
          + ("   !!! SHAPE WARNING" if metrics["shape_warning"] else ""))
    if metrics["high_aspect_risk"]:
        print("    -> NOTE: obj aspect > 2.0 is the documented failure regime "
              "(compact blob rendered instead of an elongated object; a blob is also "
              "rotation-invariant, so validate the scaffold on an aspect ~1 item)")

    del videos, mid
    torch.cuda.empty_cache(); gc.collect()

print("\nDone. Reference numbers (held-out, pure_k k=0.7, pre-scaffold):")
print("  metal  silhouette_iou 0.980  gt_rmse_fg 0.244")
print("  rocks  silhouette_iou 0.975  gt_rmse_fg 0.200")
print("  cobble silhouette_iou 0.454  (aspect 2.384 -- known limitation)")


# """
# run_material_transfer.py — Wan2.2-TI2V-5B object-material transfer.

# VALIDATED CONFIGURATION (this is now the default)
# -------------------------------------------------
# Determined empirically on a 3-item held-out set. The winning setup uses NONE of
# the trained swap parameters:

#   1. PINNED OBJ ORBIT. The obj stream is pinned to the real SEVA orbit latents,
#      noised to each step's sigma, instead of being left to hallucinate an orbit
#      from a single frame. The orbit was always on disk; the old code took
#      nth_frame(obj, 0) and discarded the other 20 frames. That was the single
#      largest defect in the pipeline.

#   2. PURE-K ROUTING. swp = [0, 1, 0] at the anchored frame 0, [0, 0, 1] (all
#      obj) elsewhere -- K carries GEOMETRY from the object. k_scale = 0.7.

#   3. NATIVE V + TEXTURED CONDITIONING. v_scale = 0.0 leaves V native; the
#      material arrives via the CONDITIONING IMAGE. Colour was never coming from
#      the learned V mix -- the learned mix was interfering with it (gt_color_l2
#      0.245 -> 0.047 on metal once removed).

#   4. MID MOTION SCAFFOLD (rotation fix). The mid stream is pinned, during the
#      HIGH-NOISE phase only, to the textured obj orbit. Motion layout is decided
#      in the first few high-sigma steps; at those sigmas the pinned obj stream is
#      ~pure noise, so obj-K carries no orbit information exactly when motion gets
#      locked in -- the TI2V prior holds the conditioning frame (material perfect,
#      rotation zero). The scaffold injects the rotation into those layout-forming
#      steps, then releases at mid_release_sigma so the last part of denoising
#      refines material unconstrained. mid_release_sigma is the rotation-vs-
#      texture dial: too high (0.85+) and rotation can slip; too low (0.3) and the
#      output over-adheres to the scaffold. Sweep 0.5 / 0.6 / 0.7.

#   5. TEXTURE INJECTION (texture fix). Plain neutralization transfers only
#      per-channel mean/std -- a RECOLOR with zero spatial pattern, which is why
#      outputs matched the reference's colour but carried none of its texture:
#      texture was never present in any input. texture_transfer_condition fixes
#      this at the source: it keeps the object's low-pass luminance (3D shading),
#      tiles the reference's HIGH-PASS luminance detail (the actual brick/stone
#      pattern) over the object's foreground, and colourises by full per-channel
#      HISTOGRAM MATCHING to the reference (a strict upgrade of mean/std). The
#      same function builds the scaffold orbit, so both the conditioning image and
#      the layout-forming steps carry real texture. hf_gain (0.5-1.2) controls how
#      strongly the pattern is imposed. The tiled patch is screen-space, so it
#      won't wrap the geometry perfectly -- the model's refinement handles that.
#      Sanity check: mid_condition_used.png must VISIBLY show the texture; if it
#      is not there, the model cannot invent it.
#      Additionally the mid prompt names the material (parsed from the item folder
#      name) -- TI2V responds strongly to an explicit "made of <material>".

# MEASURED (held-out, vs ground truth, foreground-masked)
#                         learned (v4)      pure-K k=0.7
#   metal   gt_rmse_fg        0.581            0.244
#           silhouette_iou    0.433            0.980
#           gt_color_l2       0.245            0.049
#   rocks   gt_rmse_fg        0.193            0.200
#           silhouette_iou    0.975            0.975
#   cobble  gt_rmse_fg        0.451            0.463
#           silhouette_iou    0.494            0.454   (see KNOWN LIMITATION)

# k_scale has a broad plateau on metal from 0.7 to 1.0 (iou 0.980/0.980/0.973)
# and a cliff below (0.686 at k=0.5). 0.7 is preferred over 0.9 because
# cobblestones stays stable there (aspect_drift -0.027 vs -1.499 at k=0.9).

# KNOWN LIMITATION
# Objects with a high silhouette aspect ratio fail. Confirmed points: aspect 1.0
# works, 1.553 works, 2.384 fails. The failure is NOT k_scale-related -- fg_frac
# sits at ~0.10 against a true 0.164 across every k, and the per-frame IoU curve
# opens at 0.82 on the FIRST generated frame (metal opens at 0.99). The model
# renders a compact blob rather than a tall thin object from frame 1 onward. This
# is a representational limit, not attention routing or temporal drift. NOTE: a
# compact blob is rotation-invariant, so on high-aspect items "not rotating" and
# this limitation are easy to conflate -- validate motion/texture changes on an
# aspect ~1 item first.

#   python run_material_transfer.py --ckpt <swap_v4_step_4000.pt>
#   python run_material_transfer.py --ckpt <...> --routing learned      # old behaviour
#   python run_material_transfer.py --ckpt <...> --no_pin               # A/B the orbit pin
#   python run_material_transfer.py --ckpt <...> --no_mid_scaffold      # A/B the rotation fix
#   python run_material_transfer.py --ckpt <...> --no_texture           # A/B the texture fix
#   python run_material_transfer.py --ckpt <...> --hf_gain 1.0
#   python run_material_transfer.py --ckpt <...> --mid_release_sigma 0.5
#   python run_material_transfer.py --ckpt <...> --k_scale 0.9
# """

# import argparse
# import gc
# import json
# import os
# import random

# import cv2
# import numpy as np
# import torch
# import torch.nn.functional as F
# from PIL import Image

# from diffsynth.pipelines.wan_video import ModelConfig, WanVideoPipeline
# from diffsynth.utils.data import save_video
# import diffsynth.pipelines.wan_video as wv

# os.environ.setdefault("MODELSCOPE_CACHE", "/data/modelscope")
# os.environ.setdefault("DIFFSYNTH_MODEL_BASE_PATH", "/data/modelscope")

# DATA_DIR = "/home/keshav/FROMAT/mvpbr-main/outputs/seva"

# DEFAULTS = {
#     # --- routing (validated config) ---------------------------------------
#     "routing": "pure_k",        # pure_k | learned
#     "k_scale": 0.7,             # plateau 0.7-1.0; cliff below 0.7
#     "v_scale": 0.0,             # 0.0 = native V (verified: texture_ratio 0.99,
#                                 #  so attention is NOT collapsing to residual)
#     "pin_obj_orbit": True,      # feed the real SEVA orbit to the obj stream

#     # --- motion scaffold (rotation fix) ------------------------------------
#     "pin_mid_scaffold": True,   # pin MID to the textured obj orbit at high noise
#     "mid_release_sigma": 0.6,   # release below this sigma; rotation-vs-texture dial

#     # --- conditioning (texture fix) ----------------------------------------
#     "texture_condition": True,  # inject the reference's high-frequency pattern
#     "hf_gain": 0.8,             # texture imposition strength (sweep 0.5-1.2)
#     "shade_sigma": 9.0,         # low-pass sigma preserving object 3D shading
#     "tex_sigma": 3.0,           # high-pass sigma extracting reference detail
#     "neutralize_mid": True,     # fallback recolor path when texture_condition=False
#     "neutralize_strength": 1.0,
#     "material_prompt": True,    # name the material (from the item folder) in the prompt

#     # --- legacy knobs: only used when routing == "learned" -----------------
#     # Retained for A/B only. These were tuned against transfer_ratio, a proxy
#     # that disagrees with ground truth; ref_boost=6.0 pushed output AWAY from
#     # the reference (dist_to_ref 0.294 -> 0.674 on metal).
#     "ref_boost": [6.0, 3.0, 1.0, 1.0, 1.0],
#     "sharpen_gamma": [3.0, 2.0, 1.0, 1.0, 1.0],
#     "k_cap": [0.15, 0.25, 0.30, 0.40, 0.40],
#     "frame_profile": "flat_max",
#     "anchor_frames": 1,
#     "layer_k_override": {
#         0: [0.10, 0.10, 0.10, 0.05, 0.05],
#         1: [0.10, 0.10, 0.10, 0.05, 0.05],
#         2: [0.15, 0.15, 0.15, 0.10, 0.10],
#         3: [0.15, 0.15, 0.15, 0.10, 0.10],
#     },

#     # --- generation --------------------------------------------------------
#     # 21 = orbit length on disk. Padding beyond that repeats the last frame,
#     # which appends a STATIC tail that reinforces "don't move".
#     "num_frames": 21,
#     "num_inference_steps": 20,
#     "height": 480,
#     "width": 480,
#     "seed": 25,
#     "obj_frame_idx": 0,
#     "ref_frame_idx": 0,
# }

# DATA_POINTS = [
#     {"item": "1581_cobblestones_22b468e9c6ea460086dca7e8c9839ae6_elev10_input_rot14_kiara_1_dawn_4k_orbit"},
#     # {"item": "<some_item>", "k_scale": 0.9},
#     # {"item": "<some_item>", "routing": "learned"},      # A/B one pair
#     # {"item": "<some_item>", "hf_gain": 1.0},            # per-item texture tuning
#     # {"item": "<some_item>", "mid_release_sigma": 0.5},  # per-item scaffold tuning
# ]

# # ---------------------------------------------------------------------------
# parser = argparse.ArgumentParser()
# parser.add_argument("--ckpt", required=True)
# parser.add_argument("--output_dir", default="outputs/material_transfer")
# parser.add_argument("--data_dir", default=DATA_DIR)
# parser.add_argument("--routing", default=None, choices=["pure_k", "learned"])
# parser.add_argument("--k_scale", type=float, default=None)
# parser.add_argument("--no_pin", action="store_true", help="do NOT pin the obj orbit (A/B)")
# parser.add_argument("--no_mid_scaffold", action="store_true",
#                     help="do NOT pin the mid motion scaffold (A/B the rotation fix)")
# parser.add_argument("--mid_release_sigma", type=float, default=None,
#                     help="sigma below which the mid scaffold releases (default 0.6)")
# parser.add_argument("--no_texture", action="store_true",
#                     help="disable texture injection (A/B: falls back to plain recolor)")
# parser.add_argument("--hf_gain", type=float, default=None,
#                     help="texture imposition strength (default 0.8)")
# parser.add_argument("--no_material_prompt", action="store_true",
#                     help="do NOT name the material in the mid prompt")
# parser.add_argument("--no_neutralize", action="store_true")
# parser.add_argument("--overwrite", action="store_true")
# parser.add_argument("--save_all_streams", action="store_true")
# parser.add_argument("--steps", type=int, default=None)
# args = parser.parse_args()

# assert args.ckpt.endswith(".pt"), (
#     f"expected a .pt checkpoint, got {args.ckpt} -- the .json sidecar is a summary, "
#     f"not loadable weights")

# NEGATIVE = ("blur, low quality, static, deformed, ugly, flat, bad lighting, text, watermark, "
#             "bad proportions, unnatural movement, jittery camera")
# BASE_PROMPTS = [
#     "A full 360 degree orbital camera rotating to the right around a sphere made of a material. "
#     "Photorealistic, 3D rendering, cinematic studio lighting.",
#     "A full 360 degree orbital camera rotating to the right around an object. "
#     "Photorealistic, 3D rendering, high glossy reflection, cinematic studio lighting.",
#     "A full 360 degree orbital camera rotating to the right around an object. "
#     "Photorealistic, 3D rendering, cinematic studio lighting.",
# ]


# def material_name_from_item(item):
#     """'1581_cobblestones_22b46..._elev10_...' -> 'cobblestones'.
#     Take the tokens between the leading index and the first hash-like/keyword token."""
#     toks = item.split("_")
#     words = []
#     for t in toks[1:]:
#         if len(t) >= 16 and any(ch.isdigit() for ch in t):     # hash id
#             break
#         if t.startswith("elev") or t in ("input", "orbit"):
#             break
#         words.append(t)
#     return " ".join(words) if words else None


# def build_prompts(cfg, item):
#     prompts = list(BASE_PROMPTS)
#     if cfg.get("material_prompt", True):
#         mat = material_name_from_item(item)
#         if mat:
#             prompts[1] = (f"A full 360 degree orbital camera rotating to the right around an "
#                           f"object made of {mat}, detailed {mat} texture covering its surface. "
#                           f"Photorealistic, 3D rendering, cinematic studio lighting.")
#             prompts[0] = (f"A full 360 degree orbital camera rotating to the right around a "
#                           f"sphere made of {mat}, detailed {mat} texture. "
#                           f"Photorealistic, 3D rendering, cinematic studio lighting.")
#     return prompts


# # ---------------------------------------------------------------------------
# # Image helpers
# # ---------------------------------------------------------------------------
# def load_rgb(path, size):
#     img = Image.open(path).convert("RGBA")
#     bg = Image.new("RGBA", img.size, (255, 255, 255, 255))
#     return Image.alpha_composite(bg, img).convert("RGB").resize(size, Image.BICUBIC)


# def _fg_mask(arr):
#     return arr.mean(2) < 0.9


# def load_orbit(folder, size, num_frames):
#     """Full orbit, padded to num_frames by repeating the last frame."""
#     fs = sorted(f for f in os.listdir(folder)
#                 if f.lower().endswith((".png", ".jpg", ".jpeg")))[:21]
#     assert fs, f"no images in {folder}"
#     frames = [load_rgb(os.path.join(folder, f), size) for f in fs]
#     while len(frames) < num_frames:
#         frames.append(frames[-1])
#     return frames


# def neutralize_mid_condition(obj_img, ref_img, strength=1.0):
#     """RECOLOR ONLY (legacy / fallback): rebuild the object image from its
#     luminance, restatisticized to the reference's per-channel mean/std. Carries
#     colour but ZERO spatial texture -- use texture_transfer_condition for the
#     full material. Geometry/shading preserved (shading corr 0.99)."""
#     obj = np.asarray(obj_img).astype(np.float32) / 255.0
#     ref = np.asarray(ref_img).astype(np.float32) / 255.0
#     om, rm = _fg_mask(obj), _fg_mask(ref)
#     if om.sum() < 100 or rm.sum() < 100:
#         return obj_img
#     gray = obj.mean(2)
#     g = gray[om]
#     g_n = (g - g.mean()) / (g.std() + 1e-6)
#     out = obj.copy()
#     for c in range(3):
#         rc = ref[..., c][rm]
#         out[..., c][om] = np.clip(g_n * rc.std() + rc.mean(), 0.0, 1.0)
#     if strength < 1.0:
#         out = strength * out + (1.0 - strength) * obj
#         out[~om] = obj[~om]
#     return Image.fromarray((out * 255).astype(np.uint8))


# def _hist_match_channel(src, ref_vals):
#     """Full histogram matching of src values to the reference distribution
#     (strict upgrade over mean/std: reproduces the whole colour distribution,
#     including multi-modal materials like dark-grout + light-stone)."""
#     s_flat = src.ravel()
#     s_sorted = np.sort(s_flat)
#     r_sorted = np.sort(ref_vals.ravel())
#     idx = np.searchsorted(s_sorted, s_flat, side="left")
#     idx = np.clip((idx / max(len(s_sorted) - 1, 1) * (len(r_sorted) - 1)).astype(int),
#                   0, len(r_sorted) - 1)
#     return r_sorted[idx].reshape(src.shape)


# def texture_transfer_condition(obj_img, ref_img, strength=1.0,
#                                hf_gain=0.8, shade_sigma=9.0, tex_sigma=3.0):
#     """THE TEXTURE PATH. Compose the conditioning image from three parts:
#       shading  = low-pass of the OBJECT's luminance   (keeps the 3D form)
#       texture  = high-pass of the REFERENCE's luminance, centre-cropped from the
#                  sphere's foreground bbox (least distortion) and tiled over the
#                  object's foreground (screen-space; the model refines the wrap)
#       colour   = per-channel HISTOGRAM MATCH to the reference's foreground
#     hf_gain controls how strongly the pattern is imposed (0.5-1.2)."""
#     obj = np.asarray(obj_img).astype(np.float32) / 255.0
#     ref = np.asarray(ref_img).astype(np.float32) / 255.0
#     om, rm = _fg_mask(obj), _fg_mask(ref)
#     if om.sum() < 100 or rm.sum() < 100:
#         return obj_img

#     # object shading (3D form)
#     g_obj = obj.mean(2)
#     shade = cv2.GaussianBlur(g_obj, (0, 0), shade_sigma)

#     # reference texture pattern
#     g_ref = ref.mean(2)
#     hf = g_ref - cv2.GaussianBlur(g_ref, (0, 0), tex_sigma)
#     ys, xs = np.where(rm)
#     y0, y1, x0, x1 = ys.min(), ys.max(), xs.min(), xs.max()
#     ph = max((y1 - y0) // 2, 16)
#     pw = max((x1 - x0) // 2, 16)
#     cy, cx = (y0 + y1) // 2, (x0 + x1) // 2          # centre patch: least sphere distortion
#     py0, px0 = max(cy - ph // 2, 0), max(cx - pw // 2, 0)
#     patch = hf[py0:py0 + ph, px0:px0 + pw]
#     if patch.size == 0:
#         return neutralize_mid_condition(obj_img, ref_img, strength)
#     H, W = g_obj.shape
#     reps_y = H // patch.shape[0] + 2
#     reps_x = W // patch.shape[1] + 2
#     tiled = np.tile(patch, (reps_y, reps_x))[:H, :W]
#     # Normalize the pattern to a controlled contrast: raw high-pass amplitude
#     # varies wildly with the material's frequency content vs tex_sigma, so an
#     # un-normalized pattern can be invisibly weak. hf_gain then means the same
#     # thing for every material (0.8 -> pattern std = 0.8 * 0.10 in luminance).
#     tiled = (tiled - tiled.mean()) / (tiled.std() + 1e-6) * 0.10

#     # recomposed luminance: object's form + reference's pattern
#     new_g = np.clip(shade + hf_gain * tiled, 0.0, 1.0)

#     # colourize: normalized new luminance -> ref stats -> full histogram match
#     out = obj.copy()
#     gsel = new_g[om]
#     gn = (gsel - gsel.mean()) / (gsel.std() + 1e-6)
#     for c in range(3):
#         rc = ref[..., c][rm]
#         base = np.clip(gn * rc.std() + rc.mean(), 0.0, 1.0)
#         out[..., c][om] = _hist_match_channel(base, rc)

#     if strength < 1.0:
#         out = strength * out + (1.0 - strength) * obj
#         out[~om] = obj[~om]
#     return Image.fromarray((out * 255).astype(np.uint8))


# def make_condition(obj_img, ref_img, cfg):
#     """Single entry point: textured condition (default) or plain recolor."""
#     if cfg.get("texture_condition", True):
#         return texture_transfer_condition(
#             obj_img, ref_img, cfg["neutralize_strength"],
#             hf_gain=cfg["hf_gain"], shade_sigma=cfg["shade_sigma"],
#             tex_sigma=cfg["tex_sigma"])
#     if cfg.get("neutralize_mid", True):
#         return neutralize_mid_condition(obj_img, ref_img, cfg["neutralize_strength"])
#     return obj_img


# def transfer_metrics(frames, ref_img, obj_img, obj_orbit=None):
#     """READ transfer_ratio AND silhouette/aspect TOGETHER. transfer_ratio alone
#     is a proxy that assumes the answer has the reference SPHERE's mean colour;
#     it disagrees with ground truth and should not be optimised against.
#     texture_ratio is the number to watch for the texture fix: it should climb
#     toward ~1.0 when the reference's texture energy actually arrives."""
#     def stats(arr):
#         m = _fg_mask(arr)
#         if m.sum() < 100:
#             return None, None, None
#         g = arr.mean(2)
#         gy, gx = np.gradient(g)
#         ys, xs = np.where(m)
#         h, w = max(ys.max() - ys.min(), 1), max(xs.max() - xs.min(), 1)
#         return arr[m].mean(0), float(np.sqrt(gx ** 2 + gy ** 2)[m].mean() * 100), h / w

#     fr = np.stack([np.asarray(f).astype(np.float32) / 255.0 for f in frames[1:]])
#     cols, texs, aspects = [], [], []
#     for a in fr:
#         c, t, asp = stats(a)
#         if c is not None:
#             cols.append(c); texs.append(t); aspects.append(asp)
#     out_rgb = np.mean(cols, 0)
#     ref_rgb, ref_tex, ref_aspect = stats(np.asarray(ref_img).astype(np.float32) / 255.0)
#     obj_rgb, _, obj_aspect = stats(np.asarray(obj_img).astype(np.float32) / 255.0)
#     d_ref = float(np.linalg.norm(out_rgb - ref_rgb))
#     d_obj = float(np.linalg.norm(out_rgb - obj_rgb))
#     aspects = np.array(aspects)
#     drift = float(aspects[-1] - aspects[0]) if len(aspects) > 1 else 0.0

#     m = {
#         "dist_to_ref": round(d_ref, 4),
#         "dist_to_obj": round(d_obj, 4),
#         "transfer_ratio": round(d_obj / (d_ref + d_obj + 1e-6), 4),
#         "texture_ratio": round(float(np.mean(texs)) / (ref_tex + 1e-6), 4),
#         "out_texture_energy": round(float(np.mean(texs)), 3),
#         "ref_texture_energy": round(ref_tex, 3),
#         "obj_aspect_ratio": round(float(obj_aspect), 3),
#         "aspect_drift_across_orbit": round(drift, 3),
#         "shape_warning": bool(abs(drift) > 0.3),
#         "shape_test_valid": bool(abs(float(obj_aspect) - 1.0) > 0.25),
#         # aspect > ~2.0 is the documented failure regime
#         "high_aspect_risk": bool(float(obj_aspect) > 2.0),
#     }
#     if obj_orbit is not None:
#         # silhouette IoU vs the object's own orbit: the direct shape number,
#         # immune to the orbit-closure assumption in aspect_drift
#         truth = np.stack([np.asarray(f).astype(np.float32) / 255.0 for f in obj_orbit[1:]])
#         n = min(len(fr), len(truth))
#         a, b = fr[:n].mean(-1) < 0.9, truth[:n].mean(-1) < 0.9
#         ious = [(a[i] & b[i]).sum() / ((a[i] | b[i]).sum() + 1e-6) for i in range(n)]
#         m["silhouette_iou"] = round(float(np.mean(ious)), 4)
#         m["silhouette_iou_first_frame"] = round(float(ious[0]), 4)
#         # motion check: per-frame IoU of the OUTPUT against ITS OWN first frame.
#         # A static video scores ~1.0 everywhere; a real orbit dips in the middle
#         # and recovers. self_iou_min < ~0.85 indicates actual rotation.
#         self_ious = [(a[i] & a[0]).sum() / ((a[i] | a[0]).sum() + 1e-6) for i in range(n)]
#         m["self_iou_min"] = round(float(np.min(self_ious)), 4)
#         m["is_static_suspect"] = bool(float(np.min(self_ious)) > 0.92)
#     return m


# # ---------------------------------------------------------------------------
# # Pipeline
# # ---------------------------------------------------------------------------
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

# ckpt = torch.load(args.ckpt, map_location="cpu", weights_only=False)
# BIN_EDGES = list(ckpt["bin_edges"])
# N_BINS = len(BIN_EDGES) + 1
# PATCH_T = int(ckpt["patch_t"])
# F_TOK_TRAIN = int(ckpt["f_tok"])
# print(f"ckpt: {N_BINS} bins, edges={BIN_EDGES}, F_tok train={F_TOK_TRAIN}")


# def timestep_to_bin(t):
#     b = 0
#     for e in BIN_EDGES:
#         if t >= e:
#             b += 1
#     return b


# swap_modules = []
# for name, module in pipe.dit.named_modules():
#     if name.endswith("self_attn.attn"):
#         module.name = name
#         module.v_scale = 1.0
#         swap_modules.append(module)
# assert len(swap_modules) == 30, f"expected 30 swap layers, got {len(swap_modules)}"

# CURRENT_T = [1000.0]
# LAYER_W = {}
# LAYER_K = {}
# CFG = {}          # active data point config, set per item

# # ---------------------------------------------------------------------------
# # Bin tracking + obj-orbit pinning + mid motion scaffold.
# # A forward_pre_hook on pipe.dit is NOT sufficient -- if the pipeline reaches the
# # DiT via model_fn_wan_video or dit.forward(), __call__ is bypassed and the hook
# # silently never runs, freezing CURRENT_T at 1000.0 (top bin) for every step.
# # Patch all three paths and count firings.
# #
# # WHY THE MID SCAFFOLD EXISTS: motion layout is decided in the first few
# # high-sigma steps; at those sigmas the pinned obj stream is ~pure noise, so
# # obj-K carries no orbit information exactly when motion is locked in -> the
# # TI2V prior holds the conditioning frame (material perfect, rotation zero).
# # Pinning MID to the TEXTURED orbit during those steps injects the rotation
# # where it counts, then releasing (< mid_release_sigma) lets pure-K + native V
# # finish the material unconstrained.
# # ---------------------------------------------------------------------------
# PIN = {"lat": None, "noise": None, "mid_lat": None, "mid_noise": None,
#        "fired": 0, "pinned": 0, "mid_pinned": 0}
# _orig_fn = wv.model_fn_wan_video
# _orig_fwd = pipe.dit.forward


# def _sigma_for(t_val):
#     ts = pipe.scheduler.timesteps.to("cpu")
#     i = int(torch.argmin((ts - t_val).abs()).item())
#     return float(pipe.scheduler.sigmas[i])


# def _intercept(latents, t):
#     if t is None:
#         return
#     CURRENT_T[0] = float(t.flatten()[0].item())
#     PIN["fired"] += 1
#     if latents is None or latents.shape[0] <= 2:
#         return
#     s = _sigma_for(CURRENT_T[0])
#     # obj stream: always pinned to the real orbit (noised to sigma_t)
#     if PIN["lat"] is not None:
#         noised = (1.0 - s) * PIN["lat"] + s * PIN["noise"]       # flow-matching forward
#         latents[2:3, :, 1:] = noised[:, :, 1:].to(latents.dtype)  # frame 0 = fused cond
#         PIN["pinned"] += 1
#     # mid stream: scaffolded to the TEXTURED orbit at high noise only
#     if PIN["mid_lat"] is not None and s >= float(CFG.get("mid_release_sigma", 0.6)):
#         nm = (1.0 - s) * PIN["mid_lat"] + s * PIN["mid_noise"]
#         latents[1:2, :, 1:] = nm[:, :, 1:].to(latents.dtype)      # frame 0 = fused cond
#         PIN["mid_pinned"] += 1


# def _patched_fn(*a, **kw):
#     _intercept(kw.get("latents", a[0] if a else None), kw.get("timestep"))
#     return _orig_fn(*a, **kw)


# def _patched_fwd(*a, **kw):
#     t = kw.get("timestep", a[1] if len(a) >= 2 else None)
#     _intercept(kw.get("latents", a[0] if a else None), t)
#     return _orig_fwd(*a, **kw)


# wv.model_fn_wan_video = _patched_fn
# for _at in ("model_fn", "model_fn_wan_video"):
#     if hasattr(pipe, _at):
#         setattr(pipe, _at, _patched_fn)
# pipe.dit.forward = _patched_fwd


# def _layer_pre_hook(module, a):
#     if CFG.get("routing") == "pure_k":
#         module.swp = PURE_K_W
#         module.k_scale = K_SCALE_T
#         module.v_scale = float(CFG["v_scale"])
#     else:
#         b = timestep_to_bin(CURRENT_T[0])
#         module.swp = LAYER_W[module.name][b]
#         module.k_scale = LAYER_K[module.name][b]
#         module.v_scale = 1.0
#     module.swapping_enabled = True


# for m in swap_modules:
#     m.register_forward_pre_hook(_layer_pre_hook)


# # ---------------------------------------------------------------------------
# # Weight construction
# # ---------------------------------------------------------------------------
# def build_pure_k(f_tok, k_scale):
#     """swp = [ref, mid, obj]. Frame 0 stays anchored to mid (the fused
#     conditioning frame); every other frame routes K entirely from obj."""
#     w = torch.zeros(3, f_tok)
#     w[2, :] = 1.0
#     w[:, 0] = torch.tensor([0.0, 1.0, 0.0])
#     return (w.to("cuda", torch.bfloat16),
#             torch.tensor(k_scale, device="cuda", dtype=torch.bfloat16))


# def interp_frames(w, f_new):
#     if w.shape[1] == f_new:
#         return w
#     body = F.interpolate(w[:, 1:].unsqueeze(0), size=f_new - 1, mode="linear",
#                          align_corners=True).squeeze(0)
#     body = body / body.sum(0, keepdim=True).clamp(min=1e-6)
#     return torch.cat([w[:, :1], body], dim=1)


# def install_learned_weights(cfg, f_tok_infer):
#     boosts, gammas, kcaps = cfg["ref_boost"], cfg["sharpen_gamma"], cfg["k_cap"]
#     layer_override = cfg.get("layer_k_override", {})
#     for m in swap_modules:
#         block_idx = int(m.name.split(".")[1])
#         logits = ckpt["swp_logits"][m.name]
#         klog = ckpt["k_logits"][m.name]
#         ws, ks = [], []
#         for b in range(N_BINS):
#             w = torch.softmax(logits[b].float(), dim=0)
#             if boosts[b] != 1.0:
#                 w[0] = w[0] * boosts[b]
#                 w = w / w.sum(0, keepdim=True).clamp(min=1e-6)
#             if gammas[b] != 1.0:
#                 w = w ** gammas[b]
#                 w = w / w.sum(0, keepdim=True).clamp(min=1e-6)
#             if cfg["frame_profile"] != "learned" and w.shape[1] > 1:
#                 body = w[:, 1:]
#                 agg = body.max(dim=1).values if cfg["frame_profile"] == "flat_max" else body.mean(dim=1)
#                 agg = agg / agg.sum().clamp(min=1e-6)
#                 w[:, 1:] = agg.unsqueeze(1).expand_as(body)
#             n_anchor = max(0, min(cfg["anchor_frames"], w.shape[1]))
#             if n_anchor > 0:
#                 w[:, :n_anchor] = torch.tensor([[0.0], [1.0], [0.0]]).expand(3, n_anchor)
#             ws.append(interp_frames(w, f_tok_infer).to("cuda", torch.bfloat16))
#             cap = kcaps[b]
#             if block_idx in layer_override:
#                 cap = min(cap, layer_override[block_idx][b])
#             ks.append(min(torch.sigmoid(klog[b]).item(), cap))
#         LAYER_W[m.name] = ws
#         LAYER_K[m.name] = ks


# def nth_frame(folder, idx):
#     fs = sorted(f for f in os.listdir(folder) if f.lower().endswith((".png", ".jpg", ".jpeg")))
#     assert fs, f"no images in {folder}"
#     return os.path.join(folder, fs[min(idx, len(fs) - 1)])


# # ---------------------------------------------------------------------------
# # Main loop
# # ---------------------------------------------------------------------------
# os.makedirs(args.output_dir, exist_ok=True)
# print(f"\n{len(DATA_POINTS)} data point(s)\n")

# for i, dp in enumerate(DATA_POINTS):
#     cfg = DEFAULTS.copy()
#     cfg.update(dp)
#     if args.routing:
#         cfg["routing"] = args.routing
#     if args.k_scale is not None:
#         cfg["k_scale"] = args.k_scale
#     if args.steps is not None:
#         cfg["num_inference_steps"] = args.steps
#     if args.no_pin:
#         cfg["pin_obj_orbit"] = False
#     if args.no_mid_scaffold:
#         cfg["pin_mid_scaffold"] = False
#     if args.mid_release_sigma is not None:
#         cfg["mid_release_sigma"] = args.mid_release_sigma
#     if args.no_texture:
#         cfg["texture_condition"] = False
#     if args.hf_gain is not None:
#         cfg["hf_gain"] = args.hf_gain
#     if args.no_material_prompt:
#         cfg["material_prompt"] = False
#     if args.no_neutralize:
#         cfg["neutralize_mid"] = False
#     CFG.clear(); CFG.update(cfg)

#     item = cfg["item"]
#     item_dir = os.path.join(args.data_dir, item)
#     ref_dir, obj_dir = os.path.join(item_dir, "ref"), os.path.join(item_dir, "obj")
#     ref_path = cfg.get("reference_image_path") or nth_frame(ref_dir, cfg["ref_frame_idx"])
#     obj_path = cfg.get("object_image_path") or nth_frame(obj_dir, cfg["obj_frame_idx"])

#     tag = f"{cfg['routing']}-k{cfg['k_scale']}" if cfg["routing"] == "pure_k" else "learned"
#     tag += "_pin" if cfg["pin_obj_orbit"] else "_nopin"
#     tag += f"_scaf{cfg['mid_release_sigma']}" if cfg["pin_mid_scaffold"] else "_noscaf"
#     tag += f"_tex{cfg['hf_gain']}" if cfg["texture_condition"] else \
#         ("" if cfg["neutralize_mid"] else "_raw")
#     dir_name = f"{item}_{tag}"
#     out_dir = os.path.join(args.output_dir, dir_name)
#     pred_dir = os.path.join(out_dir, "pred")
#     last_frame = os.path.join(pred_dir, f"{cfg['num_frames'] - 2:03d}.png")

#     if os.path.exists(last_frame) and not args.overwrite:
#         print(f"[{i+1}/{len(DATA_POINTS)}] skip (exists): {dir_name}")
#         continue
#     os.makedirs(pred_dir, exist_ok=True)

#     torch.manual_seed(cfg["seed"]); np.random.seed(cfg["seed"])
#     torch.cuda.manual_seed(cfg["seed"]); random.seed(cfg["seed"])

#     size = (cfg["width"], cfg["height"])
#     ref_img = load_rgb(ref_path, size)
#     obj_img = load_rgb(obj_path, size)
#     mid_cond = make_condition(obj_img, ref_img, cfg)
#     mid_cond.save(os.path.join(out_dir, "mid_condition_used.png"))

#     prompts = build_prompts(cfg, item)

#     # --- obj-orbit pinning ------------------------------------------------
#     obj_orbit = load_orbit(obj_dir, size, cfg["num_frames"])
#     if cfg["pin_obj_orbit"]:
#         with torch.no_grad():
#             z = pipe.vae.encode(pipe.preprocess_video(obj_orbit), device=pipe.device)
#         PIN["lat"] = z.to(pipe.torch_dtype)
#         torch.manual_seed(cfg["seed"])
#         PIN["noise"] = torch.randn_like(PIN["lat"])
#     else:
#         PIN["lat"] = PIN["noise"] = None

#     # --- mid motion scaffold (rotation fix) --------------------------------
#     # The scaffold orbit goes through the SAME condition maker as mid_cond, so
#     # it carries the reference's texture + colour and the orbit's rotation,
#     # never the object's original material.
#     if cfg["pin_mid_scaffold"]:
#         scaffold_orbit = [make_condition(f, ref_img, cfg) for f in obj_orbit]
#         with torch.no_grad():
#             zm = pipe.vae.encode(pipe.preprocess_video(scaffold_orbit), device=pipe.device)
#         PIN["mid_lat"] = zm.to(pipe.torch_dtype)
#         torch.manual_seed(cfg["seed"] + 1)
#         PIN["mid_noise"] = torch.randn_like(PIN["mid_lat"])
#     else:
#         PIN["mid_lat"] = PIN["mid_noise"] = None

#     # --- weights -----------------------------------------------------------
#     f_lat = (cfg["num_frames"] - 1) // 4 + 1
#     f_tok = f_lat // PATCH_T
#     if cfg["routing"] == "pure_k":
#         PURE_K_W, K_SCALE_T = build_pure_k(f_tok, cfg["k_scale"])
#     else:
#         install_learned_weights(cfg, f_tok)

#     print(f"[{i+1}/{len(DATA_POINTS)}] {dir_name}\n"
#           f"    routing={cfg['routing']} k_scale={cfg['k_scale']} v_scale={cfg['v_scale']} "
#           f"pin_obj_orbit={cfg['pin_obj_orbit']} mid_scaffold={cfg['pin_mid_scaffold']}"
#           f"(release@{cfg['mid_release_sigma']}) texture={cfg['texture_condition']}"
#           f"(hf_gain={cfg['hf_gain']}) material_prompt={cfg['material_prompt']}")

#     fired0, pinned0, mid0 = PIN["fired"], PIN["pinned"], PIN["mid_pinned"]
#     videos = pipe(
#         prompts=prompts,
#         negative_prompt=NEGATIVE,
#         input_images=[ref_img, mid_cond, obj_img],
#         height=cfg["height"],
#         width=cfg["width"],
#         num_frames=cfg["num_frames"],
#         num_inference_steps=cfg["num_inference_steps"],
#         seed=cfg["seed"],
#         swap_range=(0.0, 1.0),
#     )

#     assert PIN["fired"] > fired0, (
#         "bin tracker never fired -- CURRENT_T frozen, per-bin weights meaningless. "
#         "Inspect how the pipeline reaches the DiT.")
#     if cfg["pin_obj_orbit"]:
#         assert PIN["pinned"] > pinned0, "obj-orbit pinning never applied"
#     if cfg["pin_mid_scaffold"]:
#         assert PIN["mid_pinned"] > mid0, (
#             "mid scaffold never applied -- either mid_release_sigma is above the whole "
#             "sigma schedule (check scheduler.sigmas) or the latents batch was <3 streams")
#     print(f"    dit calls={PIN['fired']-fired0}  obj pins={PIN['pinned']-pinned0}  "
#           f"mid pins={PIN['mid_pinned']-mid0}")

#     mid = videos[1]
#     for j, frame in enumerate(mid[1:]):
#         frame.save(os.path.join(pred_dir, f"{j:03d}.png"))
#     save_video(mid, os.path.join(out_dir, "vid_mid.mp4"), fps=15, quality=5)
#     if args.save_all_streams:
#         save_video(videos[0], os.path.join(out_dir, "vid_ref.mp4"), fps=15, quality=5)
#         save_video(videos[2], os.path.join(out_dir, "vid_obj.mp4"), fps=15, quality=5)

#     metrics = transfer_metrics(mid, ref_img, obj_img, obj_orbit)
#     with open(os.path.join(out_dir, "metrics.json"), "w") as f:
#         json.dump({"config": {k: v for k, v in cfg.items()},
#                    "ckpt": args.ckpt, "ref_path": ref_path, "obj_path": obj_path,
#                    "prompts_used": prompts,
#                    "dit_calls": PIN["fired"] - fired0,
#                    "obj_pins_applied": PIN["pinned"] - pinned0,
#                    "mid_pins_applied": PIN["mid_pinned"] - mid0,
#                    "metrics": metrics}, f, indent=2)

#     print(f"    -> silhouette_iou={metrics.get('silhouette_iou')} "
#           f"(frame1={metrics.get('silhouette_iou_first_frame')})  "
#           f"dist_to_ref={metrics['dist_to_ref']}")
#     print(f"    -> texture_ratio={metrics['texture_ratio']} "
#           f"(out {metrics['out_texture_energy']} vs ref {metrics['ref_texture_energy']}; "
#           f"~1.0 = reference texture energy fully arrived)")
#     print(f"    -> self_iou_min={metrics.get('self_iou_min')} "
#           + ("!!! STATIC SUSPECT (no rotation detected)" if metrics.get("is_static_suspect")
#              else "(rotation present)"))
#     print(f"    -> obj_aspect={metrics['obj_aspect_ratio']} "
#           f"drift={metrics['aspect_drift_across_orbit']:+.3f}"
#           + ("   !!! SHAPE WARNING" if metrics["shape_warning"] else ""))
#     if metrics["high_aspect_risk"]:
#         print("    -> NOTE: obj aspect > 2.0 is the documented failure regime "
#               "(compact blob rendered instead of an elongated object; a blob is also "
#               "rotation-invariant, so validate motion/texture changes on an aspect ~1 item)")

#     del videos, mid
#     torch.cuda.empty_cache(); gc.collect()

# print("\nDone. Reference numbers (held-out, pure_k k=0.7, pre-scaffold/pre-texture):")
# print("  metal  silhouette_iou 0.980  gt_rmse_fg 0.244")
# print("  rocks  silhouette_iou 0.975  gt_rmse_fg 0.200")
# print("  cobble silhouette_iou 0.454  (aspect 2.384 -- known limitation)")