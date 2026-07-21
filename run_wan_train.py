# """
# run_wan_trained.py — run Wan2.2-TI2V-5B material transfer with TRAINED swap weights.

# Usage:
#   # single pair
#   python run_wan_trained.py --ref /path/to/ref/000.png --obj /path/to/obj/000.png

#   # batch over the whole mvpbr test-output dataset (same layout as training)
#   python run_wan_trained.py --seva_root /home/keshav/FROMAT/mvpbr-main/outputs/seva

#   # hard one-hot gating instead of soft weights (mvpbr-style, threshold 0.75)
#   python run_wan_trained.py --ref ... --obj ... --hard

# IMPORTANT: prompts, resolution, frame count, and mid-stream conditioning below
# are kept identical to train_wan_swap.py — the weights were learned under these
# settings, so evaluate with them first before changing anything.
# """

# import argparse
# import glob
# import json
# import os

# import torch
# from diffsynth.pipelines.wan_video import ModelConfig, WanVideoPipeline
# from diffsynth.utils.data import save_video
# from PIL import Image

# os.environ.setdefault("MODELSCOPE_CACHE", "/data/modelscope")
# os.environ.setdefault("DIFFSYNTH_MODEL_BASE_PATH", "/data/modelscope")

# # ---------------------------------------------------------------------------
# # Args
# # ---------------------------------------------------------------------------
# parser = argparse.ArgumentParser()
# parser.add_argument("--ckpt", default="/home/keshav/FROMAT/DiffSynth-Studio/wan_5b_swap/outputs/wan_swap_train_vonly_3/models/swap_logits_step_4000.pt")
# parser.add_argument("--ref", default=None, help="reference (material) image for single-pair mode")
# parser.add_argument("--obj", default=None, help="object image for single-pair mode")
# parser.add_argument("--seva_root", default=None, help="batch mode: seva tree with <item>_orbit/{obj,ref}")
# parser.add_argument("--output_dir", default="outputs/wan_trained")
# parser.add_argument("--hard", action="store_true", help="one-hot gate layers (mvpbr-style)")
# parser.add_argument("--hard_threshold", type=float, default=0.75)
# parser.add_argument("--height", type=int, default=480)   # must match training
# parser.add_argument("--width", type=int, default=480)    # must match training
# parser.add_argument("--num_frames", type=int, default=121)
# parser.add_argument("--seed", type=int, default=0)
# parser.add_argument("--save_all_streams", action="store_true", help="also save ref/obj stream videos")
# parser.add_argument("--manual", default=None, choices=["author", "all_ref"],
#                     help="use a manual config instead of the trained checkpoint")
# parser.add_argument("--swap_range", type=float, nargs=2, default=[0.0, 1.0],
#                     help="when swapping is active, e.g. 0.5 1.0 = only the high-noise half")
# parser.add_argument("--work_type", type=str, required=True,  # Keeps "single_12" as the default if not specified
#     help="Type of work operation to perform"
# )
# args = parser.parse_args()

# assert (args.ref and args.obj) or args.seva_root, "give --ref/--obj or --seva_root"

# # --- must match train_wan_swap.py ---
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

# # ---------------------------------------------------------------------------
# # Load pipeline (same configs as run_wan_5b.py)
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

# # # ---------------------------------------------------------------------------
# # # Load trained swap weights onto the INNER AttentionModule (self_attn.attn)
# # # ---------------------------------------------------------------------------
# # print(f"Loading swap weights: {args.ckpt}")
# # ckpt = torch.load(args.ckpt, map_location="cpu")

# # applied, resolved = 0, {}
# # ckpt = None if args.manual else torch.load(args.ckpt, map_location="cpu")

# # for name, module in pipe.dit.named_modules():
# #     if name.endswith("self_attn.attn"):
# #         layer_idx = int(name.split(".")[1])          # "blocks.N.self_attn.attn" -> N

# #         if args.manual == "author":
# #             # author's intuition: first 2 + last 2 layers -> reference, middle -> object
# #             swp = [1.0, 0.0, 0.0] if layer_idx in (0, 1, 28, 29) else [0.0, 0.0, 1.0]
# #         elif args.manual == "all_ref":
# #             swp = [1.0, 0.0, 0.0]                    # full swap; rely on --swap_range to limit it in time
# #         else:
# #             w = torch.softmax(ckpt[name].float(), dim=0)
# #             if args.hard:
# #                 if w[1] > args.hard_threshold:
# #                     swp = [0.0, 1.0, 0.0]
# #                 elif w[0] > w[2]:
# #                     swp = [1.0, 0.0, 0.0]
# #                 else:
# #                     swp = [0.0, 0.0, 1.0]
# #             else:
# #                 swp = w.tolist()

# #         module.swp = swp
# #         module.swapping_enabled = True
# #         module.name = name
# #         resolved[name] = swp
# #         applied += 1

# # =====================================================================
# # BIN-AWARE SWAP LOADING FOR INFERENCE
# # Paste this in place of your current weight-loading loop in the inference
# # script (run_wan_trained.py or run_wan_train.py). It loads the [N_BINS, 3]
# # checkpoint and installs a hook so each denoising step uses the weight
# # vector for that step's noise bin — matching how training selected bins.
# #
# # Requires: the checkpoint saved by the bin version of train_wan_swap.py
# # (keys "blocks.N.self_attn.attn" -> tensor [N_BINS, 3], plus "_bin_edges").
# # =====================================================================

# import torch

# # ---- optional inference-time controls (add as argparse args if you like) ----
# HARD = getattr(args, "hard", False)                 # one-hot gate per bin
# HARD_THRESHOLD = getattr(args, "hard_threshold", 0.6)
# SWAP_RANGE = getattr(args, "swap_range", [0.0, 1.0])  # timestep fraction window

# ckpt = torch.load(args.ckpt, map_location="cpu")
# BIN_EDGES = ckpt.get("_bin_edges", torch.tensor([250.0, 500.0, 750.0])).tolist()
# N_BINS = len(BIN_EDGES) + 1
# print(f"Loaded bin checkpoint: {N_BINS} bins, edges={BIN_EDGES}")


# def timestep_to_bin(t_val):
#     b = 0
#     for edge in BIN_EDGES:
#         if t_val >= edge:
#             b += 1
#     return b


# def resolve_bin_weights(logits_row):
#     """[3] logits -> [3] weights, soft or hard."""
#     w = torch.softmax(logits_row.float(), dim=0)
#     if HARD:
#         if w[1] > HARD_THRESHOLD:
#             return [0.0, 1.0, 0.0]
#         return [1.0, 0.0, 0.0] if w[0] > w[2] else [0.0, 0.0, 1.0]
#     return w.tolist()


# # Precompute, per layer, the resolved weight vector for every bin.
# # layer_bin_weights[name] = [ [ref,mid,obj]_bin0, ..., _binN ]
# layer_bin_weights = {}
# applied = 0
# for name, module in pipe.dit.named_modules():
#     if name.endswith("self_attn.attn"):
#         assert name in ckpt, f"checkpoint missing {name}"
#         logits = ckpt[name]                       # [N_BINS, 3]
#         layer_bin_weights[name] = [resolve_bin_weights(logits[b]) for b in range(N_BINS)]
#         module.name = name
#         module.swapping_enabled = True
#         module.swp = layer_bin_weights[name][N_BINS - 1]  # default until hook fires
#         applied += 1
# assert applied == 30, f"expected 30 swap layers, applied {applied}"

# # The DiT forward receives `timestep`; a pre-forward hook reads it, decides the
# # bin, and also enforces SWAP_RANGE (disable swapping outside the window).
# CURRENT_T = [1000.0]


# def _dit_pre_hook(dit, args_, kwargs_):
#     # timestep may be positional (args_[1]) or in kwargs
#     t = kwargs_.get("timestep", None)
#     if t is None and len(args_) >= 2:
#         t = args_[1]
#         print(f"[DIT] t={None if t is None else float(t.flatten()[0])}")
#     if t is not None:
#         CURRENT_T[0] = float(t.flatten()[0].item())


# pipe.dit.register_forward_pre_hook(_dit_pre_hook, with_kwargs=True)


# def _layer_pre_hook(module, args_):
#     t = CURRENT_T[0]
#     if timestep_to_bin(t) >= 2:            # bins 2,3 = high noise = shape phase
#         module.swapping_enabled = False    # let the object define structure
#         return
#     frac = t / 1000.0
#     if SWAP_RANGE[0] <= frac <= SWAP_RANGE[1]:
#         module.swp = layer_bin_weights[module.name][timestep_to_bin(t)]
#         module.swapping_enabled = True
#     else:
#         module.swapping_enabled = False   # outside window: no swap this step


# for name, module in pipe.dit.named_modules():
#     if name.endswith("self_attn.attn"):
#         module.register_forward_pre_hook(_layer_pre_hook)

# mode = f"hard(thr={HARD_THRESHOLD})" if HARD else "soft"
# print(f"Applied bin-aware swap to {applied} layers ({mode}, swap_range={SWAP_RANGE})")
# # =====================================================================
# # END BIN-AWARE SWAP LOADING
# # =====================================================================

# # for name, module in pipe.dit.named_modules():
# #     if name.endswith("self_attn.attn"):
# #         module.swp = [1.0, 0.0, 0.0]   # force ALL layers to the reference stream

# assert applied == 30, f"expected 30 swap layers, applied {applied}"
# # mode = f"hard (threshold {args.hard_threshold})" if args.hard else "soft"
# # print(f"Applied trained weights to {applied} layers ({mode})")

# # os.makedirs(args.output_dir, exist_ok=True)
# # with open(os.path.join(args.output_dir, "applied_swp_config.json"), "w") as f:
# #     json.dump(resolved, f, indent=4)

# # ---------------------------------------------------------------------------
# # Collect work items
# # ---------------------------------------------------------------------------
# def first_frame(folder):
#     frames = sorted(f for f in os.listdir(folder) if f.lower().endswith((".png", ".jpg", ".jpeg")))
#     return os.path.join(folder, frames[0])


# if args.seva_root:
#     work = []
#     for obj_dir in sorted(glob.glob(os.path.join(args.seva_root, "*", "obj"))):
#         item_dir = os.path.dirname(obj_dir)
#         ref_dir = os.path.join(item_dir, "ref")
#         if os.path.isdir(ref_dir):
#             work.append((os.path.basename(item_dir), first_frame(ref_dir), first_frame(obj_dir)))
#     print(f"Batch mode: {len(work)} items")
# else:
#     work = [(args.work_type, args.ref, args.obj)]


# def load_image(path):
#     img = Image.open(path).convert("RGBA")
#     bg = Image.new("RGBA", img.size, (255, 255, 255, 255))
#     return Image.alpha_composite(bg, img).convert("RGB").resize((args.width, args.height), Image.BICUBIC)


# # ---------------------------------------------------------------------------
# # Generate
# # ---------------------------------------------------------------------------
# for item_name, ref_path, obj_path in work:
#     out_dir = os.path.join(args.output_dir, item_name)
#     out_path = os.path.join(out_dir, "vid_mid.mp4")
#     if os.path.exists(out_path):
#         print(f"skip (exists): {item_name}")
#         continue
#     os.makedirs(out_dir, exist_ok=True)

#     ref_img = load_image(ref_path)
#     obj_img = load_image(obj_path)
#     # conditioning matches training: [ref, OBJECT, obj]
#     input_images = [ref_img, obj_img, obj_img]

#     cnt = 0
#     for name, module in pipe.dit.named_modules():
#         if name.endswith("self_attn.attn"):
#             module.swapping_enabled = True
#             cnt += 1
#     print(f"[FORCE] set swapping_enabled=True on {cnt} modules")

#     # verify by reading it back
#     for name, module in pipe.dit.named_modules():
#         if name == "blocks.25.self_attn.attn":
#             print(f"[VERIFY] {name}.swapping_enabled = {module.swapping_enabled}")

#     print(f"Generating: {item_name}")
#     videos = pipe(
#         prompts=PROMPTS,
#         negative_prompt=NEGATIVE,
#         input_images=input_images,
#         height=args.height,
#         width=args.width,
#         num_frames=args.num_frames,
#         seed=args.seed,
#         swap_range=args.swap_range,
#     )

#     save_video(videos[1], out_path, fps=25, quality=5)
#     if args.save_all_streams:
#         save_video(videos[0], os.path.join(out_dir, "vid_ref.mp4"), fps=25, quality=5)
#         save_video(videos[2], os.path.join(out_dir, "vid_obj.mp4"), fps=25, quality=5)
#     # also dump the mid-stream frames as PNGs for metrics against targets/
#     frames_dir = os.path.join(out_dir, "pred")
#     os.makedirs(frames_dir, exist_ok=True)
#     for i, frame in enumerate(videos[1]):
#         frame.save(os.path.join(frames_dir, f"{i:03d}.png"))

# print("Done.")

# # """
# # run_wan_trained.py — Wan2.2-TI2V-5B material transfer with trained or manual swap configs.

# # The pipeline is loaded ONCE; every requested config (and every input pair) is
# # generated inside the same process, so sweeps don't pay the multi-minute model
# # loading cost per run.

# # Usage:
# #   # sweep several configs on a single pair (fast preview settings)
# #   python run_wan_trained.py --ref REF.png --obj OBJ.png \
# #       --configs author all_ref@0.5-1.0 all_ref@0.7-1.0 trained_hard \
# #       --steps 30 --cfg_scale 1.0

# #   # one trained config over the whole dataset, final quality
# #   python run_wan_trained.py --seva_root .../outputs/seva --configs trained_hard

# # Config names:
# #   trained            soft weights from --ckpt
# #   trained_hard       one-hot gated weights from --ckpt (see --hard_threshold)
# #   author             layers 0,1,28,29 -> reference, rest -> object
# #   all_ref            every layer -> reference (combine with a time range!)
# #   none               swapping disabled (baseline)
# # Any config can carry a swap time range suffix: NAME@LO-HI (fractions of the
# # noise schedule; swapping is active while timestep >= LO*1000 ... HI*1000).
# # Example: all_ref@0.5-1.0 = full swap, but only during the high-noise half.
# # """

# # import argparse
# # import glob
# # import json
# # import os

# # import torch
# # from diffsynth.pipelines.wan_video import ModelConfig, WanVideoPipeline
# # from diffsynth.utils.data import save_video
# # from PIL import Image

# # os.environ.setdefault("MODELSCOPE_CACHE", "/data/modelscope")
# # os.environ.setdefault("DIFFSYNTH_MODEL_BASE_PATH", "/data/modelscope")

# # # ---------------------------------------------------------------------------
# # # Args
# # # ---------------------------------------------------------------------------
# # parser = argparse.ArgumentParser()
# # parser.add_argument("--ckpt", default="/home/keshav/FROMAT/DiffSynth-Studio/wan_5b_swap/outputs/wan_swap_train_v2/models/swap_logits_step_2000.pt")
# # parser.add_argument("--ref", default=None, help="reference (material) image for single-pair mode")
# # parser.add_argument("--obj", default=None, help="object image for single-pair mode")
# # parser.add_argument("--seva_root", default=None, help="batch mode: seva tree with <item>_orbit/{obj,ref}")
# # parser.add_argument("--output_dir", default="outputs/wan_trained")
# # parser.add_argument("--configs", nargs="+", default=["trained"],
# #                     help="one or more of: trained trained_hard author all_ref none, "
# #                          "optionally with @LO-HI time range, e.g. all_ref@0.5-1.0")
# # parser.add_argument("--hard_threshold", type=float, default=0.75)
# # parser.add_argument("--steps", type=int, default=50, help="denoising steps (30 is fine for sweeps)")
# # parser.add_argument("--cfg_scale", type=float, default=None,
# #                     help="set 1.0 to disable the negative-prompt pass (~2x faster)")
# # parser.add_argument("--height", type=int, default=480)   # must match training
# # parser.add_argument("--width", type=int, default=480)    # must match training
# # parser.add_argument("--num_frames", type=int, default=25)
# # parser.add_argument("--seed", type=int, default=0)
# # parser.add_argument("--save_all_streams", action="store_true", help="also save ref/obj stream videos")
# # args = parser.parse_args()

# # assert (args.ref and args.obj) or args.seva_root, "give --ref/--obj or --seva_root"

# # # --- must match train_wan_swap.py ---
# # PROMPTS = [
# #     "A full 360 degree orbital camera rotating to the right around a sphere made of a material. "
# #     "Photorealistic, 3D rendering, cinematic studio lighting.",
# #     "A full 360 degree orbital camera rotating to the right around an object. "
# #     "Photorealistic, 3D rendering, high glossy reflection, cinematic studio lighting.",
# #     "A full 360 degree orbital camera rotating to the right around an object. "
# #     "Photorealistic, 3D rendering, cinematic studio lighting.",
# # ]
# # NEGATIVE = ("blur, low quality, static, deformed, ugly, flat, bad lighting, text, watermark, "
# #             "bad proportions, unnatural movement, jittery camera")

# # # ---------------------------------------------------------------------------
# # # Config parsing
# # # ---------------------------------------------------------------------------
# # def parse_config(spec):
# #     """'all_ref@0.5-1.0' -> ('all_ref', [0.5, 1.0]);  'author' -> ('author', [0.0, 1.0])"""
# #     if "@" in spec:
# #         name, rng = spec.split("@", 1)
# #         lo, hi = rng.split("-")
# #         return name, [float(lo), float(hi)]
# #     return spec, [0.0, 1.0]


# # def build_swp_table(config_name, ckpt):
# #     """Return {layer_idx: [ref, mid, obj]} for all 30 layers."""
# #     table = {}
# #     for i in range(30):
# #         if config_name == "author":
# #             table[i] = [1.0, 0.0, 0.0] if i in (0, 1, 28, 29) else [0.0, 0.0, 1.0]
# #         elif config_name == "all_ref":
# #             table[i] = [1.0, 0.0, 0.0]
# #         elif config_name == "none":
# #             table[i] = [0.0, 1.0, 0.0]
# #         elif config_name in ("trained", "trained_hard"):
# #             key = f"blocks.{i}.self_attn.attn"
# #             assert ckpt is not None and key in ckpt, f"checkpoint missing {key}"
# #             w = torch.softmax(ckpt[key].float(), dim=0)
# #             if config_name == "trained_hard":
# #                 if w[1] > args.hard_threshold:
# #                     table[i] = [0.0, 1.0, 0.0]
# #                 elif w[0] > w[2]:
# #                     table[i] = [1.0, 0.0, 0.0]
# #                 else:
# #                     table[i] = [0.0, 0.0, 1.0]
# #             else:
# #                 table[i] = w.tolist()
# #         else:
# #             raise ValueError(f"unknown config: {config_name}")
# #     return table


# # def apply_swp_table(pipe, table):
# #     applied = 0
# #     for name, module in pipe.dit.named_modules():
# #         if name.endswith("self_attn.attn"):
# #             layer_idx = int(name.split(".")[1])
# #             module.swp = table[layer_idx]
# #             module.swapping_enabled = True
# #             module.name = name
# #             applied += 1
# #     assert applied == 30, f"expected 30 swap layers, applied {applied}"


# # configs = [parse_config(c) for c in args.configs]
# # needs_ckpt = any(n in ("trained", "trained_hard") for n, _ in configs)
# # ckpt = torch.load(args.ckpt, map_location="cpu") if needs_ckpt else None

# # # ---------------------------------------------------------------------------
# # # Load pipeline ONCE
# # # ---------------------------------------------------------------------------
# # print("Loading 5B pipeline...")
# # pipe = WanVideoPipeline.from_pretrained(
# #     torch_dtype=torch.bfloat16,
# #     device="cuda",
# #     model_configs=[
# #         ModelConfig(model_id="Wan-AI/Wan2.2-TI2V-5B", origin_file_pattern="models_t5_umt5-xxl-enc-bf16.pth"),
# #         ModelConfig(model_id="Wan-AI/Wan2.2-TI2V-5B", origin_file_pattern="diffusion_pytorch_model*.safetensors"),
# #         ModelConfig(model_id="Wan-AI/Wan2.2-TI2V-5B", origin_file_pattern="Wan2.2_VAE.pth"),
# #     ],
# #     tokenizer_config=ModelConfig(model_id="Wan-AI/Wan2.1-T2V-1.3B", origin_file_pattern="google/umt5-xxl/"),
# # )

# # # ---------------------------------------------------------------------------
# # # Collect work items
# # # ---------------------------------------------------------------------------
# # def first_frame(folder):
# #     frames = sorted(f for f in os.listdir(folder) if f.lower().endswith((".png", ".jpg", ".jpeg")))
# #     return os.path.join(folder, frames[0])


# # if args.seva_root:
# #     work = []
# #     for obj_dir in sorted(glob.glob(os.path.join(args.seva_root, "*", "obj"))):
# #         item_dir = os.path.dirname(obj_dir)
# #         ref_dir = os.path.join(item_dir, "ref")
# #         if os.path.isdir(ref_dir):
# #             work.append((os.path.basename(item_dir), first_frame(ref_dir), first_frame(obj_dir)))
# #     print(f"Batch mode: {len(work)} items x {len(configs)} configs")
# # else:
# #     work = [("single_4", args.ref, args.obj)]


# # def load_image(path):
# #     img = Image.open(path).convert("RGBA")
# #     bg = Image.new("RGBA", img.size, (255, 255, 255, 255))
# #     return Image.alpha_composite(bg, img).convert("RGB").resize((args.width, args.height), Image.BICUBIC)


# # # ---------------------------------------------------------------------------
# # # Generate: outer loop over items (load images once), inner loop over configs
# # # ---------------------------------------------------------------------------
# # extra_kwargs = {"num_inference_steps": args.steps}
# # if args.cfg_scale is not None:
# #     extra_kwargs["cfg_scale"] = args.cfg_scale

# # for item_name, ref_path, obj_path in work:
# #     ref_img = load_image(ref_path)
# #     obj_img = load_image(obj_path)
# #     input_images = [ref_img, obj_img, obj_img]   # conditioning matches training: [ref, OBJECT, obj]

# #     for (cfg_name, swap_range), cfg_spec in zip(configs, args.configs):
# #         run_name = cfg_spec.replace("@", "_").replace("-", "_").replace(".", "")
# #         out_dir = os.path.join(args.output_dir, run_name, item_name)
# #         out_path = os.path.join(out_dir, "vid_mid.mp4")
# #         if os.path.exists(out_path):
# #             print(f"skip (exists): {run_name}/{item_name}")
# #             continue
# #         os.makedirs(out_dir, exist_ok=True)

# #         table = build_swp_table(cfg_name, ckpt)
# #         apply_swp_table(pipe, table)
# #         with open(os.path.join(out_dir, "applied_swp_config.json"), "w") as f:
# #             json.dump({"config": cfg_spec, "swap_range": swap_range,
# #                        "layers": {f"blocks.{i}": table[i] for i in range(30)}}, f, indent=4)

# #         print(f"Generating: {run_name}/{item_name}  (swap_range={swap_range}, steps={args.steps})")
# #         videos = pipe(
# #             prompts=PROMPTS,
# #             negative_prompt=NEGATIVE,
# #             input_images=input_images,
# #             height=args.height,
# #             width=args.width,
# #             num_frames=args.num_frames,
# #             seed=args.seed,
# #             swap_range=swap_range,
# #             **extra_kwargs,
# #         )

# #         save_video(videos[1], out_path, fps=25, quality=5)
# #         if args.save_all_streams:
# #             save_video(videos[0], os.path.join(out_dir, "vid_ref.mp4"), fps=25, quality=5)
# #             save_video(videos[2], os.path.join(out_dir, "vid_obj.mp4"), fps=25, quality=5)
# #         frames_dir = os.path.join(out_dir, "pred")
# #         os.makedirs(frames_dir, exist_ok=True)
# #         for i, frame in enumerate(videos[1]):
# #             frame.save(os.path.join(frames_dir, f"{i:03d}.png"))

# # print("Done.")


# """
# run_wan_infer_v3.py — Wan2.2-TI2V-5B material transfer with the v3 trained
# per-frame swap weights + learned K-scale.

# Usage:
#   # single pair: one object image + one reference material image -> orbit video
#   python wan_5b_swap/run_wan_infer_v3.py --ckpt <swap_v3_step_N.pt> \
#       --ref /path/to/material.png --obj /path/to/object.png

#   # batch over the mvpbr test-output tree
#   python wan_5b_swap/run_wan_infer_v3.py --ckpt <...> --seva_root .../outputs/seva

#   # hard per-frame one-hot gating (SEVA one_hot_frame_threshold analogue)
#   python wan_5b_swap/run_wan_infer_v3.py --ckpt <...> --ref ... --obj ... \
#       --hard --hard_threshold 0.6

# Checkpoint format (saved by train_swp_v3.py):
#   swp_logits:  {layer_name: [N_BINS, 3, F_TOK_train]}
#   k_logits:    {layer_name: [N_BINS]}
#   bin_edges, f_tok, patch_t, train_num_frames

# If --num_frames differs from training, the per-frame weight tables are
# linearly interpolated along the frame axis to the new token frame count
# (frame 0 stays the anchored condition frame).

# REQUIRES the patched diffsynth/models/wan_video_dit.py.
# """

# import argparse
# import glob
# import json
# import os

# import torch
# import torch.nn.functional as F
# from PIL import Image

# from diffsynth.pipelines.wan_video import ModelConfig, WanVideoPipeline
# from diffsynth.utils.data import save_video

# os.environ.setdefault("MODELSCOPE_CACHE", "/data/modelscope")
# os.environ.setdefault("DIFFSYNTH_MODEL_BASE_PATH", "/data/modelscope")

# # ---------------------------------------------------------------------------
# parser = argparse.ArgumentParser()
# parser.add_argument("--ckpt", default=None)
# parser.add_argument("--ref", default=None, help="reference (material) image")
# parser.add_argument("--obj", default=None, help="object image")
# parser.add_argument("--seva_root", default=None, help="batch mode tree <item>_orbit/{obj,ref}")
# parser.add_argument("--output_dir", default="outputs/wan_infer_v3")
# parser.add_argument("--hard", action="store_true", help="per-frame one-hot gating")
# parser.add_argument("--hard_threshold", type=float, default=0.6)
# parser.add_argument("--height", type=int, default=480)     # match training first!
# parser.add_argument("--width", type=int, default=480)
# parser.add_argument("--num_frames", type=int, default=25)  # match training first!
# parser.add_argument("--seed", type=int, default=0)
# parser.add_argument("--swap_range", type=float, nargs=2, default=[0.0, 1.0],
#                     help="timestep fraction window in which swapping is active")
# parser.add_argument("--save_all_streams", action="store_true")
# args = parser.parse_args()
# assert (args.ref and args.obj) or args.seva_root, "give --ref/--obj or --seva_root"

# # --- must match train_swp_v3.py ---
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

# # ---------------------------------------------------------------------------
# # Load checkpoint, resolve per-bin per-frame weights, install on the modules
# # ---------------------------------------------------------------------------
# ckpt = torch.load(args.ckpt, map_location="cpu")
# BIN_EDGES = list(ckpt["bin_edges"])
# N_BINS = len(BIN_EDGES) + 1
# F_TOK_TRAIN = int(ckpt["f_tok"])
# PATCH_T = int(ckpt["patch_t"])

# # token frame count at THIS inference setting
# F_LAT_INFER = (args.num_frames - 1) // 4 + 1
# assert F_LAT_INFER % PATCH_T == 0 or PATCH_T == 1, \
#     f"latent frames {F_LAT_INFER} not divisible by temporal patch {PATCH_T}"
# F_TOK_INFER = F_LAT_INFER // PATCH_T
# print(f"bins: {N_BINS} edges={BIN_EDGES}  F_tok train={F_TOK_TRAIN} infer={F_TOK_INFER}")


# def timestep_to_bin(t_val):
#     b = 0
#     for edge in BIN_EDGES:
#         if t_val >= edge:
#             b += 1
#     return b


# def resolve_weights(logits_3f):
#     """[3, F] logits -> [3, F] weights (soft or hard per-frame one-hot),
#     with the frame-0 condition anchor forced to pure mid."""
#     w = torch.softmax(logits_3f.float(), dim=0)  # [3, F]
#     if args.hard:
#         hard = torch.zeros_like(w)
#         for fi in range(w.shape[1]):
#             if w[1, fi] > args.hard_threshold:
#                 hard[1, fi] = 1.0                       # keep mid
#             elif w[0, fi] > w[2, fi]:
#                 hard[0, fi] = 1.0                       # route to reference
#             else:
#                 hard[2, fi] = 1.0                       # route to object
#         w = hard
#     w[:, 0] = torch.tensor([0.0, 1.0, 0.0])            # condition-frame anchor
#     return w


# def interp_frames(w_3f, f_new):
#     """Linearly resample [3, F_old] -> [3, F_new] along the frame axis.
#     Frame 0 (anchor) is preserved exactly."""
#     if w_3f.shape[1] == f_new:
#         return w_3f
#     body = w_3f[:, 1:].unsqueeze(0)                                     # [1, 3, F_old-1]
#     body = F.interpolate(body, size=f_new - 1, mode="linear", align_corners=True).squeeze(0)
#     body = body / body.sum(dim=0, keepdim=True).clamp(min=1e-6)         # renormalize convexity
#     return torch.cat([w_3f[:, :1], body], dim=1)


# # Precompute per layer: weights[bin] = [3, F_TOK_INFER] tensor, k_scale[bin] = float
# layer_bin_weights, layer_bin_kscale = {}, {}
# applied = 0
# for name, module in pipe.dit.named_modules():
#     if name.endswith("self_attn.attn"):
#         assert name in ckpt["swp_logits"], f"checkpoint missing {name}"
#         logits = ckpt["swp_logits"][name]            # [N_BINS, 3, F_TOK_TRAIN]
#         klog = ckpt["k_logits"][name]                # [N_BINS]
#         layer_bin_weights[name] = [
#             interp_frames(resolve_weights(logits[b]), F_TOK_INFER).to("cuda", torch.bfloat16)
#             for b in range(N_BINS)
#         ]
#         layer_bin_kscale[name] = [torch.sigmoid(klog[b]).item() for b in range(N_BINS)]
#         module.name = name
#         module.swapping_enabled = True
#         module.swp = layer_bin_weights[name][N_BINS - 1]
#         module.k_scale = layer_bin_kscale[name][N_BINS - 1]
#         module.v_scale = 1.0
#         applied += 1
# assert applied == 30, f"expected 30 swap layers, applied {applied}"

# # Per-step bin selection: read the timestep off the DiT forward, update layers.
# CURRENT_T = [1000.0]


# def _dit_pre_hook(dit, args_, kwargs_):
#     t = kwargs_.get("timestep", None)
#     if t is None and len(args_) >= 2:
#         t = args_[1]
#     if t is not None:
#         CURRENT_T[0] = float(t.flatten()[0].item())


# pipe.dit.register_forward_pre_hook(_dit_pre_hook, with_kwargs=True)


# def _layer_pre_hook(module, args_):
#     t = CURRENT_T[0]
#     frac = t / 1000.0
#     if args.swap_range[0] <= frac <= args.swap_range[1]:
#         b = timestep_to_bin(t)
#         module.swp = layer_bin_weights[module.name][b]
#         module.k_scale = layer_bin_kscale[module.name][b]
#         module.swapping_enabled = True
#     else:
#         module.swapping_enabled = False


# for name, module in pipe.dit.named_modules():
#     if name.endswith("self_attn.attn"):
#         module.register_forward_pre_hook(_layer_pre_hook)

# mode = f"hard(thr={args.hard_threshold})" if args.hard else "soft"
# print(f"Applied v3 swap (per-frame + learned k_scale) to {applied} layers "
#       f"({mode}, swap_range={args.swap_range})")

# # ---------------------------------------------------------------------------
# # Work items
# # ---------------------------------------------------------------------------
# def first_frame(folder):
#     frames = sorted(f for f in os.listdir(folder) if f.lower().endswith((".png", ".jpg", ".jpeg")))
#     return os.path.join(folder, frames[0])


# if args.seva_root:
#     work = []
#     for obj_dir in sorted(glob.glob(os.path.join(args.seva_root, "*", "obj"))):
#         item_dir = os.path.dirname(obj_dir)
#         ref_dir = os.path.join(item_dir, "ref")
#         if os.path.isdir(ref_dir):
#             work.append((os.path.basename(item_dir), first_frame(ref_dir), first_frame(obj_dir)))
#     print(f"Batch mode: {len(work)} items")
# else:
#     work = [("single_1", args.ref, args.obj)]


# def load_image(path):
#     img = Image.open(path).convert("RGBA")
#     bg = Image.new("RGBA", img.size, (255, 255, 255, 255))
#     return Image.alpha_composite(bg, img).convert("RGB").resize((args.width, args.height), Image.BICUBIC)


# # ---------------------------------------------------------------------------
# # Generate
# # ---------------------------------------------------------------------------
# for item_name, ref_path, obj_path in work:
#     out_dir = os.path.join(args.output_dir, item_name)
#     out_path = os.path.join(out_dir, "vid_mid.mp4")
#     if os.path.exists(out_path):
#         print(f"skip (exists): {item_name}")
#         continue
#     os.makedirs(out_dir, exist_ok=True)

#     ref_img = load_image(ref_path)
#     obj_img = load_image(obj_path)
#     input_images = [ref_img, obj_img, obj_img]   # conditioning matches training [ref, OBJ, obj]

#     print(f"Generating: {item_name}")
#     videos = pipe(
#         prompts=PROMPTS,
#         negative_prompt=NEGATIVE,
#         input_images=input_images,
#         height=args.height,
#         width=args.width,
#         num_frames=args.num_frames,
#         seed=args.seed,
#         swap_range=tuple(args.swap_range),
#     )

#     save_video(videos[1], out_path, fps=25, quality=5)
#     if args.save_all_streams:
#         save_video(videos[0], os.path.join(out_dir, "vid_ref.mp4"), fps=25, quality=5)
#         save_video(videos[2], os.path.join(out_dir, "vid_obj.mp4"), fps=25, quality=5)
#     frames_dir = os.path.join(out_dir, "pred")
#     os.makedirs(frames_dir, exist_ok=True)
#     for i, frame in enumerate(videos[1]):
#         frame.save(os.path.join(frames_dir, f"{i:03d}.png"))

#     with open(os.path.join(out_dir, "config.json"), "w") as f:
#         json.dump({
#             "ckpt": args.ckpt, "hard": args.hard, "hard_threshold": args.hard_threshold,
#             "swap_range": args.swap_range, "num_frames": args.num_frames,
#             "height": args.height, "width": args.width, "seed": args.seed,
#         }, f, indent=2)

# print("Done.")

# """
# run_wan_infer_v3.py — Wan2.2-TI2V-5B material transfer with the v3 trained
# per-frame swap weights + learned K-scale.

# Usage:
#   # single pair: one object image + one reference material image -> orbit video
#   python wan_5b_swap/run_wan_infer_v3.py --ckpt <swap_v3_step_N.pt> \
#       --ref /path/to/material.png --obj /path/to/object.png

#   # batch over the mvpbr test-output tree
#   python wan_5b_swap/run_wan_infer_v3.py --ckpt <...> --seva_root .../outputs/seva

#   # hard per-frame one-hot gating (SEVA one_hot_frame_threshold analogue)
#   python wan_5b_swap/run_wan_infer_v3.py --ckpt <...> --ref ... --obj ... \
#       --hard --hard_threshold 0.6

# Checkpoint format (saved by train_swp_v3.py):
#   swp_logits:  {layer_name: [N_BINS, 3, F_TOK_train]}
#   k_logits:    {layer_name: [N_BINS]}
#   bin_edges, f_tok, patch_t, train_num_frames

# If --num_frames differs from training, the per-frame weight tables are
# linearly interpolated along the frame axis to the new token frame count
# (frame 0 stays the anchored condition frame).

# REQUIRES the patched diffsynth/models/wan_video_dit.py.
# """

# import argparse
# import glob
# import json
# import os

# import torch
# import torch.nn.functional as F
# from PIL import Image

# from diffsynth.pipelines.wan_video import ModelConfig, WanVideoPipeline
# from diffsynth.utils.data import save_video

# os.environ.setdefault("MODELSCOPE_CACHE", "/data/modelscope")
# os.environ.setdefault("DIFFSYNTH_MODEL_BASE_PATH", "/data/modelscope")

# # ---------------------------------------------------------------------------
# parser = argparse.ArgumentParser()
# parser.add_argument("--ckpt", required=True)
# parser.add_argument("--ref", default=None, help="reference (material) image")
# parser.add_argument("--obj", default=None, help="object image")
# parser.add_argument("--seva_root", default=None, help="batch mode tree <item>_orbit/{obj,ref}")
# parser.add_argument("--output_dir", default="outputs/wan_infer_v3")
# parser.add_argument("--hard", action="store_true", help="per-frame one-hot gating")
# parser.add_argument("--hard_threshold", type=float, default=0.6)
# # parser.add_argument("--ref_boost", type=float, default=1.0,
# #                     help="multiply the learned reference weight by this factor and renormalize "
# #                          "(try 3-6 to amplify a checkpoint that under-transfers material)")
# parser.add_argument("--ref_boost", type=str, default="1",
#     help="single value or per-bin comma list low->high noise, e.g. '6,4,2,1,1'")
# parser.add_argument("--height", type=int, default=480)     # match training first!
# parser.add_argument("--width", type=int, default=480)
# parser.add_argument("--num_frames", type=int, default=25)  # match training first!
# parser.add_argument("--seed", type=int, default=0)
# parser.add_argument("--swap_range", type=float, nargs=2, default=[0.0, 1.0],
#                     help="timestep fraction window in which swapping is active")
# parser.add_argument("--save_all_streams", action="store_true")
# args = parser.parse_args()
# assert (args.ref and args.obj) or args.seva_root, "give --ref/--obj or --seva_root"

# # --- must match train_swp_v3.py ---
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

# # ---------------------------------------------------------------------------
# # Load checkpoint, resolve per-bin per-frame weights, install on the modules
# # ---------------------------------------------------------------------------
# ckpt = torch.load(args.ckpt, map_location="cpu")
# BIN_EDGES = list(ckpt["bin_edges"])
# N_BINS = len(BIN_EDGES) + 1
# F_TOK_TRAIN = int(ckpt["f_tok"])
# PATCH_T = int(ckpt["patch_t"])

# # token frame count at THIS inference setting
# F_LAT_INFER = (args.num_frames - 1) // 4 + 1
# assert F_LAT_INFER % PATCH_T == 0 or PATCH_T == 1, \
#     f"latent frames {F_LAT_INFER} not divisible by temporal patch {PATCH_T}"
# F_TOK_INFER = F_LAT_INFER // PATCH_T
# print(f"bins: {N_BINS} edges={BIN_EDGES}  F_tok train={F_TOK_TRAIN} infer={F_TOK_INFER}")


# def timestep_to_bin(t_val):
#     b = 0
#     for edge in BIN_EDGES:
#         if t_val >= edge:
#             b += 1
#     return b


# boosts = [float(x) for x in args.ref_boost.split(",")]
# if len(boosts) == 1: boosts = boosts * N_BINS

# def resolve_weights(logits_3f, b):
#     w = torch.softmax(logits_3f.float(), dim=0)
#     if boosts[b] != 1.0:
#         w[0] = w[0] * boosts[b]
#         w = w / w.sum(dim=0, keepdim=True).clamp(min=1e-6)
#     if args.hard:
#         hard = torch.zeros_like(w)
#         for fi in range(w.shape[1]):
#             if w[1, fi] > args.hard_threshold:
#                 hard[1, fi] = 1.0                       # keep mid
#             elif w[0, fi] > w[2, fi]:
#                 hard[0, fi] = 1.0                       # route to reference
#             else:
#                 hard[2, fi] = 1.0                       # route to object
#         w = hard
#     w[:, 0] = torch.tensor([0.0, 1.0, 0.0])            # condition-frame anchor
#     return w


# def interp_frames(w_3f, f_new):
#     """Linearly resample [3, F_old] -> [3, F_new] along the frame axis.
#     Frame 0 (anchor) is preserved exactly."""
#     if w_3f.shape[1] == f_new:
#         return w_3f
#     body = w_3f[:, 1:].unsqueeze(0)                                     # [1, 3, F_old-1]
#     body = F.interpolate(body, size=f_new - 1, mode="linear", align_corners=True).squeeze(0)
#     body = body / body.sum(dim=0, keepdim=True).clamp(min=1e-6)         # renormalize convexity
#     return torch.cat([w_3f[:, :1], body], dim=1)


# # Precompute per layer: weights[bin] = [3, F_TOK_INFER] tensor, k_scale[bin] = float
# layer_bin_weights, layer_bin_kscale = {}, {}
# applied = 0
# for name, module in pipe.dit.named_modules():
#     if name.endswith("self_attn.attn"):
#         assert name in ckpt["swp_logits"], f"checkpoint missing {name}"
#         logits = ckpt["swp_logits"][name]            # [N_BINS, 3, F_TOK_TRAIN]
#         klog = ckpt["k_logits"][name]                # [N_BINS]
#         layer_bin_weights[name] = [
#             interp_frames(resolve_weights(logits[b],b), F_TOK_INFER).to("cuda", torch.bfloat16)
#             for b in range(N_BINS)
#         ]
#         layer_bin_kscale[name] = [torch.sigmoid(klog[b]).item() for b in range(N_BINS)]
#         module.name = name
#         module.swapping_enabled = True
#         module.swp = layer_bin_weights[name][N_BINS - 1]
#         module.k_scale = layer_bin_kscale[name][N_BINS - 1]
#         module.v_scale = 1.0
#         applied += 1
# assert applied == 30, f"expected 30 swap layers, applied {applied}"

# # Per-step bin selection: read the timestep off the DiT forward, update layers.
# CURRENT_T = [1000.0]


# def _dit_pre_hook(dit, args_, kwargs_):
#     t = kwargs_.get("timestep", None)
#     if t is None and len(args_) >= 2:
#         t = args_[1]
#     if t is not None:
#         CURRENT_T[0] = float(t.flatten()[0].item())


# pipe.dit.register_forward_pre_hook(_dit_pre_hook, with_kwargs=True)


# def _layer_pre_hook(module, args_):
#     t = CURRENT_T[0]
#     frac = t / 1000.0
#     if args.swap_range[0] <= frac <= args.swap_range[1]:
#         b = timestep_to_bin(t)
#         module.swp = layer_bin_weights[module.name][b]
#         module.k_scale = layer_bin_kscale[module.name][b]
#         module.swapping_enabled = True
#     else:
#         module.swapping_enabled = False


# for name, module in pipe.dit.named_modules():
#     if name.endswith("self_attn.attn"):
#         module.register_forward_pre_hook(_layer_pre_hook)

# mode = f"hard(thr={args.hard_threshold})" if args.hard else "soft"
# print(f"Applied v3 swap (per-frame + learned k_scale) to {applied} layers "
#       f"({mode}, swap_range={args.swap_range})")

# # ---------------------------------------------------------------------------
# # Work items
# # ---------------------------------------------------------------------------
# def first_frame(folder):
#     frames = sorted(f for f in os.listdir(folder) if f.lower().endswith((".png", ".jpg", ".jpeg")))
#     return os.path.join(folder, frames[0])


# if args.seva_root:
#     work = []
#     for obj_dir in sorted(glob.glob(os.path.join(args.seva_root, "*", "obj"))):
#         item_dir = os.path.dirname(obj_dir)
#         ref_dir = os.path.join(item_dir, "ref")
#         if os.path.isdir(ref_dir):
#             work.append((os.path.basename(item_dir), first_frame(ref_dir), first_frame(obj_dir)))
#     print(f"Batch mode: {len(work)} items")
# else:
#     work = [("single__acg_fabric_076", args.ref, args.obj)]


# def load_image(path):
#     img = Image.open(path).convert("RGBA")
#     bg = Image.new("RGBA", img.size, (255, 255, 255, 255))
#     return Image.alpha_composite(bg, img).convert("RGB").resize((args.width, args.height), Image.BICUBIC)


# # ---------------------------------------------------------------------------
# # Generate
# # ---------------------------------------------------------------------------
# for item_name, ref_path, obj_path in work:
#     out_dir = os.path.join(args.output_dir, item_name)
#     out_path = os.path.join(out_dir, "vid_mid.mp4")
#     if os.path.exists(out_path):
#         print(f"skip (exists): {item_name}")
#         continue
#     os.makedirs(out_dir, exist_ok=True)

#     ref_img = load_image(ref_path)
#     obj_img = load_image(obj_path)
#     input_images = [ref_img, obj_img, obj_img]   # conditioning matches training [ref, OBJ, obj]

#     print(f"Generating: {item_name}")
#     videos = pipe(
#         prompts=PROMPTS,
#         negative_prompt=NEGATIVE,
#         input_images=input_images,
#         height=args.height,
#         width=args.width,
#         num_frames=args.num_frames,
#         seed=args.seed,
#         swap_range=tuple(args.swap_range),
#     )

#     save_video(videos[1], out_path, fps=25, quality=5)
#     if args.save_all_streams:
#         save_video(videos[0], os.path.join(out_dir, "vid_ref.mp4"), fps=25, quality=5)
#         save_video(videos[2], os.path.join(out_dir, "vid_obj.mp4"), fps=25, quality=5)
#     frames_dir = os.path.join(out_dir, "pred")
#     os.makedirs(frames_dir, exist_ok=True)
#     for i, frame in enumerate(videos[1]):
#         frame.save(os.path.join(frames_dir, f"{i:03d}.png"))

#     with open(os.path.join(out_dir, "config.json"), "w") as f:
#         json.dump({
#             "ckpt": args.ckpt, "hard": args.hard, "hard_threshold": args.hard_threshold, "ref_boost": args.ref_boost,
#             "swap_range": args.swap_range, "num_frames": args.num_frames,
#             "height": args.height, "width": args.width, "seed": args.seed,
#         }, f, indent=2)

# print("Done.")

# """
# run_wan_infer_v3.py — Wan2.2-TI2V-5B material transfer with the v3 trained
# per-frame swap weights + learned K-scale.

# Usage:
#   # single pair: one object image + one reference material image -> orbit video
#   python wan_5b_swap/run_wan_infer_v3.py --ckpt <swap_v3_step_N.pt> \
#       --ref /path/to/material.png --obj /path/to/object.png

#   # batch over the mvpbr test-output tree
#   python wan_5b_swap/run_wan_infer_v3.py --ckpt <...> --seva_root .../outputs/seva

#   # hard per-frame one-hot gating (SEVA one_hot_frame_threshold analogue)
#   python wan_5b_swap/run_wan_infer_v3.py --ckpt <...> --ref ... --obj ... \
#       --hard --hard_threshold 0.6

# Checkpoint format (saved by train_swp_v3.py):
#   swp_logits:  {layer_name: [N_BINS, 3, F_TOK_train]}
#   k_logits:    {layer_name: [N_BINS]}
#   bin_edges, f_tok, patch_t, train_num_frames

# If --num_frames differs from training, the per-frame weight tables are
# linearly interpolated along the frame axis to the new token frame count
# (frame 0 stays the anchored condition frame).

# REQUIRES the patched diffsynth/models/wan_video_dit.py.
# """

# import argparse
# import glob
# import json
# import os

# import torch
# import torch.nn.functional as F
# from PIL import Image

# from diffsynth.pipelines.wan_video import ModelConfig, WanVideoPipeline
# from diffsynth.utils.data import save_video

# os.environ.setdefault("MODELSCOPE_CACHE", "/data/modelscope")
# os.environ.setdefault("DIFFSYNTH_MODEL_BASE_PATH", "/data/modelscope")

# # ---------------------------------------------------------------------------
# parser = argparse.ArgumentParser()
# parser.add_argument("--ckpt", required=True)
# parser.add_argument("--ref", default=None, help="reference (material) image")
# parser.add_argument("--obj", default=None, help="object image")
# parser.add_argument("--seva_root", default=None, help="batch mode tree <item>_orbit/{obj,ref}")
# parser.add_argument("--output_dir", default="outputs/wan_infer_v3")
# parser.add_argument("--hard", action="store_true", help="per-frame one-hot gating")
# parser.add_argument("--hard_threshold", type=float, default=0.6)
# parser.add_argument("--ref_boost", type=str, default="1",
#                     help="single value or per-bin comma list low->high noise, e.g. '6,3,1,1,1'; "
#                          "multiplies the learned reference weight, then renormalizes")
# parser.add_argument("--sharpen_gamma", type=str, default="1",
#                     help="single value or per-bin comma list; w**gamma renormalized. "
#                          "2-4 pushes weights toward one-hot (texture-purity dial)")
# parser.add_argument("--k_cap", type=str, default="1",
#                     help="single value or per-bin comma list; upper cap on the learned k_scale, "
#                          "e.g. '0.15,0.25,0.3,0.4,0.4' (geometry-preservation dial)")
# parser.add_argument("--height", type=int, default=480)     # match training first!
# parser.add_argument("--width", type=int, default=480)
# parser.add_argument("--num_frames", type=int, default=25)  # match training first!
# parser.add_argument("--seed", type=int, default=0)
# parser.add_argument("--swap_range", type=float, nargs=2, default=[0.0, 1.0],
#                     help="timestep fraction window in which swapping is active")
# parser.add_argument("--save_all_streams", action="store_true")
# parser.add_argument("--obj_frame_idx", type=int, default=2, help="which obj frame to condition on (0-based)")

# args = parser.parse_args()
# assert (args.ref and args.obj) or args.seva_root, "give --ref/--obj or --seva_root"

# # --- must match train_swp_v3.py ---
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

# # ---------------------------------------------------------------------------
# # Load checkpoint, resolve per-bin per-frame weights, install on the modules
# # ---------------------------------------------------------------------------
# ckpt = torch.load(args.ckpt, map_location="cpu")
# BIN_EDGES = list(ckpt["bin_edges"])
# N_BINS = len(BIN_EDGES) + 1
# F_TOK_TRAIN = int(ckpt["f_tok"])


# def per_bin_list(spec, name):
#     vals = [float(x) for x in spec.split(",")]
#     if len(vals) == 1:
#         vals = vals * N_BINS
#     assert len(vals) == N_BINS, f"--{name} needs 1 or {N_BINS} values, got {len(vals)}"
#     return vals


# boosts = per_bin_list(args.ref_boost, "ref_boost")
# gammas = per_bin_list(args.sharpen_gamma, "sharpen_gamma")
# kcaps = per_bin_list(args.k_cap, "k_cap")
# print(f"knobs per bin (low->high noise): boost={boosts} gamma={gammas} k_cap={kcaps}")
# PATCH_T = int(ckpt["patch_t"])

# # token frame count at THIS inference setting
# F_LAT_INFER = (args.num_frames - 1) // 4 + 1
# assert F_LAT_INFER % PATCH_T == 0 or PATCH_T == 1, \
#     f"latent frames {F_LAT_INFER} not divisible by temporal patch {PATCH_T}"
# F_TOK_INFER = F_LAT_INFER // PATCH_T
# print(f"bins: {N_BINS} edges={BIN_EDGES}  F_tok train={F_TOK_TRAIN} infer={F_TOK_INFER}")


# def timestep_to_bin(t_val):
#     b = 0
#     for edge in BIN_EDGES:
#         if t_val >= edge:
#             b += 1
#     return b


# def resolve_weights(logits_3f, b):
#     """[3, F] logits -> [3, F] weights for noise bin b (soft or hard one-hot),
#     with the frame-0 condition anchor forced to pure mid.
#     Order: softmax -> ref_boost -> gamma sharpen -> optional hard -> anchor."""
#     w = torch.softmax(logits_3f.float(), dim=0)  # [3, F]
#     if boosts[b] != 1.0:
#         w[0] = w[0] * boosts[b]
#         w = w / w.sum(dim=0, keepdim=True).clamp(min=1e-6)
#     if gammas[b] != 1.0:
#         w = w ** gammas[b]
#         w = w / w.sum(dim=0, keepdim=True).clamp(min=1e-6)
#     if args.hard:
#         hard = torch.zeros_like(w)
#         for fi in range(w.shape[1]):
#             if w[1, fi] > args.hard_threshold:
#                 hard[1, fi] = 1.0                       # keep mid
#             elif w[0, fi] > w[2, fi]:
#                 hard[0, fi] = 1.0                       # route to reference
#             else:
#                 hard[2, fi] = 1.0                       # route to object
#         w = hard
#     w[:, 0] = torch.tensor([0.0, 1.0, 0.0])            # condition-frame anchor
#     return w


# def interp_frames(w_3f, f_new):
#     """Linearly resample [3, F_old] -> [3, F_new] along the frame axis.
#     Frame 0 (anchor) is preserved exactly."""
#     if w_3f.shape[1] == f_new:
#         return w_3f
#     body = w_3f[:, 1:].unsqueeze(0)                                     # [1, 3, F_old-1]
#     body = F.interpolate(body, size=f_new - 1, mode="linear", align_corners=True).squeeze(0)
#     body = body / body.sum(dim=0, keepdim=True).clamp(min=1e-6)         # renormalize convexity
#     return torch.cat([w_3f[:, :1], body], dim=1)


# # Precompute per layer: weights[bin] = [3, F_TOK_INFER] tensor, k_scale[bin] = float
# layer_bin_weights, layer_bin_kscale = {}, {}
# applied = 0
# for name, module in pipe.dit.named_modules():
#     if name.endswith("self_attn.attn"):
#         assert name in ckpt["swp_logits"], f"checkpoint missing {name}"
#         logits = ckpt["swp_logits"][name]            # [N_BINS, 3, F_TOK_TRAIN]
#         klog = ckpt["k_logits"][name]                # [N_BINS]
#         layer_bin_weights[name] = [
#             interp_frames(resolve_weights(logits[b], b), F_TOK_INFER).to("cuda", torch.bfloat16)
#             for b in range(N_BINS)
#         ]
#         layer_bin_kscale[name] = [min(torch.sigmoid(klog[b]).item(), kcaps[b]) for b in range(N_BINS)]
#         module.name = name
#         module.swapping_enabled = True
#         module.swp = layer_bin_weights[name][N_BINS - 1]
#         module.k_scale = layer_bin_kscale[name][N_BINS - 1]
#         module.v_scale = 1.0
#         applied += 1
# assert applied == 30, f"expected 30 swap layers, applied {applied}"

# # Per-step bin selection: read the timestep off the DiT forward, update layers.
# CURRENT_T = [1000.0]


# def _dit_pre_hook(dit, args_, kwargs_):
#     t = kwargs_.get("timestep", None)
#     if t is None and len(args_) >= 2:
#         t = args_[1]
#     if t is not None:
#         CURRENT_T[0] = float(t.flatten()[0].item())


# pipe.dit.register_forward_pre_hook(_dit_pre_hook, with_kwargs=True)


# def _layer_pre_hook(module, args_):
#     t = CURRENT_T[0]
#     frac = t / 1000.0
#     if args.swap_range[0] <= frac <= args.swap_range[1]:
#         b = timestep_to_bin(t)
#         module.swp = layer_bin_weights[module.name][b]
#         module.k_scale = layer_bin_kscale[module.name][b]
#         module.swapping_enabled = True
#     else:
#         module.swapping_enabled = False


# for name, module in pipe.dit.named_modules():
#     if name.endswith("self_attn.attn"):
#         module.register_forward_pre_hook(_layer_pre_hook)

# mode = f"hard(thr={args.hard_threshold})" if args.hard else "soft"
# print(f"Applied v3 swap (per-frame + learned k_scale) to {applied} layers "
#       f"({mode}, swap_range={args.swap_range})")

# # ---------------------------------------------------------------------------
# # Work items
# # ---------------------------------------------------------------------------
# def first_frame(folder):
#     frames = sorted(f for f in os.listdir(folder) if f.lower().endswith((".png", ".jpg", ".jpeg")))
#     return os.path.join(folder, frames[0])

# def nth_frame(folder, idx):
#     frames = sorted(f for f in os.listdir(folder) if f.lower().endswith((".png", ".jpg", ".jpeg")))
#     assert frames, f"no images in {folder}"
#     i = min(idx, len(frames) - 1)
#     if i != idx:
#         print(f"[warn] {folder} has only {len(frames)} frames, using index {i}")
#     return os.path.join(folder, frames[i])


# if args.seva_root:
#     work = []
#     for obj_dir in sorted(glob.glob(os.path.join(args.seva_root, "*", "obj"))):
#         item_dir = os.path.dirname(obj_dir)
#         ref_dir = os.path.join(item_dir, "ref")
#         if os.path.isdir(ref_dir):
#             work.append((os.path.basename(item_dir), first_frame(ref_dir), nth_frame(obj_dir, args.obj_frame_idx)))
#     print(f"Batch mode: {len(work)} items")
# else:
#     work = [("cgbc_blue_tiles_001", args.ref, args.obj)]


# def load_image(path):
#     img = Image.open(path).convert("RGBA")
#     bg = Image.new("RGBA", img.size, (255, 255, 255, 255))
#     return Image.alpha_composite(bg, img).convert("RGB").resize((args.width, args.height), Image.BICUBIC)


# # ---------------------------------------------------------------------------
# # Generate
# # ---------------------------------------------------------------------------
# for item_name, ref_path, obj_path in work:
#     out_dir = os.path.join(args.output_dir, item_name)
#     out_path = os.path.join(out_dir, "vid_mid.mp4")
#     if os.path.exists(out_path):
#         print(f"skip (exists): {item_name}")
#         continue
#     os.makedirs(out_dir, exist_ok=True)

#     ref_img = load_image(ref_path)
#     obj_img = load_image(obj_path)
#     input_images = [ref_img, obj_img, obj_img]   # conditioning matches training [ref, OBJ, obj]

#     print(f"Generating: {item_name}")
#     videos = pipe(
#         prompts=PROMPTS,
#         negative_prompt=NEGATIVE,
#         input_images=input_images,
#         height=args.height,
#         width=args.width,
#         num_frames=args.num_frames,
#         seed=args.seed,
#         swap_range=tuple(args.swap_range),
#     )

#     save_video(videos[1], out_path, fps=25, quality=5)
#     if args.save_all_streams:
#         save_video(videos[0], os.path.join(out_dir, "vid_ref.mp4"), fps=25, quality=5)
#         save_video(videos[2], os.path.join(out_dir, "vid_obj.mp4"), fps=25, quality=5)
#     frames_dir = os.path.join(out_dir, "pred")
#     os.makedirs(frames_dir, exist_ok=True)
#     for i, frame in enumerate(videos[1]):
#         frame.save(os.path.join(frames_dir, f"{i:03d}.png"))

#     with open(os.path.join(out_dir, "config.json"), "w") as f:
#         json.dump({
#             "ckpt": args.ckpt, "hard": args.hard, "hard_threshold": args.hard_threshold,
#             "ref_boost": args.ref_boost, "sharpen_gamma": args.sharpen_gamma, "k_cap": args.k_cap,
#             "swap_range": args.swap_range, "num_frames": args.num_frames,
#             "height": args.height, "width": args.width, "seed": args.seed,
#         }, f, indent=2)

# print("Done.")


"""
run_wan_infer_v5.py — inference for train_swp_v5.py.

No compensating knobs. Everything that made the old inference script a pile of
hand-tuned overrides (ref_boost, sharpen_gamma, k_cap, layer_k_override,
frame_profile, hf_gain texture-paste, pure_k routing, mid motion scaffold,
neutralize_strength...) existed to paper over a model that had not learned the
task. v5 learned decoupled K/V routing, so inference just:

  1. loads the learned per-(layer,bin,frame) K routing, V routing, and K/V
     scales straight from the checkpoint -- applied verbatim, no boosting,
     sharpening, capping, or per-layer overrides;
  2. pins the obj stream to the real orbit and the mid stream's first frame to
     the SAME neutralized (ref-recolored) anchor used in training -- this is
     reconstruction of the training condition, not a compensating trick;
  3. runs the pipeline.

Material + texture come from the learned V<-ref routing; geometry from the
learned K<-obj routing; rotation from the pinned obj orbit. Nothing is pasted.

  python run_wan_infer_v5.py --ckpt outputs/wan_swap_train_v5/models/swap_v5_step_4000.pt
"""

import argparse
import gc
import json
import os
import random

import numpy as np
import torch
from PIL import Image

from diffsynth.pipelines.wan_video import ModelConfig, WanVideoPipeline
from diffsynth.utils.data import save_video
import diffsynth.pipelines.wan_video as wv

os.environ.setdefault("MODELSCOPE_CACHE", "/data/modelscope")
os.environ.setdefault("DIFFSYNTH_MODEL_BASE_PATH", "/data/modelscope")

DATA_DIR = "/home/keshav/FROMAT/mvpbr-main/outputs/seva"

# Generation settings are fixed to the training regime. They are parameters of
# the trained system, not tuning knobs, so they live here rather than on argparse.
NUM_FRAMES = 25
NUM_INFERENCE_STEPS = 20
HEIGHT = WIDTH = 480
SEED = 25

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

parser = argparse.ArgumentParser()
parser.add_argument("--ckpt", required=True, help="swap_v5_step_*.pt")
parser.add_argument("--data_dir", default=DATA_DIR)
parser.add_argument("--output_dir", default="outputs/material_transfer_v5")
parser.add_argument("--items", nargs="*", default=None,
                    help="item folder name(s) under data_dir; default = all items with obj+ref")
parser.add_argument("--overwrite", action="store_true")
parser.add_argument("--save_all_streams", action="store_true")
args = parser.parse_args()
assert args.ckpt.endswith(".pt"), f"expected a .pt checkpoint, got {args.ckpt}"


# ---------------------------------------------------------------------------
# Image helpers (neutralize == the training anchor transform, verbatim)
# ---------------------------------------------------------------------------
def load_rgb(path, size):
    img = Image.open(path).convert("RGBA")
    bg = Image.new("RGBA", img.size, (255, 255, 255, 255))
    return Image.alpha_composite(bg, img).convert("RGB").resize(size, Image.BICUBIC)


def _fg_mask(arr):
    return arr.mean(2) < 0.9


def neutralize_frame(obj_img, ref_img):
    """obj frame restatisticized to the reference's per-channel mean/std --
    identical to the training anchor transform. This is the conditioning the
    model was trained against; it is NOT a texture paste (mean/std only)."""
    obj = np.asarray(obj_img).astype(np.float32) / 255.0
    ref = np.asarray(ref_img).astype(np.float32) / 255.0
    om, rm = _fg_mask(obj), _fg_mask(ref)
    if om.sum() < 100 or rm.sum() < 100:
        return obj_img
    g = obj.mean(2)[om]
    g_n = (g - g.mean()) / (g.std() + 1e-6)
    out = obj.copy()
    for c in range(3):
        rc = ref[..., c][rm]
        out[..., c][om] = np.clip(g_n * rc.std() + rc.mean(), 0.0, 1.0)
    return Image.fromarray((out * 255).astype(np.uint8))


def list_frames(folder):
    names = sorted(f for f in os.listdir(folder) if f.lower().endswith((".png", ".jpg", ".jpeg")))
    assert names, f"no images in {folder}"
    return [os.path.join(folder, n) for n in names[:21]]


def load_orbit(folder, size, num_frames):
    frames = [load_rgb(p, size) for p in list_frames(folder)]
    while len(frames) < num_frames:
        frames.append(frames[-1])
    return frames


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
assert ckpt.get("version") == 5 and "swp_logits_v" in ckpt, (
    "this checkpoint has no learned V routing -- it was not produced by train_swp_v5.py")
BIN_EDGES = list(ckpt["bin_edges"])
N_BINS = len(BIN_EDGES) + 1
PATCH_T = int(ckpt["patch_t"])
F_TOK_TRAIN = int(ckpt["f_tok"])
print(f"ckpt v5: {N_BINS} bins, edges={BIN_EDGES}, F_tok(train)={F_TOK_TRAIN}")


def timestep_to_bin(t):
    b = 0
    for e in BIN_EDGES:
        if t >= e:
            b += 1
    return b


# ---- pre-resolve learned routing to per-bin tensors, frame-0 anchored -----
# Interpolate the frame axis if inference F_TOK differs from training, then
# hard-anchor frame 0 to pure MID (the fused conditioning frame). No boosting,
# sharpening or capping -- the learned weights are used exactly as trained.
def _softmax_anchor(logits_bin, f_tok):
    import torch.nn.functional as F
    w = torch.softmax(logits_bin.float(), dim=0)          # [3, F_tok_train]
    if w.shape[1] != f_tok:
        body = F.interpolate(w[:, 1:].unsqueeze(0), size=max(f_tok - 1, 1),
                             mode="linear", align_corners=True).squeeze(0)
        body = body / body.sum(0, keepdim=True).clamp(min=1e-6)
        w = torch.cat([w[:, :1], body], dim=1)
    w[:, 0] = torch.tensor([0.0, 1.0, 0.0])               # frame-0 anchor -> mid
    return w.to("cuda", torch.bfloat16)


swap_modules = []
for name, module in pipe.dit.named_modules():
    if name.endswith("self_attn.attn"):
        module.name = name
        module.swapping_enabled = True
        swap_modules.append(module)
assert len(swap_modules) == 30, f"expected 30 swap layers, got {len(swap_modules)}"

RESOLVED = {}   # name -> {bin -> (wk, wv, k_scale, v_scale)}
CURRENT_BIN = [0]


def resolve_ckpt(f_tok):
    RESOLVED.clear()
    for m in swap_modules:
        per_bin = {}
        for b in range(N_BINS):
            wk = _softmax_anchor(ckpt["swp_logits"][m.name][b], f_tok)
            wv = _softmax_anchor(ckpt["swp_logits_v"][m.name][b], f_tok)
            ks = torch.sigmoid(ckpt["k_logits"][m.name][b]).to("cuda", torch.bfloat16)
            vs = torch.sigmoid(ckpt["v_logits"][m.name][b]).to("cuda", torch.bfloat16)
            per_bin[b] = (wk, wv, ks, vs)
        RESOLVED[m.name] = per_bin


def _layer_pre_hook(module, a):
    wk, wv, ks, vs = RESOLVED[module.name][CURRENT_BIN[0]]
    module.swp = wk            # K routing  (obj-biased, learned)
    module.swp_v = wv          # V routing  (ref-biased, learned)  <- texture path
    module.k_scale = ks
    module.v_scale = vs
    module.swapping_enabled = True


for m in swap_modules:
    m.register_forward_pre_hook(_layer_pre_hook)

# ---------------------------------------------------------------------------
# Bin tracking + obj-orbit pin. Patch every DiT entry path (see train/v3 notes):
# a plain forward hook is bypassed when the pipeline calls model_fn_wan_video or
# dit.forward directly, freezing the bin at the top edge.
# ---------------------------------------------------------------------------
PIN = {"lat": None, "noise": None, "fired": 0, "pinned": 0}
_orig_fn = wv.model_fn_wan_video
_orig_fwd = pipe.dit.forward


def _sigma_for(t_val):
    ts = pipe.scheduler.timesteps.to("cpu")
    i = int(torch.argmin((ts - t_val).abs()).item())
    return float(pipe.scheduler.sigmas[i])


def _intercept(latents, t):
    if t is None:
        return
    CURRENT_BIN[0] = timestep_to_bin(float(t.flatten()[0].item()))
    PIN["fired"] += 1
    if latents is None or PIN["lat"] is None or latents.shape[0] <= 2:
        return
    s = _sigma_for(float(t.flatten()[0].item()))
    noised = (1.0 - s) * PIN["lat"] + s * PIN["noise"]        # flow-matching forward
    latents[2:3, :, 1:] = noised[:, :, 1:].to(latents.dtype)   # frame 0 = fused cond
    PIN["pinned"] += 1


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


# ---------------------------------------------------------------------------
# Items
# ---------------------------------------------------------------------------
def discover_items(data_dir):
    out = []
    for obj_dir in sorted(__import__("glob").glob(os.path.join(data_dir, "*", "obj"))):
        item_dir = os.path.dirname(obj_dir)
        if os.path.isdir(os.path.join(item_dir, "ref")):
            out.append(os.path.basename(item_dir))
    return out


items = args.items if args.items else discover_items(args.data_dir)
assert items, f"no items with obj/ + ref/ under {args.data_dir}"
os.makedirs(args.output_dir, exist_ok=True)
print(f"{len(items)} item(s)\n")

f_lat = (NUM_FRAMES - 1) // 4 + 1
F_TOK = f_lat // PATCH_T
resolve_ckpt(F_TOK)

for i, item in enumerate(items):
    item_dir = os.path.join(args.data_dir, item)
    ref_dir, obj_dir = os.path.join(item_dir, "ref"), os.path.join(item_dir, "obj")
    if not (os.path.isdir(ref_dir) and os.path.isdir(obj_dir)):
        print(f"[{i+1}/{len(items)}] skip (no obj/ref): {item}")
        continue

    out_dir = os.path.join(args.output_dir, item)
    pred_dir = os.path.join(out_dir, "pred")
    last_frame = os.path.join(pred_dir, f"{NUM_FRAMES - 2:03d}.png")
    if os.path.exists(last_frame) and not args.overwrite:
        print(f"[{i+1}/{len(items)}] skip (exists): {item}")
        continue
    os.makedirs(pred_dir, exist_ok=True)

    torch.manual_seed(SEED); np.random.seed(SEED)
    torch.cuda.manual_seed(SEED); random.seed(SEED)

    size = (WIDTH, HEIGHT)
    ref_img = load_rgb(list_frames(ref_dir)[0], size)
    obj_img = load_rgb(list_frames(obj_dir)[14], size)
    # mid conditioning == the training anchor: neutralized obj frame 0
    mid_cond = neutralize_frame(obj_img, ref_img)
    mid_cond.save(os.path.join(out_dir, "mid_condition_used.png"))

    # obj orbit pin
    obj_orbit = load_orbit(obj_dir, size, NUM_FRAMES)
    with torch.no_grad():
        z = pipe.vae.encode(pipe.preprocess_video(obj_orbit), device=pipe.device)
    PIN["lat"] = z.to(pipe.torch_dtype)
    torch.manual_seed(SEED)
    PIN["noise"] = torch.randn_like(PIN["lat"])

    print(f"[{i+1}/{len(items)}] {item}")
    fired0, pinned0 = PIN["fired"], PIN["pinned"]
    videos = pipe(
        prompts=PROMPTS,
        negative_prompt=NEGATIVE,
        input_images=[ref_img, mid_cond, obj_img],
        height=HEIGHT,
        width=WIDTH,
        num_frames=NUM_FRAMES,
        num_inference_steps=NUM_INFERENCE_STEPS,
        seed=SEED,
        swap_range=(0.0, 1.0),
    )
    assert PIN["fired"] > fired0, "bin tracker never fired -- inspect how the pipeline reaches the DiT."
    assert PIN["pinned"] > pinned0, "obj-orbit pin never applied."
    print(f"    dit calls={PIN['fired']-fired0}  obj pins={PIN['pinned']-pinned0}")

    mid = videos[1]
    for j, frame in enumerate(mid[1:]):
        frame.save(os.path.join(pred_dir, f"{j:03d}.png"))
    save_video(mid, os.path.join(out_dir, "vid_mid.mp4"), fps=15, quality=5)
    if args.save_all_streams:
        save_video(videos[0], os.path.join(out_dir, "vid_ref.mp4"), fps=15, quality=5)
        save_video(videos[2], os.path.join(out_dir, "vid_obj.mp4"), fps=15, quality=5)

    with open(os.path.join(out_dir, "meta.json"), "w") as f:
        json.dump({"item": item, "ckpt": args.ckpt, "routing": "learned_kv",
                   "num_frames": NUM_FRAMES, "steps": NUM_INFERENCE_STEPS,
                   "dit_calls": PIN["fired"] - fired0, "pins_applied": PIN["pinned"] - pinned0}, f, indent=2)

    del videos, mid
    torch.cuda.empty_cache(); gc.collect()

print("\nDone. Material + texture come from learned V<-ref routing; geometry from "
      "learned K<-obj routing; rotation from the pinned obj orbit. No paste, no boosts.")