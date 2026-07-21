# """
# train_wan_swap.py — learn the per-layer attention-swap weights for Wan2.2-TI2V-5B.

# This is the Wan analogue of mvpbr/train.py:
#   * the base model (DiT, VAE, text encoder) is completely FROZEN
#   * the only trainable parameters are 3 logits per self-attention layer
#     (ref / mid / obj mixing weights, softmax-normalized), ~90 numbers total
#   * three streams are denoised jointly:  [reference | mid | object]
#   * the flow-matching loss is computed on the MID stream only, against the
#     ground-truth "object rendered with the reference material" video

# Place this file in the DiffSynth-Studio repo root and run:  python train_wan_swap.py

# PREREQUISITE (one small edit to diffsynth/models/wan_video_dit.py):
#   swap_attention() currently does `ref_w, mid_w, obj_w = swp`, which already
#   works with a 3-element tensor, so gradients flow. Nothing to change there.
#   Just make sure the mixing line is NOT wrapped in torch.no_grad anywhere.

# DATA LAYOUT expected (mvpbr test-output style):
#   SEVA_ROOT/
#     <item_name>_orbit/
#       ref/  <21 images>   # material reference orbit
#       obj/  <21 images>   # plain object orbit
#       pred/ ...           # ignored
#   TARGET_ROOT/
#     <item_name>/          # same name WITHOUT the "_orbit" suffix
#       000.png ... 020.png # GT: object rendered WITH the reference material
# Items are matched between the two trees by name after stripping a trailing
# "_orbit". Frames are read as the first 21 image files in sorted order, so
# exact filenames don't matter as long as sorting gives frame order.
# """

# import glob
# import json
# import os
# import random

# import torch
# import torch.nn.functional as F
# from PIL import Image
# from tqdm import tqdm

# from diffsynth.pipelines.wan_video import (
#     ModelConfig,
#     WanVideoPipeline,
#     WanVideoUnit_PromptEmbedder,
#     model_fn_wan_video,
# )

# # --------------------------------------------------------------------------
# # Config
# # --------------------------------------------------------------------------
# SEVA_ROOT = "/home/keshav/FROMAT/mvpbr-main/outputs/seva"       # <item>_orbit/{obj,ref}
# TARGET_ROOT = "/home/keshav/FROMAT/mvpbr-main/outputs/targets"  # <item>/000..020.png
# OUTPUT_DIR = "outputs/wan_swap_train"

# HEIGHT = WIDTH = 480          # start small; go 704 only if VRAM allows
# NUM_FRAMES = 25               # must be 4k+1; 21 orbit frames padded to 25
# NUM_TRAIN_STEPS = 500
# LR = 1e-2                     # tiny param count -> relatively high LR (mvpbr uses similar)
# SAVE_EVERY = 100
# SEED = 0
# SWP_INIT = [-1.0, 1.0, -1.0]  # "mid" init: start with (almost) no swapping
# LATENT_CACHE = os.path.join(OUTPUT_DIR, "latent_cache")

# PROMPTS = {
#     "ref": "A full 360 degree orbital camera rotating to the right around a sphere made of a material. "
#            "Photorealistic, 3D rendering, cinematic studio lighting.",
#     "mid": "A full 360 degree orbital camera rotating to the right around an object. "
#            "Photorealistic, 3D rendering, high glossy reflection, cinematic studio lighting.",
#     "obj": "A full 360 degree orbital camera rotating to the right around an object. "
#            "Photorealistic, 3D rendering, cinematic studio lighting.",
# }

# torch.manual_seed(SEED)
# random.seed(SEED)
# os.makedirs(os.path.join(OUTPUT_DIR, "models"), exist_ok=True)
# os.makedirs(LATENT_CACHE, exist_ok=True)

# # --------------------------------------------------------------------------
# # Load pipeline (same as run_wan_5b.py)
# # --------------------------------------------------------------------------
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
# pipe.scheduler.set_timesteps(1000, training=True)  # FlowMatch training schedule

# # --------------------------------------------------------------------------
# # Freeze everything, make swap logits the only trainable params
# # --------------------------------------------------------------------------
# pipe.dit.requires_grad_(False)
# pipe.vae.requires_grad_(False)
# pipe.text_encoder.requires_grad_(False)
# pipe.dit.eval()

# swap_modules = []
# for name, module in pipe.dit.named_modules():
#     if name.endswith("self_attn.attn"):        # ← the inner AttentionModule
#         module.name = name
#         module.swp_logits = torch.nn.Parameter(
#             torch.tensor(SWP_INIT, dtype=torch.float32, device="cuda")
#         )
#         module.swapping_enabled = True
#         swap_modules.append(module)

# assert len(swap_modules) == 30, f"expected 30 swap layers, got {len(swap_modules)}"

# # Before each attention forward, refresh .swp from the (learnable) logits so
# # swap_attention() mixes with differentiable weights.
# def _refresh_swp(module, args):
#     module.swp = torch.softmax(module.swp_logits, dim=0).to(torch.bfloat16)

# for m in swap_modules:
#     m.register_forward_pre_hook(_refresh_swp)

# trainable = [m.swp_logits for m in swap_modules]
# print(f"Trainable swap layers: {len(trainable)}  (total params: {3 * len(trainable)})")
# optimizer = torch.optim.AdamW(trainable, lr=LR)

# prompt_embedder = WanVideoUnit_PromptEmbedder()
# with torch.no_grad():
#     context = torch.cat(
#         [prompt_embedder.encode_prompt(pipe, PROMPTS[s]) for s in ["ref", "mid", "obj"]]
#     )  # [3, seq, dim]

# # --------------------------------------------------------------------------
# # Data: load 21-frame orbits, encode with the VAE once, cache latents
# # --------------------------------------------------------------------------
# def list_frames(folder):
#     names = sorted(f for f in os.listdir(folder) if f.lower().endswith((".png", ".jpg", ".jpeg")))
#     assert len(names) >= 21, f"expected 21 frames in {folder}, found {len(names)}"
#     return [os.path.join(folder, n) for n in names[:21]]


# def load_orbit(folder):
#     frames = []
#     for path in list_frames(folder):
#         f = Image.open(path).convert("RGBA")
#         bg = Image.new("RGBA", f.size, (255, 255, 255, 255))
#         f = Image.alpha_composite(bg, f).convert("RGB").resize((WIDTH, HEIGHT), Image.BICUBIC)
#         frames.append(f)
#     while len(frames) < NUM_FRAMES:
#         frames.append(frames[-1])
#     return frames


# @torch.no_grad()
# def encode_item(item_name):
#     """Returns clean latents [3, C, T, H, W] (ref, gt, obj) + first-frame latents [3, C, 1, H, W]."""
#     cache_file = os.path.join(LATENT_CACHE, f"{item_name[:80]}_{HEIGHT}x{WIDTH}_{NUM_FRAMES}.pt")
#     if os.path.exists(cache_file):
#         d = torch.load(cache_file, map_location="cuda")
#         return d["latents"], d["first"]
#     stream_dirs = {
#         "ref": os.path.join(seva_items[item_name], "ref"),
#         "mid_gt": target_items[item_name],   # GT frames sit directly here
#         "obj": os.path.join(seva_items[item_name], "obj"),
#     }
#     lat, first = [], []
#     for stream in ["ref", "mid_gt", "obj"]:
#         frames = load_orbit(stream_dirs[stream])
#         video = pipe.preprocess_video(frames)
#         z = pipe.vae.encode(video, device=pipe.device).to(dtype=pipe.torch_dtype, device=pipe.device)
#         lat.append(z)
#         # first-frame conditioning image, encoded exactly like ImageEmbedderFused:
#         # mid stream is conditioned on the OBJECT's first frame (that's the
#         # deployment setting: at inference you only have the plain object).
#         cond_frame = frames[0] if stream != "mid_gt" else load_orbit(stream_dirs["obj"])[0]
#         img = pipe.preprocess_image(cond_frame).transpose(0, 1)
#         zf = pipe.vae.encode([img], device=pipe.device).to(dtype=pipe.torch_dtype, device=pipe.device)
#         first.append(zf)
#     latents = torch.cat(lat)   # [3, C, T, H, W]
#     first = torch.cat(first)   # [3, C, 1, H, W]
#     torch.save({"latents": latents.cpu(), "first": first.cpu()}, cache_file)
#     return latents.cuda(), first.cuda()


# def item_key(name):
#     """seva folders end in '_orbit', target folders don't — match on the common stem."""
#     return name[: -len("_orbit")] if name.endswith("_orbit") else name


# seva_items = {}
# for obj_dir in glob.glob(os.path.join(SEVA_ROOT, "*", "obj")):
#     item_dir = os.path.dirname(obj_dir)
#     if os.path.isdir(os.path.join(item_dir, "ref")):
#         seva_items[item_key(os.path.basename(item_dir))] = item_dir

# target_items = {
#     os.path.basename(d): d for d in glob.glob(os.path.join(TARGET_ROOT, "*")) if os.path.isdir(d)
# }

# items = sorted(set(seva_items) & set(target_items))
# print(f"seva items: {len(seva_items)}, target items: {len(target_items)}, matched: {len(items)}")
# assert items, (
#     f"No overlapping item names between {SEVA_ROOT} and {TARGET_ROOT}. "
#     f"Example seva keys: {list(seva_items)[:2]}  target keys: {list(target_items)[:2]}"
# )

# # --------------------------------------------------------------------------
# # Training loop (mirrors diffsynth.diffusion.loss.FlowMatchSFTLoss)
# # --------------------------------------------------------------------------
# pbar = tqdm(range(NUM_TRAIN_STEPS), desc="Training swap params")
# for global_step in pbar:
#     item = items[global_step % len(items)]
#     clean_latents, first_frame_latents = encode_item(item)

#     # # sample noise level (same timestep for all three streams)
#     # timestep_id = torch.randint(0, len(pipe.scheduler.timesteps), (1,))
#     # timestep = pipe.scheduler.timesteps[timestep_id].to(dtype=pipe.torch_dtype, device=pipe.device)

#     NOISE_MIN_T = 400   # only train on timesteps >= 400 (0=clean, 1000=pure noise)

#     # inside the loop:
#     while True:
#         timestep_id = torch.randint(0, len(pipe.scheduler.timesteps), (1,))
#         timestep = pipe.scheduler.timesteps[timestep_id]
#         if timestep.item() >= NOISE_MIN_T:
#             break
#     timestep = timestep.to(dtype=pipe.torch_dtype, device=pipe.device)


#     noise = torch.randn_like(clean_latents)
#     noisy = pipe.scheduler.add_noise(clean_latents, noise, timestep)
#     target = pipe.scheduler.training_target(clean_latents, noise, timestep)

#     # TI2V-5B fused image conditioning: clean first frame injected into latents
#     noisy[:, :, 0:1] = first_frame_latents

#     noise_pred = model_fn_wan_video(
#         dit=pipe.dit,
#         latents=noisy,
#         timestep=timestep,
#         context=context,
#         fuse_vae_embedding_in_latents=True,
#         use_gradient_checkpointing=True,   # essential: full backward through 5B DiT
#     )

#     # loss on the MID stream only; skip the fused (clean) first latent frame
#     loss = F.mse_loss(noise_pred[1:2, :, 1:].float(), target[1:2, :, 1:].float())
#     loss = loss * pipe.scheduler.training_weight(timestep)

#     optimizer.zero_grad(set_to_none=True)
#     loss.backward()
#     optimizer.step()

#     pbar.set_postfix(loss=f"{loss.item():.4f}", item=item[:24])

#     if (global_step + 1) % SAVE_EVERY == 0 or global_step + 1 == NUM_TRAIN_STEPS:
#         ckpt = {m.name: m.swp_logits.detach().cpu() for m in swap_modules}
#         # path = os.path.join(OUTPUT_DIR, "models", f"swap_logits_step_{global_step + 1}.pt")
#         # torch.save(ckpt, path)
#         path = os.path.join(OUTPUT_DIR, "models_1", f"swap_logits_step_{global_step + 1}.pt")
#         torch.save(ckpt, path)
#         # also dump the resolved (softmaxed) weights as JSON, directly usable
#         # as swp_config in run_wan_5b_specific.py
#         resolved = {m.name: torch.softmax(m.swp_logits.detach(), 0).cpu().tolist() for m in swap_modules}
#         with open(path.replace(".pt", ".json"), "w") as f:
#             json.dump(resolved, f, indent=4)
#         print(f"\nSaved {path}")

# print("Done.")

# # --------------------------------------------------------------------------
# # Using the trained weights at inference (add to run_wan_5b_specific.py):
# #
# #   ckpt = torch.load("outputs/wan_swap_train/models/swap_logits_step_500.pt")
# #   for name, module in pipe.dit.named_modules():
# #       if name.endswith("self_attn"):
# #           w = torch.softmax(ckpt[name].float(), dim=0)
# #           # soft weights:
# #           module.swp = w.tolist()
# #           # or mvpbr-style hard one-hot with a 0.75 confidence threshold:
# #           # module.swp = [0,1,0] if w[1] > 0.75 else \
# #           #              ([1,0,0] if w[0] > w[2] else [0,0,1])
# #           module.swapping_enabled = True
# # --------------------------------------------------------------------------

# """
# train_wan_swap.py  (v2 — faithful port of the mvpbr training recipe to Wan2.2-TI2V-5B)

# What changed vs v1, and why (each item mirrors mvpbr/train.py + pipelines/seva.py:train_step
# + conf/seva_train.yaml):

#   1. RESTRICTED NOISE RANGE   mvpbr: sigmas_id_range=[0,700] (high-noise 70% only).
#      At low noise the GT leaks through the mid stream's noisy input, so uniform
#      sampling teaches "never swap".              -> TIMESTEP_ID_RANGE
#   2. HIGH LEARNING RATE       mvpbr: base_lr=1.0, LinearLR warmup over 5 optimizer
#      steps, AdamW(wd=0.001), grad-clip 1.0.      -> LR / WARMUP_STEPS
#   3. GRADIENT ACCUMULATION    mvpbr: 20.         -> GRAD_ACCUM
#   4. COMPOSITE LOSS           mvpbr: 5.0*eps-MSE + 1.0*latent-LPIPS(x0_pred, x0).
#      Wan latents are 48-ch so latent-LPIPS doesn't apply; we use a weighted
#      x0-space MSE as the appearance term instead. -> LOSS_EPS_W / LOSS_X0_W
#   5. OBJECT REGULARIZER       mvpbr: hinge penalty when a layer's object weight
#      exceeds its reference weight (weight 2e-4). Prevents the collapse where
#      hard gating always picks the object.        -> OBJ_REG_W / OBJ_REG_MAX

# Data layout (mvpbr test-output style; items matched by stripping "_orbit"):
#   SEVA_ROOT/<item>_orbit/{ref,obj}/<21 images>
#   TARGET_ROOT/<item>/000.png ... 020.png       (GT: object WITH the material)
# """

# import glob
# import json
# import os
# import random

# import torch
# import torch.nn.functional as F
# from PIL import Image
# from tqdm import tqdm

# from diffsynth.pipelines.wan_video import (
#     ModelConfig,
#     WanVideoPipeline,
#     WanVideoUnit_PromptEmbedder,
#     model_fn_wan_video,
# )

# # --------------------------------------------------------------------------
# # Config
# # --------------------------------------------------------------------------
# SEVA_ROOT = "/home/keshav/FROMAT/mvpbr-main/outputs/seva"       # <item>_orbit/{obj,ref}
# TARGET_ROOT = "/home/keshav/FROMAT/mvpbr-main/outputs/targets"  # <item>/000..020.png
# OUTPUT_DIR = "outputs/wan_swap_train_v2"
# LATENT_CACHE = os.path.join(OUTPUT_DIR, "latent_cache")

# HEIGHT = WIDTH = 480
# NUM_FRAMES = 25                    # 21 orbit frames padded to 4k+1

# # ---- training recipe (mvpbr-equivalent values) ----
# NUM_TRAIN_STEPS = 2000             # micro-steps; optimizer updates = this / GRAD_ACCUM
# GRAD_ACCUM = 10                    # mvpbr: 20
# LR = 0.5                           # mvpbr: 1.0 (start at 0.5 for Wan; raise if weights move too slowly)
# WARMUP_UPDATES = 5                 # linear warmup over first N optimizer updates (mvpbr: 5)
# WEIGHT_DECAY = 0.001
# GRAD_CLIP = 1.0
# TIMESTEP_ID_RANGE = (0, 700)       # indices into the DESCENDING 1000-step schedule:
#                                    # 0 = highest noise; (0,700) = high-noise 70% (mvpbr sigmas_id_range)
# LOSS_EPS_W = 5.0                   # mvpbr: loss_eps_weight = 5.0
# LOSS_X0_W = 1.0                    # appearance term (stand-in for mvpbr's latent-LPIPS, weight 1.0)
# OBJ_REG_W = 0.01                   # hinge: penalize logit_obj > logit_ref + OBJ_REG_MAX
# OBJ_REG_MAX = 0.0                  # mvpbr: object_regularization_max = 0
# SWP_INIT = [-1.0, 1.0, -1.0]       # "mid" init (mvpbr: param_initialization="mid")
# SAVE_EVERY = 200                   # micro-steps
# SEED = 123

# PROMPTS = {
#     "ref": "A full 360 degree orbital camera rotating to the right around a sphere made of a material. "
#            "Photorealistic, 3D rendering, cinematic studio lighting.",
#     "mid": "A full 360 degree orbital camera rotating to the right around an object. "
#            "Photorealistic, 3D rendering, high glossy reflection, cinematic studio lighting.",
#     "obj": "A full 360 degree orbital camera rotating to the right around an object. "
#            "Photorealistic, 3D rendering, cinematic studio lighting.",
# }

# torch.manual_seed(SEED)
# random.seed(SEED)
# os.makedirs(os.path.join(OUTPUT_DIR, "models"), exist_ok=True)
# os.makedirs(LATENT_CACHE, exist_ok=True)

# # --------------------------------------------------------------------------
# # Pipeline
# # --------------------------------------------------------------------------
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
# pipe.scheduler.set_timesteps(1000, training=True)   # descending: timesteps[0] ~ 1000 (pure noise)

# # --------------------------------------------------------------------------
# # Trainable swap logits on the INNER AttentionModule (blocks.N.self_attn.attn)
# # --------------------------------------------------------------------------
# pipe.dit.requires_grad_(False)
# pipe.vae.requires_grad_(False)
# pipe.text_encoder.requires_grad_(False)
# pipe.dit.eval()

# swap_modules = []
# for name, module in pipe.dit.named_modules():
#     if name.endswith("self_attn.attn"):
#         module.name = name
#         module.swp_logits = torch.nn.Parameter(torch.tensor(SWP_INIT, dtype=torch.float32, device="cuda"))
#         module.swapping_enabled = True
#         swap_modules.append(module)
# assert len(swap_modules) == 30, f"expected 30 swap layers, got {len(swap_modules)}"


# def _refresh_swp(module, args):
#     module.swp = torch.softmax(module.swp_logits, dim=0).to(torch.bfloat16)


# for m in swap_modules:
#     m.register_forward_pre_hook(_refresh_swp)

# trainable = [m.swp_logits for m in swap_modules]
# print(f"Trainable swap layers: {len(trainable)}  (total params: {3 * len(trainable)})")

# optimizer = torch.optim.AdamW(trainable, lr=LR, betas=(0.9, 0.999), weight_decay=WEIGHT_DECAY, eps=1e-8)
# lr_scheduler = torch.optim.lr_scheduler.SequentialLR(
#     optimizer,
#     schedulers=[
#         torch.optim.lr_scheduler.LinearLR(optimizer, start_factor=0.001, end_factor=1.0, total_iters=WARMUP_UPDATES),
#         torch.optim.lr_scheduler.ConstantLR(optimizer, factor=1.0, total_iters=10**9),
#     ],
#     milestones=[WARMUP_UPDATES],
# )

# prompt_embedder = WanVideoUnit_PromptEmbedder()
# with torch.no_grad():
#     context = torch.cat([prompt_embedder.encode_prompt(pipe, PROMPTS[s]) for s in ["ref", "mid", "obj"]])

# # --------------------------------------------------------------------------
# # Data
# # --------------------------------------------------------------------------
# def item_key(name):
#     return name[: -len("_orbit")] if name.endswith("_orbit") else name


# seva_items = {}
# for obj_dir in glob.glob(os.path.join(SEVA_ROOT, "*", "obj")):
#     item_dir = os.path.dirname(obj_dir)
#     if os.path.isdir(os.path.join(item_dir, "ref")):
#         seva_items[item_key(os.path.basename(item_dir))] = item_dir

# target_items = {os.path.basename(d): d for d in glob.glob(os.path.join(TARGET_ROOT, "*")) if os.path.isdir(d)}

# items = sorted(set(seva_items) & set(target_items))
# print(f"seva items: {len(seva_items)}, target items: {len(target_items)}, matched: {len(items)}")
# assert items, (
#     f"No overlapping item names. Example seva keys: {list(seva_items)[:2]}  target keys: {list(target_items)[:2]}"
# )


# def list_frames(folder):
#     names = sorted(f for f in os.listdir(folder) if f.lower().endswith((".png", ".jpg", ".jpeg")))
#     assert len(names) >= 21, f"expected 21 frames in {folder}, found {len(names)}"
#     return [os.path.join(folder, n) for n in names[:21]]


# def load_orbit(folder):
#     frames = []
#     for path in list_frames(folder):
#         f = Image.open(path).convert("RGBA")
#         bg = Image.new("RGBA", f.size, (255, 255, 255, 255))
#         frames.append(Image.alpha_composite(bg, f).convert("RGB").resize((WIDTH, HEIGHT), Image.BICUBIC))
#     while len(frames) < NUM_FRAMES:
#         frames.append(frames[-1])
#     return frames


# @torch.no_grad()
# def encode_item(item_name):
#     """clean latents [3, C, T, H, W] (ref, GT, obj) + first-frame latents [3, C, 1, H, W]"""
#     cache_file = os.path.join(LATENT_CACHE, f"{item_name[:80]}_{HEIGHT}x{WIDTH}_{NUM_FRAMES}.pt")
#     if os.path.exists(cache_file):
#         d = torch.load(cache_file, map_location="cuda")
#         return d["latents"], d["first"]
#     stream_dirs = {
#         "ref": os.path.join(seva_items[item_name], "ref"),
#         "mid_gt": target_items[item_name],
#         "obj": os.path.join(seva_items[item_name], "obj"),
#     }
#     lat, first = [], []
#     for stream in ["ref", "mid_gt", "obj"]:
#         frames = load_orbit(stream_dirs[stream])
#         video = pipe.preprocess_video(frames)
#         z = pipe.vae.encode(video, device=pipe.device).to(dtype=pipe.torch_dtype, device=pipe.device)
#         lat.append(z)
#         # per-stream conditioning frame; mid is conditioned on the OBJECT's first
#         # frame (matches inference, where only the plain object is available)
#         cond_frame = frames[0] if stream != "mid_gt" else load_orbit(stream_dirs["obj"])[0]
#         img = pipe.preprocess_image(cond_frame).transpose(0, 1)
#         zf = pipe.vae.encode([img], device=pipe.device).to(dtype=pipe.torch_dtype, device=pipe.device)
#         first.append(zf)
#     latents, first = torch.cat(lat), torch.cat(first)
#     torch.save({"latents": latents.cpu(), "first": first.cpu()}, cache_file)
#     return latents.cuda(), first.cuda()


# # --------------------------------------------------------------------------
# # Training loop  (mvpbr recipe: restricted sigmas, eps+appearance loss,
# #                 object regularizer, grad accumulation, warmup, clipping)
# # --------------------------------------------------------------------------
# optimizer.zero_grad(set_to_none=True)
# acc = {"loss": 0.0, "eps": 0.0, "x0": 0.0, "reg": 0.0}
# pbar = tqdm(range(NUM_TRAIN_STEPS), desc="Training swap params")

# for global_step in pbar:
#     item = items[global_step % len(items)]
#     clean_latents, first_frame_latents = encode_item(item)

#     # ---- high-noise-only timestep sampling (mvpbr sigmas_id_range) ----
#     timestep_id = torch.randint(TIMESTEP_ID_RANGE[0], TIMESTEP_ID_RANGE[1], (1,))
#     timestep = pipe.scheduler.timesteps[timestep_id].to(dtype=pipe.torch_dtype, device=pipe.device)
#     sigma = pipe.scheduler.sigmas[timestep_id].item()          # x_t = (1-s)x0 + s*noise

#     noise = torch.randn_like(clean_latents)
#     noisy = pipe.scheduler.add_noise(clean_latents, noise, timestep)
#     target_v = pipe.scheduler.training_target(clean_latents, noise, timestep)   # v = noise - x0

#     # TI2V fused first-frame conditioning (clean, per stream: [ref, obj, obj])
#     noisy[:, :, 0:1] = first_frame_latents

#     v_pred = model_fn_wan_video(
#         dit=pipe.dit,
#         latents=noisy,
#         timestep=timestep,
#         context=context,
#         fuse_vae_embedding_in_latents=True,
#         use_gradient_checkpointing=True,
#     )

#     # ---- losses on the MID stream, fused frame 0 excluded ----
#     v_pred_mid = v_pred[1:2, :, 1:].float()
#     v_tgt_mid = target_v[1:2, :, 1:].float()
#     loss_eps = F.mse_loss(v_pred_mid, v_tgt_mid)

#     # appearance term: x0 recovered from the velocity prediction
#     #   x0_pred = x_t - s * v_pred      (flow matching)
#     x0_pred_mid = (noisy[1:2, :, 1:].float() - sigma * v_pred_mid)
#     x0_mid = clean_latents[1:2, :, 1:].float()
#     loss_x0 = ((1.0 - sigma) ** 2) * F.mse_loss(x0_pred_mid, x0_mid)   # downweight very high noise

#     # object regularizer: penalize logit_obj exceeding logit_ref (mvpbr hinge)
#     loss_reg = sum(
#         torch.clamp(m.swp_logits[2] - m.swp_logits[0] - OBJ_REG_MAX, min=0.0) for m in swap_modules
#     ) / len(swap_modules)

#     loss = LOSS_EPS_W * loss_eps + LOSS_X0_W * loss_x0 + OBJ_REG_W * loss_reg
#     (loss / GRAD_ACCUM).backward()

#     acc["loss"] += loss.item() / GRAD_ACCUM
#     acc["eps"] += loss_eps.item() / GRAD_ACCUM
#     acc["x0"] += loss_x0.item() / GRAD_ACCUM
#     acc["reg"] += loss_reg.item() / GRAD_ACCUM

#     if (global_step + 1) % GRAD_ACCUM == 0:
#         torch.nn.utils.clip_grad_norm_(trainable, GRAD_CLIP)
#         optimizer.step()
#         lr_scheduler.step()
#         optimizer.zero_grad(set_to_none=True)
#         pbar.set_postfix(loss=f"{acc['loss']:.4f}", eps=f"{acc['eps']:.4f}",
#                          x0=f"{acc['x0']:.4f}", lr=f"{lr_scheduler.get_last_lr()[0]:.3f}")
#         acc = {k: 0.0 for k in acc}

#     if (global_step + 1) % SAVE_EVERY == 0 or global_step + 1 == NUM_TRAIN_STEPS:
#         ckpt = {m.name: m.swp_logits.detach().cpu() for m in swap_modules}
#         path = os.path.join(OUTPUT_DIR, "models", f"swap_logits_step_{global_step + 1}.pt")
#         torch.save(ckpt, path)
#         resolved = {m.name: [round(x, 4) for x in torch.softmax(m.swp_logits.detach(), 0).cpu().tolist()]
#                     for m in swap_modules}
#         with open(path.replace(".pt", ".json"), "w") as f:
#             json.dump(resolved, f, indent=4)
#         print(f"\nSaved {path}")

# print("Done. Evaluate with run_wan_trained.py:")
# print(f"  python run_wan_trained.py --ckpt {OUTPUT_DIR}/models/swap_logits_step_{NUM_TRAIN_STEPS}.pt "
#       f"--configs trained trained_hard --ref ... --obj ...")
# print("At inference, pair with a matching high-noise swap window, e.g. --configs trained@0.3-1.0")


# """
# train_wan_swap.py  (v2 — faithful port of the mvpbr training recipe to Wan2.2-TI2V-5B)

# What changed vs v1, and why (each item mirrors mvpbr/train.py + pipelines/seva.py:train_step
# + conf/seva_train.yaml):

#   1. RESTRICTED NOISE RANGE   mvpbr: sigmas_id_range=[0,700] (high-noise 70% only).
#      At low noise the GT leaks through the mid stream's noisy input, so uniform
#      sampling teaches "never swap".              -> TIMESTEP_ID_RANGE
#   2. HIGH LEARNING RATE       mvpbr: base_lr=1.0, LinearLR warmup over 5 optimizer
#      steps, AdamW(wd=0.001), grad-clip 1.0.      -> LR / WARMUP_STEPS
#   3. GRADIENT ACCUMULATION    mvpbr: 20.         -> GRAD_ACCUM
#   4. COMPOSITE LOSS           mvpbr: 5.0*eps-MSE + 1.0*latent-LPIPS(x0_pred, x0).
#      Wan latents are 48-ch so latent-LPIPS doesn't apply; we use a weighted
#      x0-space MSE as the appearance term instead. -> LOSS_EPS_W / LOSS_X0_W
#   5. OBJECT REGULARIZER       mvpbr: hinge penalty when a layer's object weight
#      exceeds its reference weight (weight 2e-4). Prevents the collapse where
#      hard gating always picks the object.        -> OBJ_REG_W / OBJ_REG_MAX

# Data layout (mvpbr test-output style; items matched by stripping "_orbit"):
#   SEVA_ROOT/<item>_orbit/{ref,obj}/<21 images>
#   TARGET_ROOT/<item>/000.png ... 020.png       (GT: object WITH the material)
# """

# import glob
# import json
# import os
# import random

# import torch
# import torch.nn.functional as F
# from PIL import Image
# from tqdm import tqdm

# from diffsynth.pipelines.wan_video import (
#     ModelConfig,
#     WanVideoPipeline,
#     WanVideoUnit_PromptEmbedder,
#     model_fn_wan_video,
# )

# # --------------------------------------------------------------------------
# # Config
# # --------------------------------------------------------------------------
# SEVA_ROOT = "/home/keshav/FROMAT/mvpbr-main/outputs/seva"       # <item>_orbit/{obj,ref}
# TARGET_ROOT = "/home/keshav/FROMAT/mvpbr-main/outputs/targets"  # <item>/000..020.png
# OUTPUT_DIR = "outputs/wan_swap_train_v2"
# LATENT_CACHE = os.path.join(OUTPUT_DIR, "latent_cache")

# HEIGHT = WIDTH = 480
# NUM_FRAMES = 25                    # 21 orbit frames padded to 4k+1

# # ---- training recipe (mvpbr-equivalent values) ----
# NUM_TRAIN_STEPS = 2000             # micro-steps; optimizer updates = this / GRAD_ACCUM
# GRAD_ACCUM = 10                    # mvpbr: 20
# LR = 0.5                           # mvpbr: 1.0 (start at 0.5 for Wan; raise if weights move too slowly)
# WARMUP_UPDATES = 5                 # linear warmup over first N optimizer updates (mvpbr: 5)
# WEIGHT_DECAY = 0.001
# GRAD_CLIP = 1.0
# TIMESTEP_ID_RANGE = (0, 1000)      # indices into the DESCENDING 1000-step schedule.
#                                    # With per-noise bins we sample the FULL range so every
#                                    # bin gets trained; each bin then learns its own behaviour
#                                    # (high-noise bins learn to swap, low-noise bins learn to
#                                    # stay home). This replaces the single-vector trick of
#                                    # restricting to high noise (mvpbr does exactly this once
#                                    # it has separate bins).
# LOSS_EPS_W = 5.0                   # mvpbr: loss_eps_weight = 5.0
# LOSS_X0_W = 1.0                    # appearance term (stand-in for mvpbr's latent-LPIPS, weight 1.0)
# OBJ_REG_W = 0.01                   # hinge: penalize logit_obj > logit_ref + OBJ_REG_MAX
# OBJ_REG_MAX = 0.0                  # mvpbr: object_regularization_max = 0
# SWP_INIT = [-1.0, 1.0, -1.0]       # "mid" init (mvpbr: param_initialization="mid")
# SAVE_EVERY = 200                   # micro-steps
# SEED = 123

# # ---- noise bins (mvpbr noise_separate_bins) ----
# # Each layer gets a SEPARATE weight vector per noise bin, so it can swap
# # aggressively at high noise (set material) and stay home at low noise (keep
# # detail). Bins are split on the timestep VALUE (0..1000, high = noisy).
# # BIN_EDGES defines the interior boundaries; N_BINS = len(edges)+1.
# BIN_EDGES = [250.0, 500.0, 750.0]  # -> 4 bins: [0-250], [250-500], [500-750], [750-1000]
# N_BINS = len(BIN_EDGES) + 1

# PROMPTS = {
#     "ref": "A full 360 degree orbital camera rotating to the right around a sphere made of a material. "
#            "Photorealistic, 3D rendering, cinematic studio lighting.",
#     "mid": "A full 360 degree orbital camera rotating to the right around an object. "
#            "Photorealistic, 3D rendering, high glossy reflection, cinematic studio lighting.",
#     "obj": "A full 360 degree orbital camera rotating to the right around an object. "
#            "Photorealistic, 3D rendering, cinematic studio lighting.",
# }

# torch.manual_seed(SEED)
# random.seed(SEED)
# os.makedirs(os.path.join(OUTPUT_DIR, "models"), exist_ok=True)
# os.makedirs(LATENT_CACHE, exist_ok=True)

# # --------------------------------------------------------------------------
# # Pipeline
# # --------------------------------------------------------------------------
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
# pipe.scheduler.set_timesteps(1000, training=True)   # descending: timesteps[0] ~ 1000 (pure noise)

# # --------------------------------------------------------------------------
# # Trainable swap logits on the INNER AttentionModule (blocks.N.self_attn.attn)
# # --------------------------------------------------------------------------
# pipe.dit.requires_grad_(False)
# pipe.vae.requires_grad_(False)
# pipe.text_encoder.requires_grad_(False)
# pipe.dit.eval()

# def timestep_to_bin(t_val):
#     """Map a timestep value (0..1000) to a bin index in [0, N_BINS-1]."""
#     b = 0
#     for edge in BIN_EDGES:
#         if t_val >= edge:
#             b += 1
#     return b


# # The hook needs to know which bin the CURRENT forward pass is at. We stash it
# # in a 1-element list the training loop updates before every model call.
# CURRENT_BIN = [0]

# swap_modules = []
# for name, module in pipe.dit.named_modules():
#     if name.endswith("self_attn.attn"):
#         module.name = name
#         # [N_BINS, 3] — one weight vector per noise bin
#         init = torch.tensor([SWP_INIT] * N_BINS, dtype=torch.float32, device="cuda")
#         module.swp_logits = torch.nn.Parameter(init)
#         module.swapping_enabled = True
#         swap_modules.append(module)
# assert len(swap_modules) == 30, f"expected 30 swap layers, got {len(swap_modules)}"


# def _refresh_swp(module, args):
#     # pick this bin's weights; softmax over the 3 streams
#     module.swp = torch.softmax(module.swp_logits[CURRENT_BIN[0]], dim=0).to(torch.bfloat16)


# for m in swap_modules:
#     m.register_forward_pre_hook(_refresh_swp)

# trainable = [m.swp_logits for m in swap_modules]
# print(f"Trainable swap layers: {len(trainable)} x {N_BINS} bins  "
#       f"(total params: {3 * N_BINS * len(trainable)})")

# optimizer = torch.optim.AdamW(trainable, lr=LR, betas=(0.9, 0.999), weight_decay=WEIGHT_DECAY, eps=1e-8)
# lr_scheduler = torch.optim.lr_scheduler.SequentialLR(
#     optimizer,
#     schedulers=[
#         torch.optim.lr_scheduler.LinearLR(optimizer, start_factor=0.001, end_factor=1.0, total_iters=WARMUP_UPDATES),
#         torch.optim.lr_scheduler.ConstantLR(optimizer, factor=1.0, total_iters=10**9),
#     ],
#     milestones=[WARMUP_UPDATES],
# )

# prompt_embedder = WanVideoUnit_PromptEmbedder()
# with torch.no_grad():
#     context = torch.cat([prompt_embedder.encode_prompt(pipe, PROMPTS[s]) for s in ["ref", "mid", "obj"]])

# # --------------------------------------------------------------------------
# # Data
# # --------------------------------------------------------------------------
# def item_key(name):
#     return name[: -len("_orbit")] if name.endswith("_orbit") else name


# seva_items = {}
# for obj_dir in glob.glob(os.path.join(SEVA_ROOT, "*", "obj")):
#     item_dir = os.path.dirname(obj_dir)
#     if os.path.isdir(os.path.join(item_dir, "ref")):
#         seva_items[item_key(os.path.basename(item_dir))] = item_dir

# target_items = {os.path.basename(d): d for d in glob.glob(os.path.join(TARGET_ROOT, "*")) if os.path.isdir(d)}

# items = sorted(set(seva_items) & set(target_items))
# print(f"seva items: {len(seva_items)}, target items: {len(target_items)}, matched: {len(items)}")
# assert items, (
#     f"No overlapping item names. Example seva keys: {list(seva_items)[:2]}  target keys: {list(target_items)[:2]}"
# )


# def list_frames(folder):
#     names = sorted(f for f in os.listdir(folder) if f.lower().endswith((".png", ".jpg", ".jpeg")))
#     assert len(names) >= 21, f"expected 21 frames in {folder}, found {len(names)}"
#     return [os.path.join(folder, n) for n in names[:21]]


# def load_orbit(folder):
#     frames = []
#     for path in list_frames(folder):
#         f = Image.open(path).convert("RGBA")
#         bg = Image.new("RGBA", f.size, (255, 255, 255, 255))
#         frames.append(Image.alpha_composite(bg, f).convert("RGB").resize((WIDTH, HEIGHT), Image.BICUBIC))
#     while len(frames) < NUM_FRAMES:
#         frames.append(frames[-1])
#     return frames


# @torch.no_grad()
# def encode_item(item_name):
#     """clean latents [3, C, T, H, W] (ref, GT, obj) + first-frame latents [3, C, 1, H, W]"""
#     cache_file = os.path.join(LATENT_CACHE, f"{item_name[:80]}_{HEIGHT}x{WIDTH}_{NUM_FRAMES}.pt")
#     if os.path.exists(cache_file):
#         d = torch.load(cache_file, map_location="cuda")
#         return d["latents"], d["first"]
#     stream_dirs = {
#         "ref": os.path.join(seva_items[item_name], "ref"),
#         "mid_gt": target_items[item_name],
#         "obj": os.path.join(seva_items[item_name], "obj"),
#     }
#     lat, first = [], []
#     for stream in ["ref", "mid_gt", "obj"]:
#         frames = load_orbit(stream_dirs[stream])
#         video = pipe.preprocess_video(frames)
#         z = pipe.vae.encode(video, device=pipe.device).to(dtype=pipe.torch_dtype, device=pipe.device)
#         lat.append(z)
#         # per-stream conditioning frame; mid is conditioned on the OBJECT's first
#         # frame (matches inference, where only the plain object is available)
#         cond_frame = frames[0] if stream != "mid_gt" else load_orbit(stream_dirs["obj"])[0]
#         img = pipe.preprocess_image(cond_frame).transpose(0, 1)
#         zf = pipe.vae.encode([img], device=pipe.device).to(dtype=pipe.torch_dtype, device=pipe.device)
#         first.append(zf)
#     latents, first = torch.cat(lat), torch.cat(first)
#     torch.save({"latents": latents.cpu(), "first": first.cpu()}, cache_file)
#     return latents.cuda(), first.cuda()


# # --------------------------------------------------------------------------
# # Training loop  (mvpbr recipe: restricted sigmas, eps+appearance loss,
# #                 object regularizer, grad accumulation, warmup, clipping)
# # --------------------------------------------------------------------------
# optimizer.zero_grad(set_to_none=True)
# acc = {"loss": 0.0, "eps": 0.0, "x0": 0.0, "reg": 0.0}
# pbar = tqdm(range(NUM_TRAIN_STEPS), desc="Training swap params")

# for global_step in pbar:
#     item = items[global_step % len(items)]
#     clean_latents, first_frame_latents = encode_item(item)

#     # ---- high-noise-only timestep sampling (mvpbr sigmas_id_range) ----
#     timestep_id = torch.randint(TIMESTEP_ID_RANGE[0], TIMESTEP_ID_RANGE[1], (1,))
#     timestep = pipe.scheduler.timesteps[timestep_id].to(dtype=pipe.torch_dtype, device=pipe.device)
#     sigma = pipe.scheduler.sigmas[timestep_id].item()          # x_t = (1-s)x0 + s*noise

#     # tell the swap hook which noise bin this forward pass belongs to
#     CURRENT_BIN[0] = timestep_to_bin(timestep.item())

#     noise = torch.randn_like(clean_latents)
#     noisy = pipe.scheduler.add_noise(clean_latents, noise, timestep)
#     target_v = pipe.scheduler.training_target(clean_latents, noise, timestep)   # v = noise - x0

#     # TI2V fused first-frame conditioning (clean, per stream: [ref, obj, obj])
#     noisy[:, :, 0:1] = first_frame_latents

#     v_pred = model_fn_wan_video(
#         dit=pipe.dit,
#         latents=noisy,
#         timestep=timestep,
#         context=context,
#         fuse_vae_embedding_in_latents=True,
#         use_gradient_checkpointing=True,
#     )

#     # ---- losses on the MID stream, fused frame 0 excluded ----
#     v_pred_mid = v_pred[1:2, :, 1:].float()
#     v_tgt_mid = target_v[1:2, :, 1:].float()
#     loss_eps = F.mse_loss(v_pred_mid, v_tgt_mid)

#     # appearance term: x0 recovered from the velocity prediction
#     #   x0_pred = x_t - s * v_pred      (flow matching)
#     x0_pred_mid = (noisy[1:2, :, 1:].float() - sigma * v_pred_mid)
#     x0_mid = clean_latents[1:2, :, 1:].float()
#     loss_x0 = ((1.0 - sigma) ** 2) * F.mse_loss(x0_pred_mid, x0_mid)   # downweight very high noise

#     # object regularizer: penalize logit_obj exceeding logit_ref (mvpbr hinge),
#     # applied to the bin active this step (the only one receiving gradients)
#     b = CURRENT_BIN[0]
#     loss_reg = sum(
#         torch.clamp(m.swp_logits[b, 2] - m.swp_logits[b, 0] - OBJ_REG_MAX, min=0.0) for m in swap_modules
#     ) / len(swap_modules)

#     loss = LOSS_EPS_W * loss_eps + LOSS_X0_W * loss_x0 + OBJ_REG_W * loss_reg
#     (loss / GRAD_ACCUM).backward()

#     acc["loss"] += loss.item() / GRAD_ACCUM
#     acc["eps"] += loss_eps.item() / GRAD_ACCUM
#     acc["x0"] += loss_x0.item() / GRAD_ACCUM
#     acc["reg"] += loss_reg.item() / GRAD_ACCUM

#     if (global_step + 1) % GRAD_ACCUM == 0:
#         torch.nn.utils.clip_grad_norm_(trainable, GRAD_CLIP)
#         optimizer.step()
#         lr_scheduler.step()
#         optimizer.zero_grad(set_to_none=True)
#         pbar.set_postfix(loss=f"{acc['loss']:.4f}", eps=f"{acc['eps']:.4f}",
#                          x0=f"{acc['x0']:.4f}", lr=f"{lr_scheduler.get_last_lr()[0]:.3f}")
#         acc = {k: 0.0 for k in acc}

#     if (global_step + 1) % SAVE_EVERY == 0 or global_step + 1 == NUM_TRAIN_STEPS:
#         ckpt = {m.name: m.swp_logits.detach().cpu() for m in swap_modules}   # each [N_BINS, 3]
#         ckpt["_bin_edges"] = torch.tensor(BIN_EDGES)                          # so inference knows the split
#         path = os.path.join(OUTPUT_DIR, "models", f"swap_logits_step_{global_step + 1}.pt")
#         torch.save(ckpt, path)
#         # per-bin resolved weights, keyed bin0..binN (bin0 = lowest noise)
#         resolved = {
#             m.name: {f"bin{b}": [round(x, 4) for x in torch.softmax(m.swp_logits.detach()[b], 0).cpu().tolist()]
#                      for b in range(N_BINS)}
#             for m in swap_modules
#         }
#         with open(path.replace(".pt", ".json"), "w") as f:
#             json.dump(resolved, f, indent=4)
#         print(f"\nSaved {path}")

# print("Done. Evaluate with run_wan_trained.py:")
# print(f"  python run_wan_trained.py --ckpt {OUTPUT_DIR}/models/swap_logits_step_{NUM_TRAIN_STEPS}.pt "
#       f"--configs trained trained_hard --ref ... --obj ...")
# print("At inference, pair with a matching high-noise swap window, e.g. --configs trained@0.3-1.0")

# """
# train_wan_swap_lpips.py — Wan2.2-TI2V-5B swap training with PIXEL-LPIPS appearance loss.

# Same as the noise-bin v2 recipe, but the appearance term is now a real perceptual
# loss (mvpbr's motivation), computed the only way that works on Wan:

#   mvpbr uses E-LatentLPIPS in SD2.1 latent space (encoder="sd21"). That library
#   supports only sd15/sd21/sdxl/sd3/flux — NOT Wan's 48-channel latents. So we fall
#   back to what E-LatentLPIPS was built to replace: decode a few mid-stream frames to
#   pixels and run standard pixel LPIPS (lpips.LPIPS(net='vgg') — the same net mvpbr
#   uses in calculate_metrics.py). Same perceptual objective, Wan-compatible.

# Loss = 5.0*eps_mse + 1.0*x0_mse + 1.0*pixel_lpips + reg   (weights = mvpbr ratios)

# INSTALL:  pip install lpips

# Data layout (mvpbr test-output style; items matched by stripping "_orbit"):
#   SEVA_ROOT/<item>_orbit/{ref,obj}/<21 images>
#   TARGET_ROOT/<item>/000.png ... 020.png       (GT: object WITH the material)
# """

# import glob
# import json
# import os
# import random

# import lpips as lpips_lib
# import torch
# import torch.nn.functional as F
# from PIL import Image
# from tqdm import tqdm

# from diffsynth.pipelines.wan_video import (
#     ModelConfig,
#     WanVideoPipeline,
#     WanVideoUnit_PromptEmbedder,
#     model_fn_wan_video,
# )


# os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
# os.environ.setdefault("MODELSCOPE_CACHE", "/data/modelscope")
# os.environ.setdefault("DIFFSYNTH_MODEL_BASE_PATH", "/data/modelscope")


# # --------------------------------------------------------------------------
# # Config
# # --------------------------------------------------------------------------
# SEVA_ROOT = "/home/keshav/FROMAT/mvpbr-main/outputs/seva"       # <item>_orbit/{obj,ref}
# TARGET_ROOT = "/home/keshav/FROMAT/mvpbr-main/outputs/targets"  # <item>/000..020.png
# OUTPUT_DIR = "outputs/wan_swap_train_vonly_3"   # new run dir: per-frame logits, clean neighbors
# LATENT_CACHE = os.path.join(OUTPUT_DIR, "latent_cache")

# HEIGHT = WIDTH = 480
# NUM_FRAMES = 25                    # 21 orbit frames padded (wrap-around) to 4k+1

# # ---- training recipe ----
# NUM_TRAIN_STEPS = 4000
# GRAD_ACCUM = 10                    # mvpbr: 20
# LR = 0.05                          # AdamW step ~= LR in logit units; 1.0 saturated the
#                                    # softmaxes within a few updates (grads then vanish)
# WARMUP_UPDATES = 5
# WEIGHT_DECAY = 0.001
# GRAD_CLIP = 1.0
# TIMESTEP_ID_RANGE = (0, 1000)
# LOSS_EPS_W = 5.0                   # back to mvpbr's eps-dominant 5:1:1 ratio; with CLEAN
# LOSS_X0_W = 1.0                    # neighbor streams (see training loop) eps is informative
# LOSS_LPIPS_W = 1.0
# LPIPS_N_FRAMES = 2                 # mid-stream frames decoded per step (VRAM! start at 1-2)
# LPIPS_MAX_T = 500.0                # LPIPS only where x0_pred is meaningful (low noise);
#                                    # at high sigma the decode is near-noise -> gradient junk
# OBJ_REG_W = 0.0
# OBJ_REG_MAX = 0.0
# SWP_INIT = [-1.0, 1.0, -1.0]       # near-identity ("mid") init, like mvpbr — uniform [0,0,0]
#                                    # is a huge activation shift stacked across 30 layers
# SAVE_EVERY = 200
# SEED = 123

# # ---- noise bins ----
# # 3 bins instead of 5: with 4000 steps / accum 10 you only get ~400 optimizer
# # updates total; 5 bins left ~80 updates per bin. Bins are sampled round-robin
# # (see training loop) so every accum window covers each bin evenly.
# BIN_EDGES = [350.0, 700.0]
# N_BINS = len(BIN_EDGES) + 1

# PROMPTS = {
#     "ref": "A full 360 degree orbital camera rotating to the right around a sphere made of a material. "
#            "Photorealistic, 3D rendering, cinematic studio lighting.",
#     "mid": "A full 360 degree orbital camera rotating to the right around an object. "
#            "Photorealistic, 3D rendering, high glossy reflection, cinematic studio lighting.",
#     "obj": "A full 360 degree orbital camera rotating to the right around an object. "
#            "Photorealistic, 3D rendering, cinematic studio lighting.",
# }

# torch.manual_seed(SEED)
# random.seed(SEED)
# os.makedirs(os.path.join(OUTPUT_DIR, "models"), exist_ok=True)
# os.makedirs(LATENT_CACHE, exist_ok=True)

# # --------------------------------------------------------------------------
# # Pipeline
# # --------------------------------------------------------------------------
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
# pipe.scheduler.set_timesteps(1000, training=True)

# # --------------------------------------------------------------------------
# # SWAP REGIME CHECK — requires the new wan_video_dit.py (SWAP_K toggle, no
# # scale=0.3 partial-K blend, per-frame-capable swap_attention). Hard-aborts on
# # any mismatch so a stale model file can't silently train the wrong regime.
# # --------------------------------------------------------------------------
# import inspect
# import diffsynth.models.wan_video_dit as _ditmod

# print("\n=== SWAP REGIME CHECK ===")
# assert "scale" not in inspect.signature(_ditmod.swap_attention).parameters, (
#     "ABORT: old swap_attention with the hard-coded scale=0.3 partial-K blend is "
#     "still present. Update wan_video_dit.py to the SWAP_K-toggle version."
# )
# EXPECTED_SWAP_K = False   # set to True only if you deliberately train mvpbr-style K+V
# assert _ditmod.SWAP_K == EXPECTED_SWAP_K, (
#     f"ABORT: wan_video_dit.SWAP_K={_ditmod.SWAP_K} but this config expects "
#     f"{EXPECTED_SWAP_K}. Change one of them deliberately — no silent regressions."
# )
# print(f"  SWAP_K = {_ditmod.SWAP_K}  ({'K+V (mvpbr-faithful)' if _ditmod.SWAP_K else 'V-only'} regime confirmed)\n")

# # --------------------------------------------------------------------------
# # Frozen perceptual metric (pixel LPIPS) — mvpbr's calculate_metrics uses net="vgg"
# # --------------------------------------------------------------------------
# lpips_net = lpips_lib.LPIPS(net="vgg").to("cuda").eval()
# for p in lpips_net.parameters():
#     p.requires_grad_(False)


# def decode_frames_for_lpips(latent_bcthw, frame_idxs):
#     """Decode selected latent time-slots of ONE stream to pixels, keeping grad.
#     latent_bcthw: [1, C, T, H, W]; returns [n, 3, H*, W*] in [-1, 1]."""
#     outs = []
#     for t in frame_idxs:
#         z = latent_bcthw[:, :, t:t + 1].to(pipe.device)         # [1, C, 1, H, W]
#         img = pipe.vae.model.decode(z, pipe.vae.scale)          # grad-capable inner decode
#         outs.append(img.squeeze(2))                             # [1, 3, H*, W*]
#     return torch.cat(outs, dim=0).clamp(-1, 1)


# # --------------------------------------------------------------------------
# # Trainable swap logits on the INNER AttentionModule (blocks.N.self_attn.attn)
# # --------------------------------------------------------------------------
# pipe.dit.requires_grad_(False)
# pipe.vae.requires_grad_(False)
# pipe.text_encoder.requires_grad_(False)
# pipe.dit.eval()


# def timestep_to_bin(t_val):
#     b = 0
#     for edge in BIN_EDGES:
#         if t_val >= edge:
#             b += 1
#     return b


# # Round-robin bin sampling: precompute which timestep ids fall in each bin so
# # every optimizer update sees every bin instead of ~1/N_BINS random coverage.
# BIN_TSIDS = [[] for _ in range(N_BINS)]
# for _tid in range(TIMESTEP_ID_RANGE[0], TIMESTEP_ID_RANGE[1]):
#     BIN_TSIDS[timestep_to_bin(float(pipe.scheduler.timesteps[_tid]))].append(_tid)
# assert all(BIN_TSIDS), f"empty noise bin — check BIN_EDGES vs scheduler timesteps: {[len(b) for b in BIN_TSIDS]}"

# CURRENT_BIN = [0]

# # Per-LATENT-FRAME swap logits (mvpbr's [3, frames] analogue).
# # Frame 0 is the fused TI2V conditioning anchor: it is HARD-LOCKED to identity
# # (mid only) and carries no logits, so the swap can never corrupt the clean
# # first-frame latents that pin the object's identity.
# T_LAT = (NUM_FRAMES - 1) // 4 + 1          # 7 latent frames for 25 pixel frames
# IDENTITY_COL = torch.tensor([[0.0], [1.0], [0.0]], device="cuda")

# swap_modules = []
# for name, module in pipe.dit.named_modules():
#     if name.endswith("self_attn.attn"):
#         module.name = name
#         init = (
#             torch.tensor(SWP_INIT, dtype=torch.float32, device="cuda")
#             .view(1, 3, 1)
#             .repeat(N_BINS, 1, T_LAT - 1)   # [N_BINS, 3, T_LAT-1]
#         )
#         module.swp_logits = torch.nn.Parameter(init.clone())
#         module.swapping_enabled = True
#         swap_modules.append(module)
# assert len(swap_modules) == 30, f"expected 30 swap layers, got {len(swap_modules)}"


# def _refresh_swp(module, args):
#     w = torch.softmax(module.swp_logits[CURRENT_BIN[0]], dim=0)          # [3, T_LAT-1]
#     module.swp = torch.cat([IDENTITY_COL.to(w.dtype), w], dim=1).to(torch.bfloat16)  # [3, T_LAT]


# for m in swap_modules:
#     m.register_forward_pre_hook(_refresh_swp)

# trainable = [m.swp_logits for m in swap_modules]
# print(f"Trainable swap layers: {len(trainable)} x {N_BINS} bins x {T_LAT - 1} frames "
#       f"(total params: {3 * N_BINS * (T_LAT - 1) * len(trainable)})")

# optimizer = torch.optim.AdamW(trainable, lr=LR, betas=(0.9, 0.999), weight_decay=WEIGHT_DECAY, eps=1e-8)
# lr_scheduler = torch.optim.lr_scheduler.SequentialLR(
#     optimizer,
#     schedulers=[
#         torch.optim.lr_scheduler.LinearLR(optimizer, start_factor=0.001, end_factor=1.0, total_iters=WARMUP_UPDATES),
#         torch.optim.lr_scheduler.ConstantLR(optimizer, factor=1.0, total_iters=10**9),
#     ],
#     milestones=[WARMUP_UPDATES],
# )

# prompt_embedder = WanVideoUnit_PromptEmbedder()
# with torch.no_grad():
#     context = torch.cat([prompt_embedder.encode_prompt(pipe, PROMPTS[s]) for s in ["ref", "mid", "obj"]])

# # --------------------------------------------------------------------------
# # Data
# # --------------------------------------------------------------------------
# def item_key(name):
#     return name[: -len("_orbit")] if name.endswith("_orbit") else name


# seva_items = {}
# for obj_dir in glob.glob(os.path.join(SEVA_ROOT, "*", "obj")):
#     item_dir = os.path.dirname(obj_dir)
#     if os.path.isdir(os.path.join(item_dir, "ref")):
#         seva_items[item_key(os.path.basename(item_dir))] = item_dir

# target_items = {os.path.basename(d): d for d in glob.glob(os.path.join(TARGET_ROOT, "*")) if os.path.isdir(d)}

# items = sorted(set(seva_items) & set(target_items))
# print(f"seva items: {len(seva_items)}, target items: {len(target_items)}, matched: {len(items)}")
# assert items, (
#     f"No overlapping item names. Example seva keys: {list(seva_items)[:2]}  target keys: {list(target_items)[:2]}"
# )


# def list_frames(folder):
#     names = sorted(f for f in os.listdir(folder) if f.lower().endswith((".png", ".jpg", ".jpeg")))
#     assert len(names) >= 21, f"expected 21 frames in {folder}, found {len(names)}"
#     return [os.path.join(folder, n) for n in names[:21]]


# def load_orbit(folder):
#     frames = []
#     for path in list_frames(folder):
#         f = Image.open(path).convert("RGBA")
#         bg = Image.new("RGBA", f.size, (255, 255, 255, 255))
#         frames.append(Image.alpha_composite(bg, f).convert("RGB").resize((WIDTH, HEIGHT), Image.BICUBIC))
#     # 360-degree orbit: pad by WRAPPING AROUND (frames 0,1,2,3 again), not by
#     # freezing the last frame — freeze padding teaches the model to stop rotating.
#     n_orbit = len(frames)
#     while len(frames) < NUM_FRAMES:
#         frames.append(frames[len(frames) - n_orbit])
#     return frames


# @torch.no_grad()
# def encode_item(item_name):
#     """clean latents [3, C, T, H, W] (ref, GT, obj) + first-frame latents [3, C, 1, H, W]"""
#     # "_wrap" suffix: old caches were encoded with freeze-frame padding — do not reuse them
#     cache_file = os.path.join(LATENT_CACHE, f"{item_name[:80]}_{HEIGHT}x{WIDTH}_{NUM_FRAMES}_wrap.pt")
#     if os.path.exists(cache_file):
#         d = torch.load(cache_file, map_location="cuda")
#         return d["latents"], d["first"]
#     stream_dirs = {
#         "ref": os.path.join(seva_items[item_name], "ref"),
#         "mid_gt": target_items[item_name],
#         "obj": os.path.join(seva_items[item_name], "obj"),
#     }
#     lat, first = [], []
#     for stream in ["ref", "mid_gt", "obj"]:
#         frames = load_orbit(stream_dirs[stream])
#         video = pipe.preprocess_video(frames)
#         z = pipe.vae.encode(video, device=pipe.device).to(dtype=pipe.torch_dtype, device=pipe.device)
#         lat.append(z)
#         cond_frame = frames[0] if stream != "mid_gt" else load_orbit(stream_dirs["obj"])[0]
#         img = pipe.preprocess_image(cond_frame).transpose(0, 1)
#         zf = pipe.vae.encode([img], device=pipe.device).to(dtype=pipe.torch_dtype, device=pipe.device)
#         first.append(zf)
#     latents, first = torch.cat(lat), torch.cat(first)
#     torch.save({"latents": latents.cpu(), "first": first.cpu()}, cache_file)
#     return latents.cuda(), first.cuda()


# # --------------------------------------------------------------------------
# # Training loop
# # --------------------------------------------------------------------------
# optimizer.zero_grad(set_to_none=True)
# acc = {"loss": 0.0, "eps": 0.0, "x0": 0.0, "lpips": 0.0, "reg": 0.0}
# pbar = tqdm(range(NUM_TRAIN_STEPS), desc="Training swap params")

# for global_step in pbar:
#     item = random.choice(items)   # shuffled — the old deterministic cycle locked
#                                   # specific items to specific bin-sampling patterns
#     clean_latents, first_frame_latents = encode_item(item)

#     # ---- bin round-robin, then sample a timestep inside that bin ----
#     CURRENT_BIN[0] = global_step % N_BINS
#     timestep_id = torch.tensor([random.choice(BIN_TSIDS[CURRENT_BIN[0]])])
#     timestep = pipe.scheduler.timesteps[timestep_id].to(dtype=pipe.torch_dtype, device=pipe.device)
#     sigma = pipe.scheduler.sigmas[timestep_id].item()

#     # ---- noise ONLY the mid stream; ref & obj stay CLEAN ----
#     # Deployment feeds the mid stream K/V from clean injected ref/obj latents,
#     # so training must do the same.
#     noise = torch.randn_like(clean_latents)
#     target_v = pipe.scheduler.training_target(clean_latents, noise, timestep)  # only [1:2] is used
#     noisy = clean_latents.clone()                                   # ref & obj stay CLEAN
#     noisy[1:2] = pipe.scheduler.add_noise(clean_latents[1:2], noise[1:2], timestep)
#     noisy[:, :, 0:1] = first_frame_latents                          # keep the fused anchors

#     v_pred = model_fn_wan_video(
#         dit=pipe.dit,
#         latents=noisy,
#         timestep=timestep,
#         context=context,
#         fuse_vae_embedding_in_latents=True,
#         use_gradient_checkpointing=True,
#     )

#     # ---- velocity (eps) loss on MID stream, fused frame 0 excluded ----
#     v_pred_mid = v_pred[1:2, :, 1:].float()
#     v_tgt_mid = target_v[1:2, :, 1:].float()
#     loss_eps = F.mse_loss(v_pred_mid, v_tgt_mid)

#     # ---- latent x0 MSE (cheap structural anchor) ----
#     x0_pred_mid = (noisy[1:2, :, 1:].float() - sigma * v_pred_mid)
#     x0_mid = clean_latents[1:2, :, 1:].float()
#     loss_x0 = ((1.0 - sigma) ** 2) * F.mse_loss(x0_pred_mid, x0_mid)

#     # ---- PIXEL LPIPS appearance loss (decode a few mid frames -> pixels) ----
#     # full predicted mid x0 latent (frame 0 = fused clean anchor, put back so decode is valid)
#     x0_pred_full = torch.cat(
#         [clean_latents[1:2, :, 0:1], (noisy[1:2, :, 1:] - sigma * v_pred[1:2, :, 1:])], dim=2
#     ).to(pipe.torch_dtype)
#     x0_gt_full = clean_latents[1:2].to(pipe.torch_dtype)

#     # LPIPS only at low noise: above LPIPS_MAX_T the x0 estimate decodes to
#     # near-noise and a VGG perceptual loss on it is pure gradient junk.
#     T_lat = x0_pred_full.shape[2]
#     if T_lat > 1 and timestep.item() <= LPIPS_MAX_T:
#         step = max(1, (T_lat - 1) // LPIPS_N_FRAMES)
#         lpips_idxs = list(range(1, T_lat, step))[:LPIPS_N_FRAMES]   # skip frame 0 (anchor)
#         pred_px = decode_frames_for_lpips(x0_pred_full, lpips_idxs)          # grad ON
#         with torch.no_grad():
#             gt_px = decode_frames_for_lpips(x0_gt_full, lpips_idxs)          # target, no grad
#         loss_lpips = lpips_net(pred_px.float(), gt_px.float()).mean()
#     else:
#         loss_lpips = torch.zeros((), device="cuda")

#     # ---- object regularizer on the active bin (mean over frames: logits are [3, T-1] now) ----
#     b = CURRENT_BIN[0]
#     loss_reg = sum(
#         torch.clamp(m.swp_logits[b, 2] - m.swp_logits[b, 0] - OBJ_REG_MAX, min=0.0).mean()
#         for m in swap_modules
#     ) / len(swap_modules)

#     loss = (
#         LOSS_EPS_W * loss_eps
#         + LOSS_X0_W * loss_x0
#         + LOSS_LPIPS_W * loss_lpips
#         + OBJ_REG_W * loss_reg
#     )
#     (loss / GRAD_ACCUM).backward()

#     acc["loss"] += loss.item() / GRAD_ACCUM
#     acc["eps"] += loss_eps.item() / GRAD_ACCUM
#     acc["x0"] += loss_x0.item() / GRAD_ACCUM
#     acc["lpips"] += float(loss_lpips) / GRAD_ACCUM
#     acc["reg"] += loss_reg.item() / GRAD_ACCUM

#     if (global_step + 1) % GRAD_ACCUM == 0:
#         torch.nn.utils.clip_grad_norm_(trainable, GRAD_CLIP)
#         optimizer.step()
#         lr_scheduler.step()
#         optimizer.zero_grad(set_to_none=True)
#         pbar.set_postfix(loss=f"{acc['loss']:.3f}", eps=f"{acc['eps']:.3f}",
#                          x0=f"{acc['x0']:.3f}", lpips=f"{acc['lpips']:.3f}",
#                          lr=f"{lr_scheduler.get_last_lr()[0]:.3f}")
#         acc = {k: 0.0 for k in acc}

#     if (global_step + 1) % SAVE_EVERY == 0 or global_step + 1 == NUM_TRAIN_STEPS:
#         ckpt = {m.name: m.swp_logits.detach().cpu() for m in swap_modules}   # each [N_BINS, 3, T_LAT-1]
#         ckpt["_bin_edges"] = torch.tensor(BIN_EDGES)
#         ckpt["_t_lat"] = T_LAT
#         path = os.path.join(OUTPUT_DIR, "models", f"swap_logits_step_{global_step + 1}.pt")
#         torch.save(ckpt, path)
#         # resolved[layer][binX] = [[ref...], [mid...], [obj...]] each of length T_LAT-1
#         resolved = {
#             m.name: {
#                 f"bin{bi}": [
#                     [round(x, 4) for x in row]
#                     for row in torch.softmax(m.swp_logits.detach()[bi], 0).cpu().tolist()
#                 ]
#                 for bi in range(N_BINS)
#             }
#             for m in swap_modules
#         }
#         with open(path.replace(".pt", ".json"), "w") as f:
#             json.dump(resolved, f, indent=4)
#         # entropy monitor: ln(3)=1.099 -> uniform; ~0 -> saturated softmax (grads dead).
#         # If this collapses early, LR is still too high — you are saturated, not converged.
#         with torch.no_grad():
#             probs = torch.stack([torch.softmax(m.swp_logits, dim=1) for m in swap_modules])
#             ent = -(probs * probs.clamp_min(1e-12).log()).sum(dim=2).mean()
#         print(f"\nSaved {path}  |  mean softmax entropy: {ent.item():.3f} (uniform=1.099, saturated~0)")

# print("Done. Evaluate at NUM_FRAMES=25 with run_wan_trained.py (bin-aware inference).")




# """
# train_swp_v3.py — Wan2.2-TI2V-5B material-transfer swap training, v3.

# Upgrades over train_swp.py (the "V-only + pixel LPIPS" recipe):

#   1. PER-FRAME weights: each layer learns [N_BINS, 3, F] logits (F = token
#      frames) instead of [N_BINS, 3]. Early orbit frames can pull material
#      from the reference while later frames stay object-anchored, etc. —
#      the same granularity SEVA's AttentionMixing had.
#   2. LEARNABLE K-SCALE: the hand-edited `scale=0.3` partial-K blend in
#      wan_video_dit.py is replaced by a per-layer, per-bin sigmoid(k_logit).
#      No more editing the model file / source-inspection regime checks —
#      training decides how much attention geometry moves per layer & noise.
#   3. CONDITION-FRAME ANCHOR: token frame 0 (the TI2V fused first frame) is
#      forced to [0,1,0] (pure mid) in the hook, like SEVA's condition_frame
#      override, so the anchor frame is never polluted by swapping.

# REQUIRES the patched diffsynth/models/wan_video_dit.py in this repo
# (AttentionModule with .swp / .k_scale / .frames and swap_streams()).

# Everything else (frozen backbone, 3-stream loss on MID only, flow-matching
# eps + x0 + pixel-LPIPS, noise bins, latent cache, data layout) matches
# train_swp.py. Run from the repo root:  python wan_5b_swap/train_swp_v3.py
# """

# import glob
# import json
# import math
# import os
# import random

# import lpips as lpips_lib
# import torch
# import torch.nn.functional as F
# from PIL import Image
# from tqdm import tqdm

# os.environ.setdefault("MODELSCOPE_CACHE", "/data/modelscope")
# os.environ.setdefault("DIFFSYNTH_MODEL_BASE_PATH", "/data/modelscope")


# from diffsynth.pipelines.wan_video import (
#     ModelConfig,
#     WanVideoPipeline,
#     WanVideoUnit_PromptEmbedder,
#     model_fn_wan_video,
# )
# from diffsynth.models.wan_video_dit import AttentionModule

# # --------------------------------------------------------------------------
# # Config
# # --------------------------------------------------------------------------
# SEVA_ROOT = "/home/keshav/FROMAT/mvpbr-main/outputs/seva"       # <item>_orbit/{obj,ref}
# TARGET_ROOT = "/home/keshav/FROMAT/mvpbr-main/outputs/targets"  # <item>/000..020.png
# OUTPUT_DIR = "outputs/wan_swap_train_v3"
# LATENT_CACHE = os.path.join(OUTPUT_DIR, "latent_cache")

# HEIGHT = WIDTH = 480
# NUM_FRAMES = 25                    # 21 orbit frames padded to 4k+1

# NUM_TRAIN_STEPS = 4000
# GRAD_ACCUM = 10
# LR_SWP = 1.0                       # logits: tiny param count -> big LR (as before)
# LR_KSCALE = 0.05                   # k_logit moves through a sigmoid; keep it slow so
#                                    # it doesn't slam to 0/1 before swp settles
# WARMUP_UPDATES = 5
# WEIGHT_DECAY = 0.001
# GRAD_CLIP = 1.0
# TIMESTEP_ID_RANGE = (0, 1000)

# LOSS_EPS_W = 2.0
# LOSS_X0_W = 1.0
# LOSS_LPIPS_W = 6.0                 # appearance term drives material transfer
# LPIPS_N_FRAMES = 2

# OBJ_REG_W = 0.05                   # small per-frame obj-vs-ref margin penalty
# OBJ_REG_MAX = 5.0

# SWP_INIT = [0.0, 0.0, 0.0]         # uniform 1/3: swapping active from step 1
# K_SCALE_INIT = 0.30                # start at the old hand-tuned partial-K value
# SAVE_EVERY = 200
# SEED = 123

# # noise bins, denser at low noise (appearance-safe zone)
# BIN_EDGES = [150.0, 350.0, 550.0, 800.0]
# N_BINS = len(BIN_EDGES) + 1

# PROMPTS = {
#     "ref": "A full 360 degree orbital camera rotating to the right around a sphere made of a material. "
#            "Photorealistic, 3D rendering, cinematic studio lighting.",
#     "mid": "A full 360 degree orbital camera rotating to the right around an object. "
#            "Photorealistic, 3D rendering, high glossy reflection, cinematic studio lighting.",
#     "obj": "A full 360 degree orbital camera rotating to the right around an object. "
#            "Photorealistic, 3D rendering, cinematic studio lighting.",
# }

# torch.manual_seed(SEED)
# random.seed(SEED)
# os.makedirs(os.path.join(OUTPUT_DIR, "models"), exist_ok=True)
# os.makedirs(LATENT_CACHE, exist_ok=True)

# # --------------------------------------------------------------------------
# # Pipeline
# # --------------------------------------------------------------------------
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
# pipe.scheduler.set_timesteps(1000, training=True)

# # --------------------------------------------------------------------------
# # Freeze EVERYTHING; only swap logits + k logits train
# # --------------------------------------------------------------------------
# pipe.dit.requires_grad_(False)
# pipe.vae.requires_grad_(False)
# pipe.text_encoder.requires_grad_(False)
# pipe.dit.eval()

# lpips_net = lpips_lib.LPIPS(net="vgg").to("cuda").eval()
# for p in lpips_net.parameters():
#     p.requires_grad_(False)


# def decode_frames_for_lpips(latent_bcthw, frame_idxs):
#     outs = []
#     for t in frame_idxs:
#         z = latent_bcthw[:, :, t:t + 1].to(pipe.device)
#         img = pipe.vae.model.decode(z, pipe.vae.scale)
#         outs.append(img.squeeze(2))
#     return torch.cat(outs, dim=0).clamp(-1, 1)


# # --------------------------------------------------------------------------
# # Data (same layout as before) — encoded FIRST so we know the latent/token
# # frame counts before allocating the per-frame parameter tables.
# # --------------------------------------------------------------------------
# def item_key(name):
#     return name[: -len("_orbit")] if name.endswith("_orbit") else name


# seva_items = {}
# for obj_dir in glob.glob(os.path.join(SEVA_ROOT, "*", "obj")):
#     item_dir = os.path.dirname(obj_dir)
#     if os.path.isdir(os.path.join(item_dir, "ref")):
#         seva_items[item_key(os.path.basename(item_dir))] = item_dir

# target_items = {os.path.basename(d): d for d in glob.glob(os.path.join(TARGET_ROOT, "*")) if os.path.isdir(d)}
# items = sorted(set(seva_items) & set(target_items))
# print(f"seva items: {len(seva_items)}, target items: {len(target_items)}, matched: {len(items)}")
# assert items, "No overlapping item names between SEVA_ROOT and TARGET_ROOT."


# def list_frames(folder):
#     names = sorted(f for f in os.listdir(folder) if f.lower().endswith((".png", ".jpg", ".jpeg")))
#     assert len(names) >= 21, f"expected 21 frames in {folder}, found {len(names)}"
#     return [os.path.join(folder, n) for n in names[:21]]


# def load_orbit(folder):
#     frames = []
#     for path in list_frames(folder):
#         f = Image.open(path).convert("RGBA")
#         bg = Image.new("RGBA", f.size, (255, 255, 255, 255))
#         frames.append(Image.alpha_composite(bg, f).convert("RGB").resize((WIDTH, HEIGHT), Image.BICUBIC))
#     while len(frames) < NUM_FRAMES:
#         frames.append(frames[-1])
#     return frames


# @torch.no_grad()
# def encode_item(item_name):
#     cache_file = os.path.join(LATENT_CACHE, f"{item_name[:80]}_{HEIGHT}x{WIDTH}_{NUM_FRAMES}.pt")
#     if os.path.exists(cache_file):
#         d = torch.load(cache_file, map_location="cuda")
#         return d["latents"], d["first"]
#     stream_dirs = {
#         "ref": os.path.join(seva_items[item_name], "ref"),
#         "mid_gt": target_items[item_name],
#         "obj": os.path.join(seva_items[item_name], "obj"),
#     }
#     lat, first = [], []
#     for stream in ["ref", "mid_gt", "obj"]:
#         frames = load_orbit(stream_dirs[stream])
#         video = pipe.preprocess_video(frames)
#         z = pipe.vae.encode(video, device=pipe.device).to(dtype=pipe.torch_dtype, device=pipe.device)
#         lat.append(z)
#         cond_frame = frames[0] if stream != "mid_gt" else load_orbit(stream_dirs["obj"])[0]
#         img = pipe.preprocess_image(cond_frame).transpose(0, 1)
#         zf = pipe.vae.encode([img], device=pipe.device).to(dtype=pipe.torch_dtype, device=pipe.device)
#         first.append(zf)
#     latents, first = torch.cat(lat), torch.cat(first)
#     torch.save({"latents": latents.cpu(), "first": first.cpu()}, cache_file)
#     return latents.cuda(), first.cuda()


# # Probe one item -> latent frame count -> token frame count
# probe_latents, _ = encode_item(items[0])
# F_LAT = probe_latents.shape[2]
# PATCH_T = pipe.dit.patch_size[0]
# assert F_LAT % PATCH_T == 0, f"latent frames {F_LAT} not divisible by temporal patch {PATCH_T}"
# F_TOK = F_LAT // PATCH_T
# print(f"latent frames: {F_LAT}  temporal patch: {PATCH_T}  -> token frames F_TOK = {F_TOK}")

# # --------------------------------------------------------------------------
# # Install trainable per-frame swap logits + learnable K-scale
# # --------------------------------------------------------------------------
# def timestep_to_bin(t_val):
#     b = 0
#     for edge in BIN_EDGES:
#         if t_val >= edge:
#             b += 1
#     return b


# CURRENT_BIN = [0]

# K_INIT_LOGIT = math.log(K_SCALE_INIT / (1.0 - K_SCALE_INIT))   # sigmoid^-1(0.30)

# swap_modules = []
# for name, module in pipe.dit.named_modules():
#     if name.endswith("self_attn.attn"):
#         assert isinstance(module, AttentionModule)
#         module.name = name
#         # [N_BINS, 3, F_TOK] swap logits
#         init = torch.tensor(SWP_INIT, dtype=torch.float32, device="cuda")
#         module.swp_logits = torch.nn.Parameter(init.view(1, 3, 1).repeat(N_BINS, 1, F_TOK).contiguous())
#         # [N_BINS] K-scale logits
#         module.k_logit = torch.nn.Parameter(torch.full((N_BINS,), K_INIT_LOGIT, device="cuda"))
#         module.swapping_enabled = True
#         swap_modules.append(module)
# assert len(swap_modules) == 30, f"expected 30 swap layers, got {len(swap_modules)}"

# # Frame-0 anchor mask: the fused conditioning frame must stay pure MID.
# ANCHOR = torch.zeros(3, F_TOK, device="cuda")
# ANCHOR[1, 0] = 1.0                       # [0,1,0] at frame 0
# ANCHOR_MASK = torch.zeros(1, F_TOK, device="cuda")
# ANCHOR_MASK[0, 0] = 1.0                  # 1 where anchored


# def _refresh_swp(module, args):
#     b = CURRENT_BIN[0]
#     w = torch.softmax(module.swp_logits[b], dim=0)          # [3, F_TOK], differentiable
#     w = w * (1.0 - ANCHOR_MASK) + ANCHOR * ANCHOR_MASK      # hard-anchor frame 0 to mid
#     module.swp = w.to(torch.bfloat16)
#     module.k_scale = torch.sigmoid(module.k_logit[b]).to(torch.bfloat16)
#     module.v_scale = 1.0


# for m in swap_modules:
#     m.register_forward_pre_hook(_refresh_swp)

# swp_params = [m.swp_logits for m in swap_modules]
# k_params = [m.k_logit for m in swap_modules]
# n_total = sum(p.numel() for p in swp_params + k_params)
# print(f"Trainable: {len(swap_modules)} layers x {N_BINS} bins x (3x{F_TOK} swp + 1 k)  = {n_total} params")

# optimizer = torch.optim.AdamW(
#     [
#         {"params": swp_params, "lr": LR_SWP},
#         {"params": k_params, "lr": LR_KSCALE},
#     ],
#     betas=(0.9, 0.999), weight_decay=WEIGHT_DECAY, eps=1e-8,
# )
# lr_scheduler = torch.optim.lr_scheduler.SequentialLR(
#     optimizer,
#     schedulers=[
#         torch.optim.lr_scheduler.LinearLR(optimizer, start_factor=0.001, end_factor=1.0, total_iters=WARMUP_UPDATES),
#         torch.optim.lr_scheduler.ConstantLR(optimizer, factor=1.0, total_iters=10**9),
#     ],
#     milestones=[WARMUP_UPDATES],
# )

# prompt_embedder = WanVideoUnit_PromptEmbedder()
# with torch.no_grad():
#     context = torch.cat([prompt_embedder.encode_prompt(pipe, PROMPTS[s]) for s in ["ref", "mid", "obj"]])

# # --------------------------------------------------------------------------
# # Training loop
# # --------------------------------------------------------------------------
# optimizer.zero_grad(set_to_none=True)
# acc = {"loss": 0.0, "eps": 0.0, "x0": 0.0, "lpips": 0.0, "reg": 0.0}
# pbar = tqdm(range(NUM_TRAIN_STEPS), desc="Training swap params v3")

# for global_step in pbar:
#     item = items[global_step % len(items)]
#     clean_latents, first_frame_latents = encode_item(item)

#     timestep_id = torch.randint(TIMESTEP_ID_RANGE[0], TIMESTEP_ID_RANGE[1], (1,))
#     timestep = pipe.scheduler.timesteps[timestep_id].to(dtype=pipe.torch_dtype, device=pipe.device)
#     sigma = pipe.scheduler.sigmas[timestep_id].item()
#     CURRENT_BIN[0] = timestep_to_bin(timestep.item())

#     noise = torch.randn_like(clean_latents)
#     noisy = pipe.scheduler.add_noise(clean_latents, noise, timestep)
#     target_v = pipe.scheduler.training_target(clean_latents, noise, timestep)

#     noisy[:, :, 0:1] = first_frame_latents   # TI2V fused first frames [ref, obj, obj]

#     v_pred = model_fn_wan_video(
#         dit=pipe.dit,
#         latents=noisy,
#         timestep=timestep,
#         context=context,
#         fuse_vae_embedding_in_latents=True,
#         use_gradient_checkpointing=True,
#     )

#     v_pred_mid = v_pred[1:2, :, 1:].float()
#     v_tgt_mid = target_v[1:2, :, 1:].float()
#     loss_eps = F.mse_loss(v_pred_mid, v_tgt_mid)

#     x0_pred_mid = noisy[1:2, :, 1:].float() - sigma * v_pred_mid
#     x0_mid = clean_latents[1:2, :, 1:].float()
#     loss_x0 = ((1.0 - sigma) ** 2) * F.mse_loss(x0_pred_mid, x0_mid)

#     x0_pred_full = torch.cat(
#         [clean_latents[1:2, :, 0:1], (noisy[1:2, :, 1:] - sigma * v_pred[1:2, :, 1:])], dim=2
#     ).to(pipe.torch_dtype)
#     x0_gt_full = clean_latents[1:2].to(pipe.torch_dtype)

#     T_lat = x0_pred_full.shape[2]
#     if T_lat > 1:
#         step = max(1, (T_lat - 1) // LPIPS_N_FRAMES)
#         lpips_idxs = list(range(1, T_lat, step))[:LPIPS_N_FRAMES]
#         pred_px = decode_frames_for_lpips(x0_pred_full, lpips_idxs)
#         with torch.no_grad():
#             gt_px = decode_frames_for_lpips(x0_gt_full, lpips_idxs)
#         loss_lpips = lpips_net(pred_px.float(), gt_px.float()).mean()
#     else:
#         loss_lpips = torch.zeros((), device="cuda")

#     # per-frame obj-vs-ref margin regularizer on the active bin (anchor frame excluded)
#     b = CURRENT_BIN[0]
#     loss_reg = sum(
#         torch.clamp(m.swp_logits[b, 2, 1:] - m.swp_logits[b, 0, 1:] - OBJ_REG_MAX, min=0.0).mean()
#         for m in swap_modules
#     ) / len(swap_modules)

#     loss = LOSS_EPS_W * loss_eps + LOSS_X0_W * loss_x0 + LOSS_LPIPS_W * loss_lpips + OBJ_REG_W * loss_reg
#     (loss / GRAD_ACCUM).backward()

#     acc["loss"] += loss.item() / GRAD_ACCUM
#     acc["eps"] += loss_eps.item() / GRAD_ACCUM
#     acc["x0"] += loss_x0.item() / GRAD_ACCUM
#     acc["lpips"] += float(loss_lpips) / GRAD_ACCUM
#     acc["reg"] += float(loss_reg) / GRAD_ACCUM

#     if (global_step + 1) % GRAD_ACCUM == 0:
#         torch.nn.utils.clip_grad_norm_(swp_params + k_params, GRAD_CLIP)
#         optimizer.step()
#         lr_scheduler.step()
#         optimizer.zero_grad(set_to_none=True)
#         pbar.set_postfix(loss=f"{acc['loss']:.3f}", eps=f"{acc['eps']:.3f}",
#                          x0=f"{acc['x0']:.3f}", lpips=f"{acc['lpips']:.3f}")
#         acc = {k: 0.0 for k in acc}

#     if (global_step + 1) % SAVE_EVERY == 0 or global_step + 1 == NUM_TRAIN_STEPS:
#         ckpt = {
#             "swp_logits": {m.name: m.swp_logits.detach().cpu() for m in swap_modules},   # [N_BINS, 3, F_TOK]
#             "k_logits": {m.name: m.k_logit.detach().cpu() for m in swap_modules},        # [N_BINS]
#             "bin_edges": BIN_EDGES,
#             "f_tok": F_TOK,
#             "patch_t": PATCH_T,
#             "train_num_frames": NUM_FRAMES,
#         }
#         path = os.path.join(OUTPUT_DIR, "models", f"swap_v3_step_{global_step + 1}.pt")
#         torch.save(ckpt, path)
#         # human-readable summary: softmaxed weights + k_scale per layer per bin
#         resolved = {}
#         for m in swap_modules:
#             resolved[m.name] = {
#                 f"bin{bi}": {
#                     "k_scale": round(torch.sigmoid(m.k_logit.detach()[bi]).item(), 4),
#                     "swp_frames": [
#                         [round(x, 3) for x in torch.softmax(m.swp_logits.detach()[bi], dim=0)[:, fi].cpu().tolist()]
#                         for fi in range(F_TOK)
#                     ],
#                 }
#                 for bi in range(N_BINS)
#             }
#         with open(path.replace(".pt", ".json"), "w") as f:
#             json.dump(resolved, f, indent=2)
#         print(f"\nSaved {path}")

# print("Done. Run inference with: python wan_5b_swap/run_wan_infer_v3.py --ckpt <path>")

# """
# train_swp_v4.py — v3 + the material-leak fix.

# Diagnosis from the v3 run (swap_v3_step_4000): weights learned fine mechanically
# but collapsed to [ref=0.10, mid=0.87, obj=0.03] because the mid stream's noisy
# input was built by noising the GT material-transferred video itself — the
# answer leaked into the input, so the cheapest solution was "don't swap".
# The forced-swap sanity check confirmed the inference plumbing transfers
# material, so v4 changes only the training incentive:

#   1. LEAK FIX: with prob LEAK_FIX_P the mid noisy input is built from a
#      sigma-blend of OBJECT latents (appearance the model actually has at
#      inference) instead of the GT, while the flow-matching target is
#      re-derived (implied noise) to still point at the GT material video.
#      The only route to the target is now the reference K/V.
#   2. HIGH-NOISE-BIASED timesteps: ~70% of steps at t >= 300, where swap
#      decisions matter (v3's healthiest ref weights were in the top bin).
#   3. LPIPS_N_FRAMES 2 -> 3, LOSS_EPS_W 2.0 -> 1.0, per-component CSV logging
#      so loss balance is visible.

# Everything else (frozen backbone, per-frame per-bin logits, learnable K-scale,
# frame-0 anchor, checkpoint format) is identical to v3 — checkpoints stay
# compatible with run_wan_infer_v3.py.

# Run from the repo root:  python wan_5b_swap/train_swp_v4.py
# """

# import glob
# import json
# import math
# import os
# import random

# import lpips as lpips_lib
# import torch
# import torch.nn.functional as F
# from PIL import Image
# from tqdm import tqdm

# os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
# os.environ.setdefault("MODELSCOPE_CACHE", "/data/modelscope")
# os.environ.setdefault("DIFFSYNTH_MODEL_BASE_PATH", "/data/modelscope")

# from diffsynth.pipelines.wan_video import (
#     ModelConfig,
#     WanVideoPipeline,
#     WanVideoUnit_PromptEmbedder,
#     model_fn_wan_video,
# )
# from diffsynth.models.wan_video_dit import AttentionModule

# # --------------------------------------------------------------------------
# # Config
# # --------------------------------------------------------------------------
# SEVA_ROOT = "/home/keshav/FROMAT/mvpbr-main/outputs/seva"       # <item>_orbit/{obj,ref}
# TARGET_ROOT = "/home/keshav/FROMAT/mvpbr-main/outputs/targets"  # <item>/000..020.png
# OUTPUT_DIR = "outputs/wan_swap_train_v4"
# LATENT_CACHE = os.path.join(OUTPUT_DIR, "latent_cache")

# HEIGHT = WIDTH = 480
# NUM_FRAMES = 25                    # 21 orbit frames padded to 4k+1

# NUM_TRAIN_STEPS = 4000
# GRAD_ACCUM = 10
# LR_SWP = 1.0                       # logits: tiny param count -> big LR (as before)
# LR_KSCALE = 0.05                   # k_logit moves through a sigmoid; keep it slow so
#                                    # it doesn't slam to 0/1 before swp settles
# WARMUP_UPDATES = 5
# WEIGHT_DECAY = 0.001
# GRAD_CLIP = 1.0
# TIMESTEP_ID_RANGE = (0, 1000)
# HIGH_NOISE_T = 300.0        # timesteps below this are kept only with prob LOW_NOISE_KEEP_P
# LOW_NOISE_KEEP_P = 0.35     # -> roughly 70/30 high/low-noise training mix
# LEAK_FIX_P = 0.8            # prob of building mid input from object-appearance blend

# LOSS_EPS_W = 1.0
# LOSS_X0_W = 1.0
# LOSS_LPIPS_W = 6.0                 # appearance term drives material transfer
# LPIPS_N_FRAMES = 3

# OBJ_REG_W = 0.05                   # small per-frame obj-vs-ref margin penalty
# OBJ_REG_MAX = 5.0

# SWP_INIT = [0.0, 0.0, 0.0]         # uniform 1/3: swapping active from step 1
# K_SCALE_INIT = 0.30                # start at the old hand-tuned partial-K value
# SAVE_EVERY = 200
# SEED = 123

# # noise bins, denser at low noise (appearance-safe zone)
# BIN_EDGES = [150.0, 350.0, 550.0, 800.0]
# N_BINS = len(BIN_EDGES) + 1

# PROMPTS = {
#     "ref": "A full 360 degree orbital camera rotating to the right around a sphere made of a material. "
#            "Photorealistic, 3D rendering, cinematic studio lighting.",
#     "mid": "A full 360 degree orbital camera rotating to the right around an object. "
#            "Photorealistic, 3D rendering, high glossy reflection, cinematic studio lighting.",
#     "obj": "A full 360 degree orbital camera rotating to the right around an object. "
#            "Photorealistic, 3D rendering, cinematic studio lighting.",
# }

# torch.manual_seed(SEED)
# random.seed(SEED)
# os.makedirs(os.path.join(OUTPUT_DIR, "models"), exist_ok=True)
# os.makedirs(LATENT_CACHE, exist_ok=True)

# # --------------------------------------------------------------------------
# # Pipeline
# # --------------------------------------------------------------------------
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
# pipe.scheduler.set_timesteps(1000, training=True)

# # --------------------------------------------------------------------------
# # Freeze EVERYTHING; only swap logits + k logits train
# # --------------------------------------------------------------------------
# pipe.dit.requires_grad_(False)
# pipe.vae.requires_grad_(False)
# pipe.text_encoder.requires_grad_(False)
# pipe.dit.eval()

# lpips_net = lpips_lib.LPIPS(net="vgg").to("cuda").eval()
# for p in lpips_net.parameters():
#     p.requires_grad_(False)


# def decode_frames_for_lpips(latent_bcthw, frame_idxs):
#     outs = []
#     for t in frame_idxs:
#         z = latent_bcthw[:, :, t:t + 1].to(pipe.device)
#         img = pipe.vae.model.decode(z, pipe.vae.scale)
#         outs.append(img.squeeze(2))
#     return torch.cat(outs, dim=0).clamp(-1, 1)


# # --------------------------------------------------------------------------
# # Data (same layout as before) — encoded FIRST so we know the latent/token
# # frame counts before allocating the per-frame parameter tables.
# # --------------------------------------------------------------------------
# def item_key(name):
#     return name[: -len("_orbit")] if name.endswith("_orbit") else name


# seva_items = {}
# for obj_dir in glob.glob(os.path.join(SEVA_ROOT, "*", "obj")):
#     item_dir = os.path.dirname(obj_dir)
#     if os.path.isdir(os.path.join(item_dir, "ref")):
#         seva_items[item_key(os.path.basename(item_dir))] = item_dir

# target_items = {os.path.basename(d): d for d in glob.glob(os.path.join(TARGET_ROOT, "*")) if os.path.isdir(d)}
# items = sorted(set(seva_items) & set(target_items))
# print(f"seva items: {len(seva_items)}, target items: {len(target_items)}, matched: {len(items)}")
# assert items, "No overlapping item names between SEVA_ROOT and TARGET_ROOT."


# def list_frames(folder):
#     names = sorted(f for f in os.listdir(folder) if f.lower().endswith((".png", ".jpg", ".jpeg")))
#     assert len(names) >= 21, f"expected 21 frames in {folder}, found {len(names)}"
#     return [os.path.join(folder, n) for n in names[:21]]


# def load_orbit(folder):
#     frames = []
#     for path in list_frames(folder):
#         f = Image.open(path).convert("RGBA")
#         bg = Image.new("RGBA", f.size, (255, 255, 255, 255))
#         frames.append(Image.alpha_composite(bg, f).convert("RGB").resize((WIDTH, HEIGHT), Image.BICUBIC))
#     while len(frames) < NUM_FRAMES:
#         frames.append(frames[-1])
#     return frames


# @torch.no_grad()
# def encode_item(item_name):
#     cache_file = os.path.join(LATENT_CACHE, f"{item_name[:80]}_{HEIGHT}x{WIDTH}_{NUM_FRAMES}.pt")
#     if os.path.exists(cache_file):
#         d = torch.load(cache_file, map_location="cuda")
#         return d["latents"], d["first"]
#     stream_dirs = {
#         "ref": os.path.join(seva_items[item_name], "ref"),
#         "mid_gt": target_items[item_name],
#         "obj": os.path.join(seva_items[item_name], "obj"),
#     }
#     lat, first = [], []
#     for stream in ["ref", "mid_gt", "obj"]:
#         frames = load_orbit(stream_dirs[stream])
#         video = pipe.preprocess_video(frames)
#         z = pipe.vae.encode(video, device=pipe.device).to(dtype=pipe.torch_dtype, device=pipe.device)
#         lat.append(z)
#         cond_frame = frames[0] if stream != "mid_gt" else load_orbit(stream_dirs["obj"])[0]
#         img = pipe.preprocess_image(cond_frame).transpose(0, 1)
#         zf = pipe.vae.encode([img], device=pipe.device).to(dtype=pipe.torch_dtype, device=pipe.device)
#         first.append(zf)
#     latents, first = torch.cat(lat), torch.cat(first)
#     torch.save({"latents": latents.cpu(), "first": first.cpu()}, cache_file)
#     return latents.cuda(), first.cuda()


# # Probe one item -> latent frame count -> token frame count
# probe_latents, _ = encode_item(items[0])
# F_LAT = probe_latents.shape[2]
# PATCH_T = pipe.dit.patch_size[0]
# assert F_LAT % PATCH_T == 0, f"latent frames {F_LAT} not divisible by temporal patch {PATCH_T}"
# F_TOK = F_LAT // PATCH_T
# print(f"latent frames: {F_LAT}  temporal patch: {PATCH_T}  -> token frames F_TOK = {F_TOK}")

# # --------------------------------------------------------------------------
# # Install trainable per-frame swap logits + learnable K-scale
# # --------------------------------------------------------------------------
# def timestep_to_bin(t_val):
#     b = 0
#     for edge in BIN_EDGES:
#         if t_val >= edge:
#             b += 1
#     return b


# CURRENT_BIN = [0]

# K_INIT_LOGIT = math.log(K_SCALE_INIT / (1.0 - K_SCALE_INIT))   # sigmoid^-1(0.30)

# swap_modules = []
# for name, module in pipe.dit.named_modules():
#     if name.endswith("self_attn.attn"):
#         assert isinstance(module, AttentionModule)
#         module.name = name
#         # [N_BINS, 3, F_TOK] swap logits
#         init = torch.tensor(SWP_INIT, dtype=torch.float32, device="cuda")
#         module.swp_logits = torch.nn.Parameter(init.view(1, 3, 1).repeat(N_BINS, 1, F_TOK).contiguous())
#         # [N_BINS] K-scale logits
#         module.k_logit = torch.nn.Parameter(torch.full((N_BINS,), K_INIT_LOGIT, device="cuda"))
#         module.swapping_enabled = True
#         swap_modules.append(module)
# assert len(swap_modules) == 30, f"expected 30 swap layers, got {len(swap_modules)}"

# # Frame-0 anchor mask: the fused conditioning frame must stay pure MID.
# ANCHOR = torch.zeros(3, F_TOK, device="cuda")
# ANCHOR[1, 0] = 1.0                       # [0,1,0] at frame 0
# ANCHOR_MASK = torch.zeros(1, F_TOK, device="cuda")
# ANCHOR_MASK[0, 0] = 1.0                  # 1 where anchored


# def _refresh_swp(module, args):
#     b = CURRENT_BIN[0]
#     w = torch.softmax(module.swp_logits[b], dim=0)          # [3, F_TOK], differentiable
#     w = w * (1.0 - ANCHOR_MASK) + ANCHOR * ANCHOR_MASK      # hard-anchor frame 0 to mid
#     module.swp = w.to(torch.bfloat16)
#     module.k_scale = torch.sigmoid(module.k_logit[b]).to(torch.bfloat16)
#     module.v_scale = 1.0


# for m in swap_modules:
#     m.register_forward_pre_hook(_refresh_swp)

# swp_params = [m.swp_logits for m in swap_modules]
# k_params = [m.k_logit for m in swap_modules]
# n_total = sum(p.numel() for p in swp_params + k_params)
# print(f"Trainable: {len(swap_modules)} layers x {N_BINS} bins x (3x{F_TOK} swp + 1 k)  = {n_total} params")

# optimizer = torch.optim.AdamW(
#     [
#         {"params": swp_params, "lr": LR_SWP},
#         {"params": k_params, "lr": LR_KSCALE},
#     ],
#     betas=(0.9, 0.999), weight_decay=WEIGHT_DECAY, eps=1e-8,
# )
# lr_scheduler = torch.optim.lr_scheduler.SequentialLR(
#     optimizer,
#     schedulers=[
#         torch.optim.lr_scheduler.LinearLR(optimizer, start_factor=0.001, end_factor=1.0, total_iters=WARMUP_UPDATES),
#         torch.optim.lr_scheduler.ConstantLR(optimizer, factor=1.0, total_iters=10**9),
#     ],
#     milestones=[WARMUP_UPDATES],
# )

# prompt_embedder = WanVideoUnit_PromptEmbedder()
# with torch.no_grad():
#     context = torch.cat([prompt_embedder.encode_prompt(pipe, PROMPTS[s]) for s in ["ref", "mid", "obj"]])

# # --------------------------------------------------------------------------
# # Training loop
# # --------------------------------------------------------------------------
# optimizer.zero_grad(set_to_none=True)
# acc = {"loss": 0.0, "eps": 0.0, "x0": 0.0, "lpips": 0.0, "reg": 0.0}
# log_path = os.path.join(OUTPUT_DIR, "loss_log.csv")
# log_f = open(log_path, "a")
# if log_f.tell() == 0:
#     log_f.write("update,step,timestep,bin,leaked,loss,eps,x0,lpips,reg,mean_ref_w,mean_k\n")
# pbar = tqdm(range(NUM_TRAIN_STEPS), desc="Training swap params v4")

# for global_step in pbar:
#     item = items[global_step % len(items)]
#     clean_latents, first_frame_latents = encode_item(item)

#     # High-noise-biased timestep sampling (ordering-agnostic reject-resample):
#     # low-noise steps (t < HIGH_NOISE_T) are kept only with prob LOW_NOISE_KEEP_P.
#     while True:
#         timestep_id = torch.randint(TIMESTEP_ID_RANGE[0], TIMESTEP_ID_RANGE[1], (1,))
#         timestep = pipe.scheduler.timesteps[timestep_id].to(dtype=pipe.torch_dtype, device=pipe.device)
#         if timestep.item() >= HIGH_NOISE_T or random.random() < LOW_NOISE_KEEP_P:
#             break
#     sigma = pipe.scheduler.sigmas[timestep_id].item()
#     CURRENT_BIN[0] = timestep_to_bin(timestep.item())

#     noise = torch.randn_like(clean_latents)
#     noisy = pipe.scheduler.add_noise(clean_latents, noise, timestep)
#     target_v = pipe.scheduler.training_target(clean_latents, noise, timestep)

#     # ---- LEAK FIX ---------------------------------------------------------
#     # v3 noised the GT material video itself as the mid input, so the target's
#     # material was already in the input and the swap learned to switch off.
#     # Here (with prob LEAK_FIX_P) the mid noisy input is built from a
#     # sigma-blend of OBJECT latents; the flow-matching target is re-derived
#     # via the implied noise so it still points at the GT material video.
#     # alpha = sigma keeps the correction term bounded across noise levels and
#     # -> pure GT input at sigma=0 (no correction), mostly-object at high sigma.
#     leaked = random.random() < LEAK_FIX_P
#     C_CORR = 1.5   # max target-correction magnitude in units of |obj - gt|
#     if leaked:
#         alpha = min(1.0, C_CORR * sigma / max(1.0 - sigma, 1e-3))
#         x0_input_mid = alpha * clean_latents[2:3] + (1.0 - alpha) * clean_latents[1:2]
#         noisy[1:2] = pipe.scheduler.add_noise(x0_input_mid, noise[1:2], timestep)
#         sigma_safe = max(sigma, 1e-3)
#         eps_star = (noisy[1:2] - (1.0 - sigma_safe) * clean_latents[1:2]) / sigma_safe
#         target_v[1:2] = eps_star - clean_latents[1:2]
#     # -----------------------------------------------------------------------

#     noisy[:, :, 0:1] = first_frame_latents   # TI2V fused first frames [ref, obj, obj]

#     v_pred = model_fn_wan_video(
#         dit=pipe.dit,
#         latents=noisy,
#         timestep=timestep,
#         context=context,
#         fuse_vae_embedding_in_latents=True,
#         use_gradient_checkpointing=True,
#     )

#     v_pred_mid = v_pred[1:2, :, 1:].float()
#     v_tgt_mid = target_v[1:2, :, 1:].float()
#     loss_eps = F.mse_loss(v_pred_mid, v_tgt_mid)

#     x0_pred_mid = noisy[1:2, :, 1:].float() - sigma * v_pred_mid
#     x0_mid = clean_latents[1:2, :, 1:].float()
#     loss_x0 = ((1.0 - sigma) ** 2) * F.mse_loss(x0_pred_mid, x0_mid)

#     x0_pred_full = torch.cat(
#         [clean_latents[1:2, :, 0:1], (noisy[1:2, :, 1:] - sigma * v_pred[1:2, :, 1:])], dim=2
#     ).to(pipe.torch_dtype)
#     x0_gt_full = clean_latents[1:2].to(pipe.torch_dtype)

#     T_lat = x0_pred_full.shape[2]
#     if T_lat > 1:
#         step = max(1, (T_lat - 1) // LPIPS_N_FRAMES)
#         lpips_idxs = list(range(1, T_lat, step))[:LPIPS_N_FRAMES]
#         pred_px = decode_frames_for_lpips(x0_pred_full, lpips_idxs)
#         with torch.no_grad():
#             gt_px = decode_frames_for_lpips(x0_gt_full, lpips_idxs)
#         loss_lpips = lpips_net(pred_px.float(), gt_px.float()).mean()
#     else:
#         loss_lpips = torch.zeros((), device="cuda")

#     # per-frame obj-vs-ref margin regularizer on the active bin (anchor frame excluded)
#     b = CURRENT_BIN[0]
#     loss_reg = sum(
#         torch.clamp(m.swp_logits[b, 2, 1:] - m.swp_logits[b, 0, 1:] - OBJ_REG_MAX, min=0.0).mean()
#         for m in swap_modules
#     ) / len(swap_modules)

#     loss = LOSS_EPS_W * loss_eps + LOSS_X0_W * loss_x0 + LOSS_LPIPS_W * loss_lpips + OBJ_REG_W * loss_reg
#     (loss / GRAD_ACCUM).backward()

#     acc["loss"] += loss.item() / GRAD_ACCUM
#     acc["eps"] += loss_eps.item() / GRAD_ACCUM
#     acc["x0"] += loss_x0.item() / GRAD_ACCUM
#     acc["lpips"] += float(loss_lpips) / GRAD_ACCUM
#     acc["reg"] += float(loss_reg) / GRAD_ACCUM

#     if (global_step + 1) % GRAD_ACCUM == 0:
#         torch.nn.utils.clip_grad_norm_(swp_params + k_params, GRAD_CLIP)
#         optimizer.step()
#         lr_scheduler.step()
#         optimizer.zero_grad(set_to_none=True)
#         with torch.no_grad():
#             mean_ref = float(torch.stack([
#                 torch.softmax(m.swp_logits, dim=1)[:, 0, 1:].mean() for m in swap_modules
#             ]).mean())
#             mean_k = float(torch.stack([torch.sigmoid(m.k_logit).mean() for m in swap_modules]).mean())
#         pbar.set_postfix(loss=f"{acc['loss']:.3f}", eps=f"{acc['eps']:.3f}",
#                          x0=f"{acc['x0']:.3f}", lpips=f"{acc['lpips']:.3f}",
#                          ref=f"{mean_ref:.3f}")
#         log_f.write(f"{(global_step + 1) // GRAD_ACCUM},{global_step + 1},{timestep.item():.0f},"
#                     f"{CURRENT_BIN[0]},{int(leaked)},{acc['loss']:.5f},{acc['eps']:.5f},"
#                     f"{acc['x0']:.5f},{acc['lpips']:.5f},{acc['reg']:.5f},{mean_ref:.4f},{mean_k:.4f}\n")
#         log_f.flush()
#         acc = {k: 0.0 for k in acc}

#     if (global_step + 1) % SAVE_EVERY == 0 or global_step + 1 == NUM_TRAIN_STEPS:
#         ckpt = {
#             "swp_logits": {m.name: m.swp_logits.detach().cpu() for m in swap_modules},   # [N_BINS, 3, F_TOK]
#             "k_logits": {m.name: m.k_logit.detach().cpu() for m in swap_modules},        # [N_BINS]
#             "bin_edges": BIN_EDGES,
#             "f_tok": F_TOK,
#             "patch_t": PATCH_T,
#             "train_num_frames": NUM_FRAMES,
#         }
#         path = os.path.join(OUTPUT_DIR, "models", f"swap_v4_step_{global_step + 1}.pt")
#         torch.save(ckpt, path)
#         # human-readable summary: softmaxed weights + k_scale per layer per bin
#         resolved = {}
#         for m in swap_modules:
#             resolved[m.name] = {
#                 f"bin{bi}": {
#                     "k_scale": round(torch.sigmoid(m.k_logit.detach()[bi]).item(), 4),
#                     "swp_frames": [
#                         [round(x, 3) for x in torch.softmax(m.swp_logits.detach()[bi], dim=0)[:, fi].cpu().tolist()]
#                         for fi in range(F_TOK)
#                     ],
#                 }
#                 for bi in range(N_BINS)
#             }
#         with open(path.replace(".pt", ".json"), "w") as f:
#             json.dump(resolved, f, indent=2)
#         print(f"\nSaved {path}")

# print("Done. Run inference with: python wan_5b_swap/run_wan_infer_v3.py --ckpt <path> [--ref_boost N]")


"""
train_swp_v5.py (v5.1) — v5 + the guards that make the V-routing failure LOUD.

WHY v5.1: in v5 the decoupled V logits were created, registered with the
optimizer, and refreshed every forward -- but the DiT swap still mixed V with
`module.swp` (K's weights). Nothing in the forward consumed `module.swp_v`, so
there was no path from the loss to `swp_logits_v`: grad stayed None, AdamW left
the params at init, and `mean_ref_wv` sat at exactly 0.3333 forever. The same
missing patch also explains the inference symptom (V tensor computed, never
used). v5.1 does not paper over this -- it refuses to run until the patch is in:

  A. SOURCE PREFLIGHT. Before any training, grep the live DiT module source for
     `swp_v`. If absent, abort with the exact patch to apply. Catches the
     failure in 2 seconds instead of after a 4000-step run.

  B. GRADIENT GATE. After the first backward (and again a few steps later),
     assert swp_logits_v.grad exists and is nonzero. Also asserts K's grad is
     nonzero. Any violation aborts with the likely cause. The unconditional
     per-step grad print from v5 is gone (it spammed 4000 lines); diagnostics
     now run only for the first GRAD_CHECK_STEPS steps.

  C. V_SCALE HEADROOM. V_SCALE_INIT 0.30 -> 0.50. If v_scale collapses toward 0
     the V logits receive ~zero gradient even when correctly wired, which looks
     identical to the unwired bug. Starting higher keeps the route alive long
     enough to learn. A warning fires if mean_v drops below V_SCALE_FLOOR_WARN.

  D. FP32 DISCIPLINE. The logits stay fp32 through the softmax; only the
     resulting mixture tensors (`swp`, `swp_v`) and the scalar scales are cast
     to bf16. Made explicit with a dtype assert so a future edit can't sneak in
     a bf16 softmax that underflows V's already-small early gradient to zero.

  E. MOVEMENT WATCHDOG. If mean_ref_wv is still within V_STUCK_EPS of 1/3 after
     V_STUCK_UPDATES optimizer updates, print a loud warning -- wired-but-frozen
     V is a different bug from unwired V and deserves a different fix.

Everything else is v5-identical: decoupled K/V routing, neutralized mid anchor
(same transform as inference), Gram/style loss, LEAK_FIX_P = 1.0, frozen
backbone, per-frame per-bin logits, frame-0 anchor mask, high-noise bias, grad
accum, CSV logging. Checkpoint keys are unchanged from v5.

Run from the repo root:  python wan_5b_swap/train_swp_v5.py
"""

import glob
import inspect
import json
import math
import os
import random

import lpips as lpips_lib
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from tqdm import tqdm

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("MODELSCOPE_CACHE", "/data/modelscope")
os.environ.setdefault("DIFFSYNTH_MODEL_BASE_PATH", "/data/modelscope")

from diffsynth.pipelines.wan_video import (
    ModelConfig,
    WanVideoPipeline,
    WanVideoUnit_PromptEmbedder,
    model_fn_wan_video,
)
from diffsynth.models import wan_video_dit as _wan_dit_module
from diffsynth.models.wan_video_dit import AttentionModule




# --------------------------------------------------------------------------
# Config
# --------------------------------------------------------------------------
SEVA_ROOT = "/home/keshav/FROMAT/mvpbr-main/outputs/seva"       # <item>_orbit/{obj,ref}
TARGET_ROOT = "/home/keshav/FROMAT/mvpbr-main/outputs/targets"  # <item>/000..020.png
OUTPUT_DIR = "outputs/wan_swap_train_v5_test"
# LATENT_CACHE = os.path.join(OUTPUT_DIR, "latent_cache")
LATENT_CACHE = "outputs/wan_swap_train_v5_1/latent_cache"   # reuse; encoding is item-identical

HEIGHT = WIDTH = 480
NUM_FRAMES = 25                    # 21 orbit frames padded to 4k+1

NUM_TRAIN_STEPS = 4000
GRAD_ACCUM = 10
LR_SWP = 1.0                       # logits: tiny param count -> big LR (as before)
LR_SCALE = 0.05                    # k_logit / v_logit move through a sigmoid; keep slow
WARMUP_UPDATES = 5
WEIGHT_DECAY = 0.001
GRAD_CLIP = 1.0
TIMESTEP_ID_RANGE = (0, 1000)
HIGH_NOISE_T = 300.0        # timesteps below this are kept only with prob LOW_NOISE_KEEP_P
LOW_NOISE_KEEP_P = 0.6    # -> roughly 70/30 high/low-noise training mix
LEAK_FIX_P = 1.0            # v5: ALWAYS build mid input from object-appearance blend.

LOSS_EPS_W = 1.0
LOSS_X0_W = 1.0
LOSS_LPIPS_W = 6.0                 # perceptual term
LOSS_STYLE_W = 1.0                # Gram/texture term. Tune so the 'style' column
                                   # in the CSV sits within ~2-5x of 'lpips'.
LPIPS_N_FRAMES = 3

OBJ_REG_W = 0.05                   # small per-frame obj-vs-ref margin penalty (K only)
OBJ_REG_MAX = 5.0

# K routing starts biased toward OBJ (the validated geometry route);
# V routing starts uniform and small-scaled so it can drift toward REF.
SWP_K_INIT = [-0.5, -0.5, 1.0]     # [ref, mid, obj] logits
SWP_V_INIT = [0.0, 0.0, 0.0]       # uniform 1/3
K_SCALE_INIT = 0.30                # sigmoid(k_logit) start (old hand-tuned value)
V_SCALE_INIT = 0.50                # v5.1: was 0.30. A collapsing v_scale starves the
                                   # V logits of gradient and mimics the unwired bug.

# ---- v5.1 diagnostics -----------------------------------------------------
REQUIRE_DIT_PATCH = True     # abort at startup if the DiT never reads `swp_v`
GRAD_CHECK_STEPS = 3         # run (and print) the grad assertions for this many steps
V_SCALE_FLOOR_WARN = 0.05    # warn if mean_v sinks below this
V_STUCK_UPDATES = 30         # after this many updates, mean_ref_wv must have moved
V_STUCK_EPS = 0.005          # ...by at least this much off 1/3

SAVE_EVERY = 200
SEED = 123

# noise bins, denser at low noise (appearance-safe zone)
BIN_EDGES = [150.0, 350.0, 550.0, 800.0]
N_BINS = len(BIN_EDGES) + 1

# --- update-60 decision gate -------------------------------------------
V_GATE_UPDATE = 60      # when to judge
V_GATE_MIN = 0.345      # refV must have cleared this to justify continuing
V_GATE_ABORT = True     # False = warn and keep going

CALIBRATE = False     # 300-step scratch run to size LOSS_STYLE_W. Set False for the real run.

if CALIBRATE:
    NUM_TRAIN_STEPS = 300
    LOSS_STYLE_W = 1.0
    OUTPUT_DIR = "outputs/wan_swap_calib"
    SAVE_EVERY = 10**9       # don't write checkpoints
else:
    NUM_TRAIN_STEPS = 4000
    LOSS_STYLE_W = 5.1       # <-- overwrite with the calibrated number
    OUTPUT_DIR = "outputs/wan_swap_train_v5_2"
    SAVE_EVERY = 200


PROMPTS = {
    "ref": "A full 360 degree orbital camera rotating to the right around a sphere made of a material. "
           "Photorealistic, 3D rendering, cinematic studio lighting.",
    "mid": "A full 360 degree orbital camera rotating to the right around an object. "
           "Photorealistic, 3D rendering, high glossy reflection, cinematic studio lighting.",
    "obj": "A full 360 degree orbital camera rotating to the right around an object. "
           "Photorealistic, 3D rendering, cinematic studio lighting.",
}

torch.manual_seed(SEED)
random.seed(SEED)
np.random.seed(SEED)
os.makedirs(os.path.join(OUTPUT_DIR, "models"), exist_ok=True)
os.makedirs(LATENT_CACHE, exist_ok=True)

# --------------------------------------------------------------------------
# (A) SOURCE PREFLIGHT — does the DiT actually consume the V routing?
# --------------------------------------------------------------------------
PATCH_HELP = """
The DiT swap does not reference `swp_v`, so V is still mixed with K's weights.
`swp_logits_v` would receive NO gradient and stay pinned at softmax = 0.3333
for the entire run (exactly the v5 symptom). Patch the swap-enabled attention
(around the line where K and V are currently both mixed with `self.swp`):

    # --- K: unchanged ---
    k = swap_streams(k, self.swp, self.k_scale)

    # --- V: use its own routing, fall back to K's if an old ckpt lacks it ---
    w_v = getattr(self, "swp_v", None)
    if w_v is None:
        w_v = self.swp
    v_scale = getattr(self, "v_scale", self.k_scale)
    v = swap_streams(v, w_v, v_scale)

Also confirm `swap_streams` multiplies by the passed weight tensor in a
differentiable op -- no `.detach()`, no `.argmax()` indexing, no re-softmax in
bf16. If it detaches the weights, K's gradient is dead too.

Set REQUIRE_DIT_PATCH = False only if you have deliberately moved the swap
into a module this grep cannot see.
"""

if REQUIRE_DIT_PATCH:
    _dit_src = inspect.getsource(_wan_dit_module)
    if "swp_v" not in _dit_src:
        raise RuntimeError(
            f"DiT PATCH MISSING: `swp_v` not found in {_wan_dit_module.__file__}\n{PATCH_HELP}"
        )
    for _bad in (".detach()", "argmax"):
        if _bad in _dit_src and "swp" in _dit_src:
            print(f"[preflight] WARNING: found `{_bad}` in the DiT source. "
                  f"Verify it is not applied to swp / swp_v — that would kill the gradient.")
    print("[preflight] OK: DiT source references `swp_v`.")

# --------------------------------------------------------------------------
# Pipeline
# --------------------------------------------------------------------------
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
pipe.scheduler.set_timesteps(1000, training=True)

# --------------------------------------------------------------------------
# Freeze EVERYTHING; only swap logits + scale logits train
# --------------------------------------------------------------------------
pipe.dit.requires_grad_(False)
pipe.vae.requires_grad_(False)
pipe.text_encoder.requires_grad_(False)
pipe.dit.eval()

lpips_net = lpips_lib.LPIPS(net="vgg").to("cuda").eval()
for p in lpips_net.parameters():
    p.requires_grad_(False)


def decode_frames_for_lpips(latent_bcthw, frame_idxs):
    outs = []
    for t in frame_idxs:
        z = latent_bcthw[:, :, t:t + 1].to(pipe.device)
        img = pipe.vae.model.decode(z, pipe.vae.scale)
        outs.append(img.squeeze(2))
    return torch.cat(outs, dim=0).clamp(-1, 1)


# ---- STYLE (GRAM) LOSS on the SAME frozen VGG lpips already holds ----------
def gram(feat):
    b, c, h, w = feat.shape
    f = feat.reshape(b, c, h * w)
    # g = torch.bmm(f, f.transpose(1, 2)) / (c * h * w)
    g = torch.bmm(f, f.transpose(1,2)) / (h*w)
    return g


def style_loss(pred_px, gt_px):
    pf = lpips_net.net(lpips_net.scaling_layer(pred_px))
    with torch.no_grad():
        gf = lpips_net.net(lpips_net.scaling_layer(gt_px))
    loss = 0.0
    for li in (2, 3, 4):
        loss = loss + F.mse_loss(gram(pf[li]), gram(gf[li]))
    return loss


# ---- neutralization (SAME transform as inference conditioning) -------------
def _fg_mask(arr):
    return arr.mean(2) < 0.9


def neutralize_frame(obj_img, ref_img):
    """obj frame restatisticized to the reference's per-channel mean/std."""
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


# --------------------------------------------------------------------------
# Data (v4 layout) — encoded FIRST so we know latent/token frame counts.
# --------------------------------------------------------------------------
def item_key(name):
    return name[: -len("_orbit")] if name.endswith("_orbit") else name


seva_items = {}
for obj_dir in glob.glob(os.path.join(SEVA_ROOT, "*", "obj")):
    item_dir = os.path.dirname(obj_dir)
    if os.path.isdir(os.path.join(item_dir, "ref")):
        seva_items[item_key(os.path.basename(item_dir))] = item_dir

target_items = {os.path.basename(d): d for d in glob.glob(os.path.join(TARGET_ROOT, "*")) if os.path.isdir(d)}
items = sorted(set(seva_items) & set(target_items))
print(f"seva items: {len(seva_items)}, target items: {len(target_items)}, matched: {len(items)}")
assert items, "No overlapping item names between SEVA_ROOT and TARGET_ROOT."


def list_frames(folder):
    names = sorted(f for f in os.listdir(folder) if f.lower().endswith((".png", ".jpg", ".jpeg")))
    assert len(names) >= 21, f"expected 21 frames in {folder}, found {len(names)}"
    return [os.path.join(folder, n) for n in names[:21]]


def load_orbit(folder):
    frames = []
    for path in list_frames(folder):
        f = Image.open(path).convert("RGBA")
        bg = Image.new("RGBA", f.size, (255, 255, 255, 255))
        frames.append(Image.alpha_composite(bg, f).convert("RGB").resize((WIDTH, HEIGHT), Image.BICUBIC))
    while len(frames) < NUM_FRAMES:
        frames.append(frames[-1])
    return frames


@torch.no_grad()
def encode_item(item_name):
    cache_file = os.path.join(LATENT_CACHE, f"v5_{item_name[:80]}_{HEIGHT}x{WIDTH}_{NUM_FRAMES}.pt")
    if os.path.exists(cache_file):
        d = torch.load(cache_file, map_location="cuda")
        return d["latents"], d["first"]
    stream_dirs = {
        "ref": os.path.join(seva_items[item_name], "ref"),
        "mid_gt": target_items[item_name],
        "obj": os.path.join(seva_items[item_name], "obj"),
    }
    ref_frames = load_orbit(stream_dirs["ref"])
    obj_frames = load_orbit(stream_dirs["obj"])
    gt_frames = load_orbit(stream_dirs["mid_gt"])

    lat = []
    for frames in (ref_frames, gt_frames, obj_frames):     # [ref, mid_gt, obj]
        video = pipe.preprocess_video(frames)
        z = pipe.vae.encode(video, device=pipe.device).to(dtype=pipe.torch_dtype, device=pipe.device)
        lat.append(z)

    # ANCHORS: ref -> its own frame 0; mid -> NEUTRALIZED obj frame 0; obj -> its own frame 0.
    mid_anchor_img = neutralize_frame(obj_frames[0], ref_frames[0])
    first = []
    for cond_frame in (ref_frames[0], mid_anchor_img, obj_frames[0]):
        img = pipe.preprocess_image(cond_frame).transpose(0, 1)
        zf = pipe.vae.encode([img], device=pipe.device).to(dtype=pipe.torch_dtype, device=pipe.device)
        first.append(zf)

    latents, first = torch.cat(lat), torch.cat(first)
    torch.save({"latents": latents.cpu(), "first": first.cpu()}, cache_file)
    return latents.cuda(), first.cuda()


probe_latents, _ = encode_item(items[0])
F_LAT = probe_latents.shape[2]
PATCH_T = pipe.dit.patch_size[0]
assert F_LAT % PATCH_T == 0, f"latent frames {F_LAT} not divisible by temporal patch {PATCH_T}"
F_TOK = F_LAT // PATCH_T
print(f"latent frames: {F_LAT}  temporal patch: {PATCH_T}  -> token frames F_TOK = {F_TOK}")

# --------------------------------------------------------------------------
# Install DECOUPLED trainable routing: K logits + V logits + separate scales
# --------------------------------------------------------------------------
def timestep_to_bin(t_val):
    b = 0
    for edge in BIN_EDGES:
        if t_val >= edge:
            b += 1
    return b


CURRENT_BIN = [0]

K_INIT_LOGIT = math.log(K_SCALE_INIT / (1.0 - K_SCALE_INIT))
V_INIT_LOGIT = math.log(V_SCALE_INIT / (1.0 - V_SCALE_INIT))

swap_modules = []
for name, module in pipe.dit.named_modules():
    if name.endswith("self_attn.attn"):
        assert isinstance(module, AttentionModule)
        module.name = name
        init_k = torch.tensor(SWP_K_INIT, dtype=torch.float32, device="cuda")
        init_v = torch.tensor(SWP_V_INIT, dtype=torch.float32, device="cuda")
        # (D) logits are fp32 and MUST stay fp32 through the softmax.
        module.swp_logits = torch.nn.Parameter(init_k.view(1, 3, 1).repeat(N_BINS, 1, F_TOK).contiguous())
        module.swp_logits_v = torch.nn.Parameter(init_v.view(1, 3, 1).repeat(N_BINS, 1, F_TOK).contiguous())
        module.k_logit = torch.nn.Parameter(torch.full((N_BINS,), K_INIT_LOGIT, device="cuda"))
        module.v_logit = torch.nn.Parameter(torch.full((N_BINS,), V_INIT_LOGIT, device="cuda"))
        module.swapping_enabled = True
        swap_modules.append(module)
assert len(swap_modules) == 30, f"expected 30 swap layers, got {len(swap_modules)}"


WARM_START_CKPT = "outputs/wan_swap_train_v5_1/models/swap_v5_step_3000.pt"  # None to skip

if WARM_START_CKPT:
    _ws = torch.load(WARM_START_CKPT, map_location="cpu", weights_only=False)
    assert list(_ws["bin_edges"]) == BIN_EDGES, "bin edges differ; K logits are not transferable"
    assert int(_ws["f_tok"]) == F_TOK, f"f_tok {_ws['f_tok']} != {F_TOK}"
    n = 0
    with torch.no_grad():
        for m in swap_modules:
            assert m.name in _ws["swp_logits"], f"{m.name} missing from warm-start ckpt"
            m.swp_logits.copy_(_ws["swp_logits"][m.name].to(m.swp_logits.device))
            m.k_logit.copy_(_ws["k_logits"][m.name].to(m.k_logit.device))
            n += 1
    # V deliberately left at SWP_V_INIT (uniform) and V_SCALE_INIT — it never
    # trained in the v5.1 run, so its saved values are just the init anyway.
    print(f"[warm-start] loaded K routing + k_scale for {n} layers from {WARM_START_CKPT}")
    with torch.no_grad():
        _rk = float(torch.stack([torch.softmax(m.swp_logits, dim=1)[:, 0, 1:].mean()
                                 for m in swap_modules]).mean())
    print(f"[warm-start] mean_ref_wk = {_rk:.4f}  (expect ~0.638, matching the old run)")


# Frame-0 anchor mask: the fused conditioning frame must stay pure MID (both K and V).
ANCHOR = torch.zeros(3, F_TOK, device="cuda")
ANCHOR[1, 0] = 1.0
ANCHOR_MASK = torch.zeros(1, F_TOK, device="cuda")
ANCHOR_MASK[0, 0] = 1.0


def _refresh_swp(module, args):
    b = CURRENT_BIN[0]
    # fp32 softmax; only the RESULT is cast to bf16 (see D).
    wk = torch.softmax(module.swp_logits[b], dim=0)          # [3, F_TOK] K routing
    wv = torch.softmax(module.swp_logits_v[b], dim=0)        # [3, F_TOK] V routing
    assert wk.dtype == torch.float32 and wv.dtype == torch.float32, \
        "swp softmax ran in reduced precision — V's small early gradient will underflow to 0."
    wk = wk * (1.0 - ANCHOR_MASK) + ANCHOR * ANCHOR_MASK
    wv = wv * (1.0 - ANCHOR_MASK) + ANCHOR * ANCHOR_MASK
    module.swp = wk.to(torch.bfloat16)                       # K mixture (old attr name)
    module.swp_v = wv.to(torch.bfloat16)                     # V mixture
    module.k_scale = torch.sigmoid(module.k_logit[b]).to(torch.bfloat16)
    module.v_scale = torch.sigmoid(module.v_logit[b]).to(torch.bfloat16)


for m in swap_modules:
    m.register_forward_pre_hook(_refresh_swp)

swp_params = [m.swp_logits for m in swap_modules] + [m.swp_logits_v for m in swap_modules]
scale_params = [m.k_logit for m in swap_modules] + [m.v_logit for m in swap_modules]
n_total = sum(p.numel() for p in swp_params + scale_params)
print(f"Trainable: {len(swap_modules)} layers x {N_BINS} bins x (2 x 3x{F_TOK} swp + 2 scales) = {n_total} params")

optimizer = torch.optim.AdamW(
    [
        {"params": swp_params, "lr": LR_SWP},
        {"params": scale_params, "lr": LR_SCALE},
    ],
    betas=(0.9, 0.999), weight_decay=WEIGHT_DECAY, eps=1e-8,
)
lr_scheduler = torch.optim.lr_scheduler.SequentialLR(
    optimizer,
    schedulers=[
        torch.optim.lr_scheduler.LinearLR(optimizer, start_factor=0.001, end_factor=1.0, total_iters=WARMUP_UPDATES),
        torch.optim.lr_scheduler.ConstantLR(optimizer, factor=1.0, total_iters=10**9),
    ],
    milestones=[WARMUP_UPDATES],
)

prompt_embedder = WanVideoUnit_PromptEmbedder()
with torch.no_grad():
    context = torch.cat([prompt_embedder.encode_prompt(pipe, PROMPTS[s]) for s in ["ref", "mid", "obj"]])


# --------------------------------------------------------------------------
# (B) GRADIENT GATE
# --------------------------------------------------------------------------
def grad_gate(step):
    """Assert both routings receive gradient. Runs for the first few steps only."""
    gk = swap_modules[0].swp_logits.grad
    gv = swap_modules[0].swp_logits_v.grad
    gk_s = 0.0 if gk is None else float(gk.abs().sum())
    gv_s = 0.0 if gv is None else float(gv.abs().sum())
    gvs = swap_modules[0].v_logit.grad
    gvs_s = 0.0 if gvs is None else float(gvs.abs().sum())
    print(f"[grad-check step {step}] swp_logits(K)={gk_s:.3e}  "
          f"swp_logits_v(V)={gv_s:.3e}  v_logit={gvs_s:.3e}")
    if gk_s == 0.0:
        raise RuntimeError(
            "K routing receives NO gradient. The swap layer is likely detaching the "
            "weight tensor or the backbone freeze also severed the swap path.\n" + PATCH_HELP
        )
    if gv_s == 0.0:
        raise RuntimeError(
            "V routing receives NO gradient — `swp_logits_v` is not consumed by the "
            "forward pass. This is the v5 failure: V stays at softmax 0.3333 forever.\n"
            + PATCH_HELP
        )
    if gv_s < 1e-8:
        print(f"[grad-check] WARNING: V gradient is nonzero but tiny ({gv_s:.3e}). "
              f"Check for a bf16 cast upstream of the softmax, and consider raising "
              f"V_SCALE_INIT (currently {V_SCALE_INIT}).")


# --------------------------------------------------------------------------
# Training loop
# --------------------------------------------------------------------------
optimizer.zero_grad(set_to_none=True)
acc = {"loss": 0.0, "eps": 0.0, "x0": 0.0, "lpips": 0.0, "style": 0.0, "reg": 0.0}
log_path = os.path.join(OUTPUT_DIR, "loss_log.csv")
log_f = open(log_path, "a")
if log_f.tell() == 0:
    log_f.write("update,step,timestep,bin,loss,eps,x0,lpips,style,reg,"
                "mean_ref_wk,mean_ref_wv,mean_k,mean_v\n")
pbar = tqdm(range(NUM_TRAIN_STEPS), desc="Training swap params v5.1")

n_updates = 0
warned_vscale = False
warned_vstuck = False

for global_step in pbar:
    item = items[global_step % len(items)]
    clean_latents, first_frame_latents = encode_item(item)

    # High-noise-biased timestep sampling (ordering-agnostic reject-resample)
    while True:
        timestep_id = torch.randint(TIMESTEP_ID_RANGE[0], TIMESTEP_ID_RANGE[1], (1,))
        timestep = pipe.scheduler.timesteps[timestep_id].to(dtype=pipe.torch_dtype, device=pipe.device)
        if timestep.item() >= HIGH_NOISE_T or random.random() < LOW_NOISE_KEEP_P:
            break
    sigma = pipe.scheduler.sigmas[timestep_id].item()
    CURRENT_BIN[0] = timestep_to_bin(timestep.item())

    noise = torch.randn_like(clean_latents)
    noisy = pipe.scheduler.add_noise(clean_latents, noise, timestep)
    target_v = pipe.scheduler.training_target(clean_latents, noise, timestep)

    # ---- LEAK FIX (always on) ---------------------------------------------
    C_CORR = 1.5
    if random.random() < LEAK_FIX_P:
        alpha = min(1.0, C_CORR * sigma / max(1.0 - sigma, 1e-3))
        x0_input_mid = alpha * clean_latents[2:3] + (1.0 - alpha) * clean_latents[1:2]
        noisy[1:2] = pipe.scheduler.add_noise(x0_input_mid, noise[1:2], timestep)
        sigma_safe = max(sigma, 1e-3)
        eps_star = (noisy[1:2] - (1.0 - sigma_safe) * clean_latents[1:2]) / sigma_safe
        target_v[1:2] = eps_star - clean_latents[1:2]
    # -----------------------------------------------------------------------

    noisy[:, :, 0:1] = first_frame_latents   # TI2V fused first frames [ref, NEUTRALIZED, obj]

    v_pred = model_fn_wan_video(
        dit=pipe.dit,
        latents=noisy,
        timestep=timestep,
        context=context,
        fuse_vae_embedding_in_latents=True,
        use_gradient_checkpointing=True,
    )

    v_pred_mid = v_pred[1:2, :, 1:].float()
    v_tgt_mid = target_v[1:2, :, 1:].float()
    loss_eps = F.mse_loss(v_pred_mid, v_tgt_mid)

    x0_pred_mid = noisy[1:2, :, 1:].float() - sigma * v_pred_mid
    x0_mid = clean_latents[1:2, :, 1:].float()
    loss_x0 = ((1.0 - sigma) ** 2) * F.mse_loss(x0_pred_mid, x0_mid)

    x0_pred_full = torch.cat(
        [clean_latents[1:2, :, 0:1], (noisy[1:2, :, 1:] - sigma * v_pred[1:2, :, 1:])], dim=2
    ).to(pipe.torch_dtype)
    x0_gt_full = clean_latents[1:2].to(pipe.torch_dtype)

    T_lat = x0_pred_full.shape[2]
    if T_lat > 1:
        step_sz = max(1, (T_lat - 1) // LPIPS_N_FRAMES)
        lpips_idxs = list(range(1, T_lat, step_sz))[:LPIPS_N_FRAMES]
        pred_px = decode_frames_for_lpips(x0_pred_full, lpips_idxs)
        with torch.no_grad():
            gt_px = decode_frames_for_lpips(x0_gt_full, lpips_idxs)
        loss_lpips = lpips_net(pred_px.float(), gt_px.float()).mean()
        loss_style = style_loss(pred_px.float(), gt_px.float())     # texture statistics
    else:
        loss_lpips = torch.zeros((), device="cuda")
        loss_style = torch.zeros((), device="cuda")

    # per-frame obj-vs-ref margin regularizer on the K routing of the active bin
    b = CURRENT_BIN[0]
    loss_reg = sum(
        torch.clamp(m.swp_logits[b, 2, 1:] - m.swp_logits[b, 0, 1:] - OBJ_REG_MAX, min=0.0).mean()
        for m in swap_modules
    ) / len(swap_modules)

    loss = (LOSS_EPS_W * loss_eps + LOSS_X0_W * loss_x0 +
            LOSS_LPIPS_W * loss_lpips + LOSS_STYLE_W * loss_style + OBJ_REG_W * loss_reg)
    (loss / GRAD_ACCUM).backward()

    # (B) gradient gate — first few steps only, then silent.
    if global_step < GRAD_CHECK_STEPS:
        grad_gate(global_step)

    acc["loss"] += loss.item() / GRAD_ACCUM
    acc["eps"] += loss_eps.item() / GRAD_ACCUM
    acc["x0"] += loss_x0.item() / GRAD_ACCUM
    acc["lpips"] += float(loss_lpips) / GRAD_ACCUM
    acc["style"] += float(loss_style) / GRAD_ACCUM
    acc["reg"] += float(loss_reg) / GRAD_ACCUM

    if (global_step + 1) % GRAD_ACCUM == 0:
        torch.nn.utils.clip_grad_norm_(swp_params + scale_params, GRAD_CLIP)
        optimizer.step()
        lr_scheduler.step()
        optimizer.zero_grad(set_to_none=True)
        n_updates += 1
        with torch.no_grad():
            mean_ref_wk = float(torch.stack([
                torch.softmax(m.swp_logits, dim=1)[:, 0, 1:].mean() for m in swap_modules
            ]).mean())
            mean_ref_wv = float(torch.stack([
                torch.softmax(m.swp_logits_v, dim=1)[:, 0, 1:].mean() for m in swap_modules
            ]).mean())
            mean_k = float(torch.stack([torch.sigmoid(m.k_logit).mean() for m in swap_modules]).mean())
            mean_v = float(torch.stack([torch.sigmoid(m.v_logit).mean() for m in swap_modules]).mean())

        # (C) v_scale collapse warning
        if mean_v < V_SCALE_FLOOR_WARN and not warned_vscale:
            warned_vscale = True
            print(f"\n[watchdog] mean_v collapsed to {mean_v:.4f}. The V route is being "
                  f"scaled to nothing, which starves swp_logits_v of gradient. Consider "
                  f"raising V_SCALE_INIT or lowering LR_SCALE.")

        # (E) V movement watchdog
        # (E) update-60 decision gate on the V routing
        if n_updates == V_GATE_UPDATE:
            verdict = ("PASS" if mean_ref_wv >= V_GATE_MIN
                       else "FAIL-below-init" if mean_ref_wv < 1.0 / 3.0
                       else "FAIL-insufficient")
            msg = (f"\n[gate @ update {n_updates}] mean_ref_wv = {mean_ref_wv:.4f} "
                   f"(init 0.3333, threshold {V_GATE_MIN}) -> {verdict}\n"
                   f"                 mean_ref_wk = {mean_ref_wk:.4f}  "
                   f"mean_v = {mean_v:.4f}  style = {acc['style']:.2e}")
            print(msg)
            with open(os.path.join(OUTPUT_DIR, "gate_report.txt"), "w") as gf:
                gf.write(msg + "\n")
            if verdict != "PASS":
                # snapshot so the run is diagnosable without a rerun
                torch.save(
                    {"swp_logits": {m.name: m.swp_logits.detach().cpu() for m in swap_modules},
                     "swp_logits_v": {m.name: m.swp_logits_v.detach().cpu() for m in swap_modules},
                     "k_logits": {m.name: m.k_logit.detach().cpu() for m in swap_modules},
                     "v_logits": {m.name: m.v_logit.detach().cpu() for m in swap_modules},
                     "bin_edges": BIN_EDGES, "f_tok": F_TOK, "patch_t": PATCH_T,
                     "train_num_frames": NUM_FRAMES, "version": 5},
                    os.path.join(OUTPUT_DIR, "models", "swap_v5_gate60.pt"))
                if V_GATE_ABORT:
                    print("[gate] stopping. The style term is not moving V toward the "
                          "reference; more steps will not change the direction.")
                    break

        pbar.set_postfix(loss=f"{acc['loss']:.3f}", lpips=f"{acc['lpips']:.3f}",
                         style=f"{acc['style']:.1e}",
                         refV=f"{mean_ref_wv:.3f}", refK=f"{mean_ref_wk:.3f}")
        log_f.write(f"{n_updates},{global_step + 1},{timestep.item():.0f},"
                    f"{CURRENT_BIN[0]},{acc['loss']:.5f},{acc['eps']:.5f},{acc['x0']:.5f},"
                    f"{acc['lpips']:.5f},{acc['style']:.1e},{acc['reg']:.5f},"
                    f"{mean_ref_wk:.4f},{mean_ref_wv:.4f},{mean_k:.4f},{mean_v:.4f}\n")
        log_f.flush()
        acc = {k: 0.0 for k in acc}

    if (global_step + 1) % SAVE_EVERY == 0 or global_step + 1 == NUM_TRAIN_STEPS:
        ckpt = {
            "swp_logits": {m.name: m.swp_logits.detach().cpu() for m in swap_modules},       # K routing
            "swp_logits_v": {m.name: m.swp_logits_v.detach().cpu() for m in swap_modules},   # V routing
            "k_logits": {m.name: m.k_logit.detach().cpu() for m in swap_modules},
            "v_logits": {m.name: m.v_logit.detach().cpu() for m in swap_modules},
            "bin_edges": BIN_EDGES,
            "f_tok": F_TOK,
            "patch_t": PATCH_T,
            "train_num_frames": NUM_FRAMES,
            "version": 5,
        }
        path = os.path.join(OUTPUT_DIR, "models", f"swap_v5_step_{global_step + 1}.pt")
        torch.save(ckpt, path)
        resolved = {}
        for m in swap_modules:
            resolved[m.name] = {
                f"bin{bi}": {
                    "k_scale": round(torch.sigmoid(m.k_logit.detach()[bi]).item(), 4),
                    "v_scale": round(torch.sigmoid(m.v_logit.detach()[bi]).item(), 4),
                    "swp_k_frames": [
                        [round(x, 3) for x in torch.softmax(m.swp_logits.detach()[bi], dim=0)[:, fi].cpu().tolist()]
                        for fi in range(F_TOK)
                    ],
                    "swp_v_frames": [
                        [round(x, 3) for x in torch.softmax(m.swp_logits_v.detach()[bi], dim=0)[:, fi].cpu().tolist()]
                        for fi in range(F_TOK)
                    ],
                }
                for bi in range(N_BINS)
            }
        with open(path.replace(".pt", ".json"), "w") as f:
            json.dump(resolved, f, indent=2)
        print(f"\nSaved {path}")

print("""
Done.

INFERENCE: add a 'learned_kv' routing branch to the layer pre-hook:
      module.swp     = softmax(ckpt.swp_logits[name][bin])    (+frame-0 anchor)
      module.swp_v   = softmax(ckpt.swp_logits_v[name][bin])  (+frame-0 anchor)
      module.k_scale = sigmoid(ckpt.k_logits[name][bin])
      module.v_scale = sigmoid(ckpt.v_logits[name][bin])
and use the NEUTRALIZED conditioning image (the training anchor transform),
NOT the texture-pasted one -- the texture must now come from the learned V<-ref
routing. Watch mean_ref_wv in the CSV: THAT is the number that must climb.
""")