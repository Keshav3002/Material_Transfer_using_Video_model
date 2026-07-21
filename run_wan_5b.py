import json
import os
import time

import torch
import tqdm
from diffsynth.pipelines.wan_video import ModelConfig, WanVideoPipeline
from diffsynth.utils.data import save_video
from PIL import Image
from transformers import BlipForConditionalGeneration, BlipProcessor

os.environ["MODELSCOPE_CACHE"] = "/data/modelscope"
os.environ["DIFFSYNTH_MODEL_BASE_PATH"] = "/data/modelscope"

# We keep everything securely on the GPU via native configuration since we have 32GB of VRAM!
print("Loading 5B pipeline...")
pipe = WanVideoPipeline.from_pretrained(
    torch_dtype=torch.bfloat16,
    device="cuda",
    model_configs=[
        ModelConfig(model_id="Wan-AI/Wan2.2-TI2V-5B", origin_file_pattern="models_t5_umt5-xxl-enc-bf16.pth"),
        # All models use no offload - stays pinned to GPU for maximum speed
        ModelConfig(model_id="Wan-AI/Wan2.2-TI2V-5B", origin_file_pattern="diffusion_pytorch_model*.safetensors"),
        ModelConfig(model_id="Wan-AI/Wan2.2-TI2V-5B", origin_file_pattern="Wan2.2_VAE.pth"),
    ],
    tokenizer_config=ModelConfig(model_id="Wan-AI/Wan2.1-T2V-1.3B", origin_file_pattern="google/umt5-xxl/"),
)

for name, module in pipe.dit.named_modules():
    if name.endswith("self_attn"):
        module.name = name

print("Loading image...")
# Ensure dimensions are compatible (typically multiples of 16 for Wan)


# image_paths = [
#     "/home/hubert/projects/mvpbr/outputs/eccv_real/ours/gold_heart_statue_person_elev0_distance2.0_fov0.5/ref/000.png",
#     # None,
#     "/home/hubert/projects/mvpbr/outputs/eccv_real/ours/gold_heart_statue_person_elev0_distance2.0_fov0.5/obj/000.png",
#     "/home/hubert/projects/mvpbr/outputs/eccv_real/ours/gold_heart_statue_person_elev0_distance2.0_fov0.5/obj/000.png",
# ]
image_paths = [
    "/home/keshav/FROMAT/mvpbr-main/outputs/test_rebuttal/test/None/acg_wood_floor_060_b44b22671b464574be1342b2f21d98ce_elev10_input_rot12_kiara_1_dawn_4k_orbit/ref/016.png",
    # None,
    "/home/keshav/FROMAT/mvpbr-main/outputs/test_rebuttal/test/None/acg_metal_047_a_4fa07174c5bb4dfe83f4f0a2ef255c88_elev10_input_rot12_kiara_1_dawn_4k_orbit/obj/016.png",
    "/home/keshav/FROMAT/mvpbr-main/outputs/test_rebuttal/test/None/acg_metal_047_a_4fa07174c5bb4dfe83f4f0a2ef255c88_elev10_input_rot12_kiara_1_dawn_4k_orbit/pred/016.png",
]


input_images = []
for image_path in image_paths:
    if image_path is None:
        input_images.append(None)
        continue
    input_image = Image.open(image_path).convert("RGB").resize((704, 704))
    input_images.append(input_image)


# run blip on images to describe

print("Loading BLIP model...")
blip_processor = BlipProcessor.from_pretrained("Salesforce/blip-image-captioning-large")
blip_model = BlipForConditionalGeneration.from_pretrained(
    "Salesforce/blip-image-captioning-large", torch_dtype=torch.float16
).to("cuda")

print("Generating descriptions with BLIP...")
generated_prompts = []
for i, img in enumerate(input_images):
    if img is None:
        generated_prompts.append("")
        print(f"Image {i} prompt: {generated_prompts[-1]}")
        continue
    # BLIP works best with original images, but resized ones are fine too
    inputs = blip_processor(img, return_tensors="pt").to("cuda", torch.float16)

    with torch.no_grad():
        out = blip_model.generate(**inputs, max_new_tokens=75)

    description = blip_processor.decode(out[0], skip_special_tokens=True)

    # Combine the object description with the orbital camera instructions you want
    full_prompt = (
        f"A full 360 degree orbital camera rotating super fast to the right around {description}. "
        "Photorealistic, 3D rendering, high glossy reflection, cinematic studio lighting."
    )
    generated_prompts.append(full_prompt)
    print(f"Image {i} prompt: {full_prompt}")


generated_prompts[1] = generated_prompts[0] + generated_prompts[2]


# TODO:
# mid prompt combination of both?
# CFG on mid higher?
# when no swapping just prompt - pure noise


# (Optional) Free VRAM if you are tight on memory before running the video pipeline
del blip_model
del blip_processor
torch.cuda.empty_cache()


for run_id in tqdm.tqdm(range(20), desc="Generating videos"):

    keep_strength = torch.rand(1).item()
    # minimum 0.2, maximum 0.8
    keep_strength = max(0.2, min(0.8, keep_strength))

    rand_val = torch.randint(0, 3, (1,)).item()

    for name, module in pipe.dit.named_modules():
        if name.endswith("self_attn"):
            module.swp = [0.0, 0.0, 0.0]
            keep = torch.rand(1).item() < keep_strength

            if keep:
                rand_val = rand_val
            else:
                rand_val = torch.randint(0, 3, (1,)).item()

            module.swp[rand_val] = 1.0

    videos = pipe(
        prompts=generated_prompts,
        negative_prompt="blur, low quality, static, deformed, ugly, flat, bad lighting, text, watermark, bad proportions, unnatural movement, jittery camera",
        input_images=input_images,
        height=704,
        width=704,
        num_frames=121,  # Matches standard length
        seed=0,
    )

    date_str = time.strftime("%Y%m%d")
    time_str = time.strftime("%H%M%S")

    output_dir = f"outputs/wan_5b_test_night_walker/{run_id:04d}_{date_str}_{time_str}"
    os.makedirs(output_dir, exist_ok=True)

    config = {}
    for name, module in pipe.dit.named_modules():
        if name.endswith("self_attn"):
            config[module.name] = module.swp

    with open(f"{output_dir}/config.json", "w") as f:
        json.dump(config, f, indent=4)

    save_video(videos[1], f"{output_dir}/vid_mid.mp4", fps=25, quality=5)


# print("Saving video...")
# for i, video in enumerate(videos):
#     save_video(video, f"{output_dir}/vid{i}.mp4", fps=25, quality=5)
