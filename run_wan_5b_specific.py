import json
import os
import time

import torch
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


image_paths = [
    "/home/hubert/projects/mvpbr/outputs/eccv_real/ours/gold_heart_statue_person_elev0_distance2.0_fov0.5/ref/000.png",
    None,
    "/home/hubert/projects/mvpbr/outputs/eccv_real/ours/gold_heart_statue_person_elev0_distance2.0_fov0.5/obj/000.png",
    # "/home/hubert/projects/mvpbr/outputs/eccv_real/ours/gold_heart_statue_person_elev0_distance2.0_fov0.5/obj/000.png",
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


# (Optional) Free VRAM if you are tight on memory before running the video pipeline
del blip_model
del blip_processor
torch.cuda.empty_cache()



## run repeat from here 

swp_config = [
    [1.0,0.0,0.0], 
    [1.0,0.0,0.0],
    [0.0,0.0,1.0],
    [0.0,0.0,1.0],
    [0.0,0.0,1.0],

    [0.0,0.0,1.0],
    [0.0,0.0,1.0],
    [0.0,0.0,1.0],
    [0.0,0.0,1.0],
    [0.0,0.0,1.0],
    
    [0.0,0.0,1.0],
    [0.0,0.0,1.0],
    [0.0,0.0,1.0],
    [0.0,0.0,1.0],
    [0.0,0.0,1.0],

    [0.0,0.0,1.0],
    [0.0,0.0,1.0],
    [0.0,0.0,1.0],
    [0.0,0.0,1.0],
    [0.0,0.0,1.0],

    [0.0,0.0,1.0],
    [0.0,0.0,1.0],
    [0.0,0.0,1.0],
    [0.0,0.0,1.0],
    [0.0,0.0,1.0],

    [0.0,0.0,1.0],
    [0.0,0.0,1.0],
    [0.0,0.0,1.0],
    [1.0,0.0,0.0],
    [1.0,0.0,0.0],
]


layer = 0
for name, module in pipe.dit.named_modules():
    if name.endswith("self_attn"):
        module.swp = swp_config[layer]
        layer += 1

videos = pipe(
    prompts=generated_prompts,
    negative_prompt="blur, low quality, static, deformed, ugly, flat, bad lighting, text, watermark, bad proportions, unnatural movement, jittery camera",
    input_images=input_images,
    # end_images=end_images,
    reference_frames_path = "/home/hubert/projects/mvpbr/outputs/eccv_real/ours/sweater_clay_elev10_distance2.0_fov0.7/ref/",
    object_frames_path = "/home/hubert/projects/mvpbr/outputs/eccv_real/ours/sweater_clay_elev10_distance2.0_fov0.7/obj/",
    height=704,
    width=704,
    num_frames=21,  # Matches standard length
    seed=21,
    num_inference_steps=30,
    cfg_scales=[5.0, 5.0, 5.0],
    swap_range=(0.0, 0.5),
    )

date_str = time.strftime("%Y%m%d")
time_str = time.strftime("%H%M%S")

output_dir = f"outputs/wan_5b_manual/{date_str}_{time_str}"
os.makedirs(output_dir, exist_ok=True)

config = {}
for name, module in pipe.dit.named_modules():
    if name.endswith("self_attn"):
        config[module.name] = module.swp

with open(f"{output_dir}/config.json", "w") as f:
    json.dump(config, f, indent=4)

save_video(videos[1], f"{output_dir}/vid_mid.mp4", fps=25, quality=5)

