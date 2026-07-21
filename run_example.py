import os

import torch
from diffsynth.pipelines.wan_video import ModelConfig, WanVideoPipeline
from diffsynth.utils.data import save_video
from PIL import Image

os.environ["DIFFSYNTH_MODEL_BASE_PATH"] = "/data/modelscope"

# CPU offload for T5, VAE, CLIP (saves VRAM without the huge disk IO penalty)
base_vram_config = {
    "offload_dtype": torch.bfloat16,
    "offload_device": "cpu",
    "onload_dtype": torch.bfloat16,
    "onload_device": "cpu",
    "preparing_dtype": torch.bfloat16,
    "preparing_device": "cuda",
    "computation_dtype": torch.bfloat16,
    "computation_device": "cuda",
}

# FP8 config + CPU offload for the DiT to drastically save VRAM (14GB -> 7GB)
dit_vram_config = {
    "offload_dtype": torch.float8_e4m3fn,
    "offload_device": "cpu",
    "onload_dtype": torch.float8_e4m3fn,
    "onload_device": "cpu",
    "preparing_dtype": torch.float8_e4m3fn,  # Prepare in FP8
    "preparing_device": "cuda",
    "computation_dtype": torch.bfloat16,  # Compute in BF16
    "computation_device": "cuda",
}

print("Loading pipeline...")
pipe = WanVideoPipeline.from_pretrained(
    torch_dtype=torch.bfloat16,
    device="cuda",
    model_configs=[
        ModelConfig(
            model_id="Wan-AI/Wan2.1-I2V-14B-480P",
            origin_file_pattern="diffusion_pytorch_model*.safetensors",
            **dit_vram_config,
        ),
        ModelConfig(
            model_id="Wan-AI/Wan2.1-I2V-14B-480P",
            origin_file_pattern="models_t5_umt5-xxl-enc-bf16.pth",
            **base_vram_config,
        ),
        ModelConfig(model_id="Wan-AI/Wan2.1-I2V-14B-480P", origin_file_pattern="Wan2.1_VAE.pth", **base_vram_config),
        ModelConfig(
            model_id="Wan-AI/Wan2.1-I2V-14B-480P",
            origin_file_pattern="models_clip_open-clip-xlm-roberta-large-vit-huge-14.pth",
            **base_vram_config,
        ),
    ],
    tokenizer_config=ModelConfig(model_id="Wan-AI/Wan2.1-T2V-1.3B", origin_file_pattern="google/umt5-xxl/"),
    vram_limit=torch.cuda.mem_get_info("cuda")[1] / (1024**3) - 2,  # Keep the limit but with much smaller footprint!
)

print("Loading image...")
image = Image.open("examples/i2v_input.JPG")  # Was data/...

prompt = "Summer beach vacation style, a white cat wearing sunglasses sits on a surfboard. The fluffy-furred feline gazes directly at the camera with a relaxed expression. Blurred beach scenery forms the background featuring crystal-clear waters, distant green hills, and a blue sky dotted with white clouds. The cat assumes a naturally relaxed posture, as if savoring the sea breeze and warm sunlight. A close-up shot highlights the feline's intricate details and the refreshing atmosphere of the seaside."
negative_prompt = "Bright tones, overexposed, static, blurred details, subtitles, style, works, paintings, images, static, overall gray, worst quality, low quality, JPEG compression residue, ugly, incomplete, extra fingers, poorly drawn hands, poorly drawn faces, deformed, disfigured, misshapen limbs, fused fingers, still picture, messy background, three legs, many people in the background, walking backwards"

print("Generating video...")
video = pipe(
    prompt=prompt,
    negative_prompt=negative_prompt,
    input_image=image,
    seed=0,
    tiled=True,
)

print("Saving...")
save_video(video, "cat_surfboard_output.mp4", fps=15, quality=5)
