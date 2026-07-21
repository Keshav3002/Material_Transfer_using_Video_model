# import math
# from typing import Optional, Tuple

# import torch
# import torch.nn as nn
# import torch.nn.functional as F
# from einops import rearrange

# from ..core.gradient import gradient_checkpoint_forward
# from .wan_video_camera_controller import SimpleAdapter
# from .wantodance import WanToDanceMusicEncoderLayer, WanToDanceRotaryEmbedding

# try:
#     import flash_attn_interface

#     FLASH_ATTN_3_AVAILABLE = True
# except ModuleNotFoundError:
#     FLASH_ATTN_3_AVAILABLE = False

# try:
#     import flash_attn

#     FLASH_ATTN_2_AVAILABLE = True
# except ModuleNotFoundError:
#     FLASH_ATTN_2_AVAILABLE = False

# try:
#     from sageattention import sageattn

#     SAGE_ATTN_AVAILABLE = True
# except ModuleNotFoundError:
#     SAGE_ATTN_AVAILABLE = False


# def flash_attention_old(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, num_heads: int, compatibility_mode=False):
#     if compatibility_mode:
#         q = rearrange(q, "b s (n d) -> b n s d", n=num_heads)
#         k = rearrange(k, "b s (n d) -> b n s d", n=num_heads)
#         v = rearrange(v, "b s (n d) -> b n s d", n=num_heads)
#         x = F.scaled_dot_product_attention(q, k, v)
#         x = rearrange(x, "b n s d -> b s (n d)", n=num_heads)
#     elif FLASH_ATTN_3_AVAILABLE:
#         q = rearrange(q, "b s (n d) -> b s n d", n=num_heads)
#         k = rearrange(k, "b s (n d) -> b s n d", n=num_heads)
#         v = rearrange(v, "b s (n d) -> b s n d", n=num_heads)
#         x = flash_attn_interface.flash_attn_func(q, k, v)
#         if isinstance(x, tuple):
#             x = x[0]
#         x = rearrange(x, "b s n d -> b s (n d)", n=num_heads)
#     elif FLASH_ATTN_2_AVAILABLE:
#         q = rearrange(q, "b s (n d) -> b s n d", n=num_heads)
#         k = rearrange(k, "b s (n d) -> b s n d", n=num_heads)
#         v = rearrange(v, "b s (n d) -> b s n d", n=num_heads)
#         x = flash_attn.flash_attn_func(q, k, v)
#         x = rearrange(x, "b s n d -> b s (n d)", n=num_heads)
#     elif SAGE_ATTN_AVAILABLE:
#         q = rearrange(q, "b s (n d) -> b n s d", n=num_heads)
#         k = rearrange(k, "b s (n d) -> b n s d", n=num_heads)
#         v = rearrange(v, "b s (n d) -> b n s d", n=num_heads)
#         x = sageattn(q, k, v)
#         x = rearrange(x, "b n s d -> b s (n d)", n=num_heads)
#     else:
#         q = rearrange(q, "b s (n d) -> b n s d", n=num_heads)
#         k = rearrange(k, "b s (n d) -> b n s d", n=num_heads)
#         v = rearrange(v, "b s (n d) -> b n s d", n=num_heads)
#         x = F.scaled_dot_product_attention(q, k, v)
#         x = rearrange(x, "b n s d -> b s (n d)", n=num_heads)
#     return x


# def flash_attention(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, num_heads: int, compatibility_mode=False, swp=[0.0, 1.0, 0.0], name=None, enable=False):
#     q = rearrange(q, "b s (n d) -> b n s d", n=num_heads)
#     k = rearrange(k, "b s (n d) -> b n s d", n=num_heads)
#     v = rearrange(v, "b s (n d) -> b n s d", n=num_heads)
#     # print(f"[ATTN] enable={enable} name={name}")   # <-- add this


#     # print(name, k.shape)

#     if enable:
#         k = swap_attention(k, swp, scale=0.3) # V-ONLY: keep K native so attention geometry
#                                       # (where each query looks) stays the object's own
#         # print(k.flatten()[:10])  # first 10 elements
#         v = swap_attention(v, swp)
#         # print(v.flatten()[:10])
#         # q = swap_attention(q, swp)

#     x = F.scaled_dot_product_attention(q, k, v)
#     x = rearrange(x, "b n s d -> b s (n d)", n=num_heads)
#     return x


# def modulate(x: torch.Tensor, shift: torch.Tensor, scale: torch.Tensor):
#     return x * (1 + scale) + shift


# def sinusoidal_embedding_1d(dim, position):
#     sinusoid = torch.outer(
#         position.type(torch.float64),
#         torch.pow(10000, -torch.arange(dim // 2, dtype=torch.float64, device=position.device).div(dim // 2)),
#     )
#     x = torch.cat([torch.cos(sinusoid), torch.sin(sinusoid)], dim=1)
#     return x.to(position.dtype)


# def precompute_freqs_cis_3d(dim: int, end: int = 1024, theta: float = 10000.0):
#     # 3d rope precompute
#     f_freqs_cis = precompute_freqs_cis(dim - 2 * (dim // 3), end, theta)
#     h_freqs_cis = precompute_freqs_cis(dim // 3, end, theta)
#     w_freqs_cis = precompute_freqs_cis(dim // 3, end, theta)
#     return f_freqs_cis, h_freqs_cis, w_freqs_cis


# def precompute_freqs_cis(dim: int, end: int = 1024, theta: float = 10000.0):
#     # 1d rope precompute
#     freqs = 1.0 / (theta ** (torch.arange(0, dim, 2)[: (dim // 2)].double() / dim))
#     freqs = torch.outer(torch.arange(end, device=freqs.device), freqs)
#     freqs_cis = torch.polar(torch.ones_like(freqs), freqs)  # complex64
#     return freqs_cis


# def rope_apply(x, freqs, num_heads):
#     x = rearrange(x, "b s (n d) -> b s n d", n=num_heads)
#     x_out = torch.view_as_complex(x.to(torch.float64).reshape(x.shape[0], x.shape[1], x.shape[2], -1, 2))
#     freqs = freqs.to(torch.complex64) if freqs.device.type == "npu" else freqs
#     x_out = torch.view_as_real(x_out * freqs).flatten(2)
#     return x_out.to(x.dtype)


# def set_to_torch_norm(models):
#     for model in models:
#         for module in model.modules():
#             if isinstance(module, RMSNorm):
#                 module.use_torch_norm = True


# class RMSNorm(nn.Module):
#     def __init__(self, dim, eps=1e-5):
#         super().__init__()
#         self.eps = eps
#         self.weight = nn.Parameter(torch.ones(dim))
#         self.use_torch_norm = False
#         self.normalized_shape = (dim,)

#     def norm(self, x):
#         return x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.eps)

#     def forward(self, x):
#         dtype = x.dtype
#         if self.use_torch_norm:
#             return F.rms_norm(x, self.normalized_shape, self.weight, self.eps)
#         else:
#             return self.norm(x.float()).to(dtype) * self.weight


# class AttentionModule(nn.Module):
#     def __init__(self, num_heads):
#         super().__init__()
#         self.num_heads = num_heads
#         self.swp = [0.0, 1.0, 0.0]
#         self.name = None
#         self.swapping_enabled = False


#     def forward(self, q, k, v):
#         x = flash_attention(q=q, k=k, v=v, num_heads=self.num_heads, swp=self.swp, name=self.name, enable=self.swapping_enabled)
#         return x


# _swap_debug_done = set()

# # def swap_attention(att, swp):
# #     # print(f"[SWAP] enabled, swp={[round(float(x),3) for x in swp]}")
# #     key = (tuple(float(x) for x in swp), att.shape[0])
# #     if key not in _swap_debug_done:
# #         _swap_debug_done.add(key)
# #         print(f"[SWAP] batch={att.shape[0]} swp={[round(float(x),3) for x in swp]}")
# #     ref_w, mid_w, obj_w = swp
# #     ref_att, mid_att, obj_att = att.chunk(3)
# #     att = torch.cat([ref_att, ref_att * ref_w + mid_att * mid_w + obj_att * obj_w, obj_att])
# #     return att

# # def swap_attention(att, swp, scale=1.0):
# #     if scale < 1.0:
# #         ref_w, mid_w, obj_w = swp
# #         ref_att, mid_att, obj_att = att.chunk(3)
# #         swapped_mid = ref_att * ref_w + mid_att * mid_w + obj_att * obj_w
# #         blended_mid = scale * swapped_mid + (1.0 - scale) * mid_att   # partial
# #         return torch.cat([ref_att, blended_mid, obj_att])
# #     # scale == 1.0: original full swap
# #     ref_w, mid_w, obj_w = swp
# #     ref_att, mid_att, obj_att = att.chunk(3)
# #     return torch.cat([ref_att, ref_att * ref_w + mid_att * mid_w + obj_att * obj_w, obj_att])


# def swap_attention(att, swp, t_lat):            # swp: [3, T], att: [3, n, S, d]
#     ref, mid, obj = att.chunk(3)
#     b, n, S, d = mid.shape
#     hw = S // t_lat
#     w = swp.view(3, 1, t_lat, 1, 1)
#     mix = (ref.view(1, n, t_lat, hw, d) * w[0]
#          + mid.view(1, n, t_lat, hw, d) * w[1]
#          + obj.view(1, n, t_lat, hw, d) * w[2]).view(1, n, S, d)
#     return torch.cat([ref, mix, obj])


# class SelfAttention(nn.Module):
#     def __init__(self, dim: int, num_heads: int, eps: float = 1e-6):
#         super().__init__()
#         self.dim = dim
#         self.num_heads = num_heads
#         self.head_dim = dim // num_heads

#         self.q = nn.Linear(dim, dim)
#         self.k = nn.Linear(dim, dim)
#         self.v = nn.Linear(dim, dim)
#         self.o = nn.Linear(dim, dim)
#         self.norm_q = RMSNorm(dim, eps=eps)
#         self.norm_k = RMSNorm(dim, eps=eps)

#         self.attn = AttentionModule(self.num_heads)

#         self.name = None

#     def forward(self, x, freqs):
#         q = self.norm_q(self.q(x))
#         k = self.norm_k(self.k(x))
#         v = self.v(x)
#         q = rope_apply(q, freqs, self.num_heads)
#         k = rope_apply(k, freqs, self.num_heads)

#         # k, v = swap_attention(k, v, self.swp)

#         x = self.attn(q, k, v)
#         out = self.o(x)

#         return out


# SELF_ATTENTION_LAYERS = [
#     "blocks.0.self_attn",
#     "blocks.1.self_attn",
#     "blocks.2.self_attn",
#     "blocks.3.self_attn",
#     "blocks.4.self_attn",
#     "blocks.5.self_attn",
#     "blocks.6.self_attn",
#     "blocks.7.self_attn",
#     "blocks.8.self_attn",
#     "blocks.9.self_attn",
#     "blocks.10.self_attn",
#     "blocks.11.self_attn",
#     "blocks.12.self_attn",
#     "blocks.13.self_attn",
#     "blocks.14.self_attn",
#     "blocks.15.self_attn",
#     "blocks.16.self_attn",
#     "blocks.17.self_attn",
#     "blocks.18.self_attn",
#     "blocks.19.self_attn",
#     "blocks.20.self_attn",
#     "blocks.21.self_attn",
#     "blocks.22.self_attn",
#     "blocks.23.self_attn",
#     "blocks.24.self_attn",
#     "blocks.25.self_attn",
#     "blocks.26.self_attn",
#     "blocks.27.self_attn",
#     "blocks.28.self_attn",
#     "blocks.29.self_attn",
# ]

# # SWAP_SETUP = {
# #     "blocks.0.self_attn": [1.0, 0.0, 0.0],
# #     "blocks.1.self_attn": [1.0, 0.0, 0.0],
# #     "blocks.2.self_attn": [1.0, 0.0, 0.0],
# #     "blocks.3.self_attn": [1.0, 0.0, 0.0],
# #     "blocks.4.self_attn": [1.0, 0.0, 0.0],

# #     "blocks.5.self_attn": [0.0, 1.0, 0.0],
# #     "blocks.6.self_attn": [0.0, 1.0, 0.0],
# #     "blocks.7.self_attn": [0.0, 1.0, 0.0],
# #     "blocks.8.self_attn": [0.0, 1.0, 0.0],
# #     "blocks.9.self_attn": [0.0, 1.0, 0.0],

# #     "blocks.10.self_attn": [0.0, 0.0, 1.0],
# #     "blocks.11.self_attn": [0.0, 0.0, 1.0],
# #     "blocks.12.self_attn": [0.0, 0.0, 1.0],
# #     "blocks.13.self_attn": [0.0, 0.0, 1.0],
# #     "blocks.14.self_attn": [0.0, 0.0, 1.0],

# #     "blocks.15.self_attn": [0.0, 1.0, 0.0],
# #     "blocks.16.self_attn": [0.0, 1.0, 0.0],
# #     "blocks.17.self_attn": [0.0, 1.0, 0.0],
# #     "blocks.18.self_attn": [0.0, 1.0, 0.0],
# #     "blocks.19.self_attn": [0.0, 1.0, 0.0],

# #     "blocks.20.self_attn": [0.0, 0.0, 1.0],
# #     "blocks.21.self_attn": [0.0, 0.0, 1.0],
# #     "blocks.22.self_attn": [0.0, 0.0, 1.0],
# #     "blocks.23.self_attn": [0.0, 0.0, 1.0],
# #     "blocks.24.self_attn": [0.0, 0.0, 1.0],

# #     "blocks.25.self_attn": [1.0, 0.0, 0.0],
# #     "blocks.26.self_attn": [1.0, 0.0, 0.0],
# #     "blocks.27.self_attn": [1.0, 0.0, 0.0],
# #     "blocks.28.self_attn": [1.0, 0.0, 0.0],
# #     "blocks.29.self_attn": [1.0, 0.0, 0.0],
# # }


# # blocks.0.self_attn torch.Size([3, 3388, 3072]) after rope torch.Size([3, 3388, 3072]) after attn torch.Size([3, 3388, 3072])
# # blocks.1.self_attn torch.Size([3, 3388, 3072]) after rope torch.Size([3, 3388, 3072]) after attn torch.Size([3, 3388, 3072])
# # blocks.2.self_attn torch.Size([3, 3388, 3072]) after rope torch.Size([3, 3388, 3072]) after attn torch.Size([3, 3388, 3072])
# # blocks.3.self_attn torch.Size([3, 3388, 3072]) after rope torch.Size([3, 3388, 3072]) after attn torch.Size([3, 3388, 3072])
# # blocks.4.self_attn torch.Size([3, 3388, 3072]) after rope torch.Size([3, 3388, 3072]) after attn torch.Size([3, 3388, 3072])
# # blocks.5.self_attn torch.Size([3, 3388, 3072]) after rope torch.Size([3, 3388, 3072]) after attn torch.Size([3, 3388, 3072])
# # blocks.6.self_attn torch.Size([3, 3388, 3072]) after rope torch.Size([3, 3388, 3072]) after attn torch.Size([3, 3388, 3072])
# # blocks.7.self_attn torch.Size([3, 3388, 3072]) after rope torch.Size([3, 3388, 3072]) after attn torch.Size([3, 3388, 3072])
# # blocks.8.self_attn torch.Size([3, 3388, 3072]) after rope torch.Size([3, 3388, 3072]) after attn torch.Size([3, 3388, 3072])
# # blocks.9.self_attn torch.Size([3, 3388, 3072]) after rope torch.Size([3, 3388, 3072]) after attn torch.Size([3, 3388, 3072])
# # blocks.10.self_attn torch.Size([3, 3388, 3072]) after rope torch.Size([3, 3388, 3072]) after attn torch.Size([3, 3388, 3072])
# # blocks.11.self_attn torch.Size([3, 3388, 3072]) after rope torch.Size([3, 3388, 3072]) after attn torch.Size([3, 3388, 3072])
# # blocks.12.self_attn torch.Size([3, 3388, 3072]) after rope torch.Size([3, 3388, 3072]) after attn torch.Size([3, 3388, 3072])
# # blocks.13.self_attn torch.Size([3, 3388, 3072]) after rope torch.Size([3, 3388, 3072]) after attn torch.Size([3, 3388, 3072])
# # blocks.14.self_attn torch.Size([3, 3388, 3072]) after rope torch.Size([3, 3388, 3072]) after attn torch.Size([3, 3388, 3072])
# # blocks.15.self_attn torch.Size([3, 3388, 3072]) after rope torch.Size([3, 3388, 3072]) after attn torch.Size([3, 3388, 3072])
# # blocks.16.self_attn torch.Size([3, 3388, 3072]) after rope torch.Size([3, 3388, 3072]) after attn torch.Size([3, 3388, 3072])
# # blocks.17.self_attn torch.Size([3, 3388, 3072]) after rope torch.Size([3, 3388, 3072]) after attn torch.Size([3, 3388, 3072])
# # blocks.18.self_attn torch.Size([3, 3388, 3072]) after rope torch.Size([3, 3388, 3072]) after attn torch.Size([3, 3388, 3072])
# # blocks.19.self_attn torch.Size([3, 3388, 3072]) after rope torch.Size([3, 3388, 3072]) after attn torch.Size([3, 3388, 3072])
# # blocks.20.self_attn torch.Size([3, 3388, 3072]) after rope torch.Size([3, 3388, 3072]) after attn torch.Size([3, 3388, 3072])
# # blocks.21.self_attn torch.Size([3, 3388, 3072]) after rope torch.Size([3, 3388, 3072]) after attn torch.Size([3, 3388, 3072])
# # blocks.22.self_attn torch.Size([3, 3388, 3072]) after rope torch.Size([3, 3388, 3072]) after attn torch.Size([3, 3388, 3072])
# # blocks.23.self_attn torch.Size([3, 3388, 3072]) after rope torch.Size([3, 3388, 3072]) after attn torch.Size([3, 3388, 3072])
# # blocks.24.self_attn torch.Size([3, 3388, 3072]) after rope torch.Size([3, 3388, 3072]) after attn torch.Size([3, 3388, 3072])
# # blocks.25.self_attn torch.Size([3, 3388, 3072]) after rope torch.Size([3, 3388, 3072]) after attn torch.Size([3, 3388, 3072])
# # blocks.26.self_attn torch.Size([3, 3388, 3072]) after rope torch.Size([3, 3388, 3072]) after attn torch.Size([3, 3388, 3072])
# # blocks.27.self_attn torch.Size([3, 3388, 3072]) after rope torch.Size([3, 3388, 3072]) after attn torch.Size([3, 3388, 3072])
# # blocks.28.self_attn torch.Size([3, 3388, 3072]) after rope torch.Size([3, 3388, 3072]) after attn torch.Size([3, 3388, 3072])


# class CrossAttention(nn.Module):
#     def __init__(self, dim: int, num_heads: int, eps: float = 1e-6, has_image_input: bool = False):
#         super().__init__()
#         self.dim = dim
#         self.num_heads = num_heads
#         self.head_dim = dim // num_heads

#         self.q = nn.Linear(dim, dim)
#         self.k = nn.Linear(dim, dim)
#         self.v = nn.Linear(dim, dim)
#         self.o = nn.Linear(dim, dim)
#         self.norm_q = RMSNorm(dim, eps=eps)
#         self.norm_k = RMSNorm(dim, eps=eps)
#         self.has_image_input = has_image_input
#         if has_image_input:
#             self.k_img = nn.Linear(dim, dim)
#             self.v_img = nn.Linear(dim, dim)
#             self.norm_k_img = RMSNorm(dim, eps=eps)

#         self.attn = AttentionModule(self.num_heads)

#     def forward(self, x: torch.Tensor, y: torch.Tensor):
#         if self.has_image_input:
#             img = y[:, :257]
#             ctx = y[:, 257:]
#         else:
#             ctx = y
#         q = self.norm_q(self.q(x))
#         k = self.norm_k(self.k(ctx))
#         v = self.v(ctx)
#         x = self.attn(q, k, v)
#         if self.has_image_input:
#             k_img = self.norm_k_img(self.k_img(img))
#             v_img = self.v_img(img)
#             y = flash_attention(q, k_img, v_img, num_heads=self.num_heads)
#             x = x + y
#         return self.o(x)


# class GateModule(nn.Module):
#     def __init__(
#         self,
#     ):
#         super().__init__()

#     def forward(self, x, gate, residual):
#         return x + gate * residual


# class DiTBlock(nn.Module):
#     def __init__(self, has_image_input: bool, dim: int, num_heads: int, ffn_dim: int, eps: float = 1e-6):
#         super().__init__()
#         self.dim = dim
#         self.num_heads = num_heads
#         self.ffn_dim = ffn_dim

#         self.self_attn = SelfAttention(dim, num_heads, eps)
#         self.cross_attn = CrossAttention(dim, num_heads, eps, has_image_input=has_image_input)
#         self.norm1 = nn.LayerNorm(dim, eps=eps, elementwise_affine=False)
#         self.norm2 = nn.LayerNorm(dim, eps=eps, elementwise_affine=False)
#         self.norm3 = nn.LayerNorm(dim, eps=eps)
#         self.ffn = nn.Sequential(nn.Linear(dim, ffn_dim), nn.GELU(approximate="tanh"), nn.Linear(ffn_dim, dim))
#         self.modulation = nn.Parameter(torch.randn(1, 6, dim) / dim**0.5)
#         self.gate = GateModule()

#     def forward(self, x, context, t_mod, freqs):
#         has_seq = len(t_mod.shape) == 4
#         chunk_dim = 2 if has_seq else 1
#         # msa: multi-head self-attention  mlp: multi-layer perceptron
#         shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = (
#             self.modulation.to(dtype=t_mod.dtype, device=t_mod.device) + t_mod
#         ).chunk(6, dim=chunk_dim)
#         if has_seq:
#             shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = (
#                 shift_msa.squeeze(2),
#                 scale_msa.squeeze(2),
#                 gate_msa.squeeze(2),
#                 shift_mlp.squeeze(2),
#                 scale_mlp.squeeze(2),
#                 gate_mlp.squeeze(2),
#             )
#         input_x = modulate(self.norm1(x), shift_msa, scale_msa)
#         x = self.gate(x, gate_msa, self.self_attn(input_x, freqs))
#         x = x + self.cross_attn(self.norm3(x), context)
#         input_x = modulate(self.norm2(x), shift_mlp, scale_mlp)
#         x = self.gate(x, gate_mlp, self.ffn(input_x))
#         return x


# class MLP(torch.nn.Module):
#     def __init__(self, in_dim, out_dim, has_pos_emb=False):
#         super().__init__()
#         self.proj = torch.nn.Sequential(
#             nn.LayerNorm(in_dim),
#             nn.Linear(in_dim, in_dim),
#             nn.GELU(),
#             nn.Linear(in_dim, out_dim),
#             nn.LayerNorm(out_dim),
#         )
#         self.has_pos_emb = has_pos_emb
#         if has_pos_emb:
#             self.emb_pos = torch.nn.Parameter(torch.zeros((1, 514, 1280)))

#     def forward(self, x):
#         if self.has_pos_emb:
#             x = x + self.emb_pos.to(dtype=x.dtype, device=x.device)
#         return self.proj(x)


# class Head(nn.Module):
#     def __init__(self, dim: int, out_dim: int, patch_size: Tuple[int, int, int], eps: float):
#         super().__init__()
#         self.dim = dim
#         self.patch_size = patch_size
#         self.norm = nn.LayerNorm(dim, eps=eps, elementwise_affine=False)
#         self.head = nn.Linear(dim, out_dim * math.prod(patch_size))
#         self.modulation = nn.Parameter(torch.randn(1, 2, dim) / dim**0.5)

#     def forward(self, x, t_mod):
#         if len(t_mod.shape) == 3:
#             shift, scale = (
#                 self.modulation.unsqueeze(0).to(dtype=t_mod.dtype, device=t_mod.device) + t_mod.unsqueeze(2)
#             ).chunk(2, dim=2)
#             x = self.head(self.norm(x) * (1 + scale.squeeze(2)) + shift.squeeze(2))
#         else:
#             shift, scale = (self.modulation.to(dtype=t_mod.dtype, device=t_mod.device) + t_mod).chunk(2, dim=1)
#             x = self.head(self.norm(x) * (1 + scale) + shift)
#         return x


# def wantodance_torch_dfs(model: nn.Module, parent_name="root"):
#     module_names, modules = [], []
#     current_name = parent_name if parent_name else "root"
#     module_names.append(current_name)
#     modules.append(model)
#     for name, child in model.named_children():
#         if parent_name:
#             child_name = f"{parent_name}.{name}"
#         else:
#             child_name = name
#         child_modules, child_names = wantodance_torch_dfs(child, child_name)
#         module_names += child_names
#         modules += child_modules
#     return modules, module_names


# class WanToDanceInjector(nn.Module):
#     def __init__(self, all_modules, all_modules_names, dim=2048, num_heads=32, inject_layer=[0, 27]):
#         super().__init__()
#         self.injected_block_id = {}
#         injector_id = 0
#         for mod_name, mod in zip(all_modules_names, all_modules):
#             if isinstance(mod, DiTBlock):
#                 for inject_id in inject_layer:
#                     if f"root.transformer_blocks.{inject_id}" == mod_name:
#                         self.injected_block_id[inject_id] = injector_id
#                         injector_id += 1

#         self.injector = nn.ModuleList(
#             [
#                 CrossAttention(
#                     dim=dim,
#                     num_heads=num_heads,
#                 )
#                 for _ in range(injector_id)
#             ]
#         )
#         self.injector_pre_norm_feat = nn.ModuleList(
#             [
#                 nn.LayerNorm(
#                     dim,
#                     elementwise_affine=False,
#                     eps=1e-6,
#                 )
#                 for _ in range(injector_id)
#             ]
#         )
#         self.injector_pre_norm_vec = nn.ModuleList(
#             [
#                 nn.LayerNorm(
#                     dim,
#                     elementwise_affine=False,
#                     eps=1e-6,
#                 )
#                 for _ in range(injector_id)
#             ]
#         )


# class WanModel(torch.nn.Module):
#     _repeated_blocks = ["DiTBlock"]

#     def __init__(
#         self,
#         dim: int,
#         in_dim: int,
#         ffn_dim: int,
#         out_dim: int,
#         text_dim: int,
#         freq_dim: int,
#         eps: float,
#         patch_size: Tuple[int, int, int],
#         num_heads: int,
#         num_layers: int,
#         has_image_input: bool,
#         has_image_pos_emb: bool = False,
#         has_ref_conv: bool = False,
#         add_control_adapter: bool = False,
#         in_dim_control_adapter: int = 24,
#         seperated_timestep: bool = False,
#         require_vae_embedding: bool = True,
#         require_clip_embedding: bool = True,
#         fuse_vae_embedding_in_latents: bool = False,
#         wantodance_enable_music_inject: bool = False,
#         wantodance_music_inject_layers=[0, 4, 8, 12, 16, 20, 24, 27],
#         wantodance_enable_refimage: bool = False,
#         wantodance_enable_refface: bool = False,
#         wantodance_enable_global: bool = False,
#         wantodance_enable_dynamicfps: bool = False,
#         wantodance_enable_unimodel: bool = False,
#     ):
#         super().__init__()
#         self.dim = dim
#         self.in_dim = in_dim
#         self.freq_dim = freq_dim
#         self.has_image_input = has_image_input
#         self.patch_size = patch_size
#         self.seperated_timestep = seperated_timestep
#         self.require_vae_embedding = require_vae_embedding
#         self.require_clip_embedding = require_clip_embedding
#         self.fuse_vae_embedding_in_latents = fuse_vae_embedding_in_latents

#         self.patch_embedding = nn.Conv3d(in_dim, dim, kernel_size=patch_size, stride=patch_size)
#         self.text_embedding = nn.Sequential(nn.Linear(text_dim, dim), nn.GELU(approximate="tanh"), nn.Linear(dim, dim))
#         self.time_embedding = nn.Sequential(nn.Linear(freq_dim, dim), nn.SiLU(), nn.Linear(dim, dim))
#         self.time_projection = nn.Sequential(nn.SiLU(), nn.Linear(dim, dim * 6))
#         self.blocks = nn.ModuleList(
#             [DiTBlock(has_image_input, dim, num_heads, ffn_dim, eps) for _ in range(num_layers)]
#         )
#         self.head = Head(dim, out_dim, patch_size, eps)
#         head_dim = dim // num_heads

#         if wantodance_enable_dynamicfps or wantodance_enable_unimodel:
#             end = int(22350 / 8 + 0.5)  # 149f * 30fps * 5s = 22350
#             self.freqs = precompute_freqs_cis_3d(head_dim, end=end)
#         else:
#             self.freqs = precompute_freqs_cis_3d(head_dim)

#         if has_image_input:
#             self.img_emb = MLP(1280, dim, has_pos_emb=has_image_pos_emb)  # clip_feature_dim = 1280
#         if has_ref_conv:
#             self.ref_conv = nn.Conv2d(16, dim, kernel_size=(2, 2), stride=(2, 2))
#         self.has_image_pos_emb = has_image_pos_emb
#         self.has_ref_conv = has_ref_conv
#         if add_control_adapter:
#             self.control_adapter = SimpleAdapter(
#                 in_dim_control_adapter, dim, kernel_size=patch_size[1:], stride=patch_size[1:]
#             )
#         else:
#             self.control_adapter = None

#         self.prepare_wantodance(
#             in_dim,
#             dim,
#             num_heads,
#             has_image_pos_emb,
#             out_dim,
#             patch_size,
#             eps,
#             wantodance_enable_music_inject,
#             wantodance_music_inject_layers,
#             wantodance_enable_refimage,
#             wantodance_enable_refface,
#             wantodance_enable_global,
#             wantodance_enable_dynamicfps,
#             wantodance_enable_unimodel,
#         )

#     def prepare_wantodance(
#         self,
#         in_dim,
#         dim,
#         num_heads,
#         has_image_pos_emb,
#         out_dim,
#         patch_size,
#         eps,
#         wantodance_enable_music_inject: bool = False,
#         wantodance_music_inject_layers=[0, 4, 8, 12, 16, 20, 24, 27],
#         wantodance_enable_refimage: bool = False,
#         wantodance_enable_refface: bool = False,
#         wantodance_enable_global: bool = False,
#         wantodance_enable_dynamicfps: bool = False,
#         wantodance_enable_unimodel: bool = False,
#     ):
#         if wantodance_enable_music_inject:
#             all_modules, all_modules_names = wantodance_torch_dfs(self.blocks, parent_name="root.transformer_blocks")
#             self.music_injector = WanToDanceInjector(
#                 all_modules,
#                 all_modules_names,
#                 dim=dim,
#                 num_heads=num_heads,
#                 inject_layer=wantodance_music_inject_layers,
#             )
#         if wantodance_enable_refimage:
#             self.img_emb_refimage = MLP(1280, dim, has_pos_emb=has_image_pos_emb)  # clip_feature_dim = 1280
#         if wantodance_enable_refface:
#             self.img_emb_refface = MLP(1280, dim, has_pos_emb=has_image_pos_emb)  # clip_feature_dim = 1280
#         if wantodance_enable_global or wantodance_enable_dynamicfps or wantodance_enable_unimodel:
#             music_feature_dim = 35
#             ff_size = 1024
#             dropout = 0.1
#             latent_dim = 256
#             nhead = 4
#             activation = F.gelu
#             rotary = WanToDanceRotaryEmbedding(dim=latent_dim)
#             self.music_projection = nn.Linear(music_feature_dim, latent_dim)
#             self.music_encoder = nn.Sequential()
#             for _ in range(2):
#                 self.music_encoder.append(
#                     WanToDanceMusicEncoderLayer(
#                         d_model=latent_dim,
#                         nhead=nhead,
#                         dim_feedforward=ff_size,
#                         dropout=dropout,
#                         activation=activation,
#                         batch_first=True,
#                         rotary=rotary,
#                         device="cuda",
#                     )
#                 )
#         if wantodance_enable_unimodel:
#             self.patch_embedding_global = nn.Conv3d(in_dim, dim, kernel_size=patch_size, stride=patch_size)
#         if wantodance_enable_unimodel:
#             self.head_global = Head(dim, out_dim, patch_size, eps)
#         self.wantodance_enable_music_inject = wantodance_enable_music_inject
#         self.wantodance_enable_refimage = wantodance_enable_refimage
#         self.wantodance_enable_refface = wantodance_enable_refface
#         self.wantodance_enable_global = wantodance_enable_global
#         self.wantodance_enable_dynamicfps = wantodance_enable_dynamicfps
#         self.wantodance_enable_unimodel = wantodance_enable_unimodel

#     def wantodance_after_transformer_block(self, block_idx, hidden_states):
#         if self.wantodance_enable_music_inject:
#             if block_idx in self.music_injector.injected_block_id.keys():
#                 audio_attn_id = self.music_injector.injected_block_id[block_idx]
#                 audio_emb = self.merged_audio_emb  # b f n c
#                 num_frames = audio_emb.shape[1]
#                 input_hidden_states = hidden_states.clone()  # b (f h w) c
#                 input_hidden_states = rearrange(input_hidden_states, "b (t n) c -> (b t) n c", t=num_frames)
#                 attn_hidden_states = self.music_injector.injector_pre_norm_feat[audio_attn_id](input_hidden_states)
#                 audio_emb = rearrange(audio_emb, "b t c -> (b t) 1 c", t=num_frames)
#                 attn_audio_emb = audio_emb
#                 residual_out = self.music_injector.injector[audio_attn_id](attn_hidden_states, attn_audio_emb)
#                 residual_out = rearrange(residual_out, "(b t) n c -> b (t n) c", t=num_frames)
#                 hidden_states = hidden_states + residual_out
#         return hidden_states

#     def patchify(
#         self,
#         x: torch.Tensor,
#         control_camera_latents_input: Optional[torch.Tensor] = None,
#         enable_wantodance_global=False,
#     ):
#         if enable_wantodance_global:
#             x = self.patch_embedding_global(x)
#         else:
#             x = self.patch_embedding(x)
#         if self.control_adapter is not None and control_camera_latents_input is not None:
#             y_camera = self.control_adapter(control_camera_latents_input)
#             x = [u + v for u, v in zip(x, y_camera)]
#             x = x[0].unsqueeze(0)
#         return x

#     def unpatchify(self, x: torch.Tensor, grid_size: torch.Tensor):
#         return rearrange(
#             x,
#             "b (f h w) (x y z c) -> b c (f x) (h y) (w z)",
#             f=grid_size[0],
#             h=grid_size[1],
#             w=grid_size[2],
#             x=self.patch_size[0],
#             y=self.patch_size[1],
#             z=self.patch_size[2],
#         )

#     def forward(
#         self,
#         x: torch.Tensor,
#         timestep: torch.Tensor,
#         context: torch.Tensor,
#         clip_feature: Optional[torch.Tensor] = None,
#         y: Optional[torch.Tensor] = None,
#         use_gradient_checkpointing: bool = False,
#         use_gradient_checkpointing_offload: bool = False,
#         **kwargs,
#     ):
#         t = self.time_embedding(sinusoidal_embedding_1d(self.freq_dim, timestep).to(x.dtype))
#         t_mod = self.time_projection(t).unflatten(1, (6, self.dim))
#         context = self.text_embedding(context)

#         if self.has_image_input:
#             x = torch.cat([x, y], dim=1)  # (b, c_x + c_y, f, h, w)
#             clip_embdding = self.img_emb(clip_feature)
#             context = torch.cat([clip_embdding, context], dim=1)

#         x, (f, h, w) = self.patchify(x)

#         freqs = (
#             torch.cat(
#                 [
#                     self.freqs[0][:f].view(f, 1, 1, -1).expand(f, h, w, -1),
#                     self.freqs[1][:h].view(1, h, 1, -1).expand(f, h, w, -1),
#                     self.freqs[2][:w].view(1, 1, w, -1).expand(f, h, w, -1),
#                 ],
#                 dim=-1,
#             )
#             .reshape(f * h * w, 1, -1)
#             .to(x.device)
#         )

#         for block in self.blocks:
#             if self.training:
#                 x = gradient_checkpoint_forward(
#                     block, use_gradient_checkpointing, use_gradient_checkpointing_offload, x, context, t_mod, freqs
#                 )
#             else:
#                 x = block(x, context, t_mod, freqs)

#         x = self.head(x, t)
#         x = self.unpatchify(x, (f, h, w))
#         return x

# import math
# from typing import Optional, Tuple

# import torch
# import torch.nn as nn
# import torch.nn.functional as F
# from einops import rearrange

# from ..core.gradient import gradient_checkpoint_forward
# from .wan_video_camera_controller import SimpleAdapter
# from .wantodance import WanToDanceMusicEncoderLayer, WanToDanceRotaryEmbedding

# try:
#     import flash_attn_interface

#     FLASH_ATTN_3_AVAILABLE = True
# except ModuleNotFoundError:
#     FLASH_ATTN_3_AVAILABLE = False

# try:
#     import flash_attn

#     FLASH_ATTN_2_AVAILABLE = True
# except ModuleNotFoundError:
#     FLASH_ATTN_2_AVAILABLE = False

# try:
#     from sageattention import sageattn

#     SAGE_ATTN_AVAILABLE = True
# except ModuleNotFoundError:
#     SAGE_ATTN_AVAILABLE = False


# def flash_attention_old(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, num_heads: int, compatibility_mode=False):
#     if compatibility_mode:
#         q = rearrange(q, "b s (n d) -> b n s d", n=num_heads)
#         k = rearrange(k, "b s (n d) -> b n s d", n=num_heads)
#         v = rearrange(v, "b s (n d) -> b n s d", n=num_heads)
#         x = F.scaled_dot_product_attention(q, k, v)
#         x = rearrange(x, "b n s d -> b s (n d)", n=num_heads)
#     elif FLASH_ATTN_3_AVAILABLE:
#         q = rearrange(q, "b s (n d) -> b s n d", n=num_heads)
#         k = rearrange(k, "b s (n d) -> b s n d", n=num_heads)
#         v = rearrange(v, "b s (n d) -> b s n d", n=num_heads)
#         x = flash_attn_interface.flash_attn_func(q, k, v)
#         if isinstance(x, tuple):
#             x = x[0]
#         x = rearrange(x, "b s n d -> b s (n d)", n=num_heads)
#     elif FLASH_ATTN_2_AVAILABLE:
#         q = rearrange(q, "b s (n d) -> b s n d", n=num_heads)
#         k = rearrange(k, "b s (n d) -> b s n d", n=num_heads)
#         v = rearrange(v, "b s (n d) -> b s n d", n=num_heads)
#         x = flash_attn.flash_attn_func(q, k, v)
#         x = rearrange(x, "b s n d -> b s (n d)", n=num_heads)
#     elif SAGE_ATTN_AVAILABLE:
#         q = rearrange(q, "b s (n d) -> b n s d", n=num_heads)
#         k = rearrange(k, "b s (n d) -> b n s d", n=num_heads)
#         v = rearrange(v, "b s (n d) -> b n s d", n=num_heads)
#         x = sageattn(q, k, v)
#         x = rearrange(x, "b n s d -> b s (n d)", n=num_heads)
#     else:
#         q = rearrange(q, "b s (n d) -> b n s d", n=num_heads)
#         k = rearrange(k, "b s (n d) -> b n s d", n=num_heads)
#         v = rearrange(v, "b s (n d) -> b n s d", n=num_heads)
#         x = F.scaled_dot_product_attention(q, k, v)
#         x = rearrange(x, "b n s d -> b s (n d)", n=num_heads)
#     return x


# # ---- swap regime toggle -----------------------------------------------------
# # Set this DELIBERATELY; train_swp.py asserts on it at startup.
# #   False = true V-only  (K native: attention geometry stays the object's own)
# #   True  = mvpbr-faithful full K+V swap with the same learned weights
# SWAP_K = False


# def flash_attention(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, num_heads: int, compatibility_mode=False, swp=[0.0, 1.0, 0.0], name=None, enable=False):
#     q = rearrange(q, "b s (n d) -> b n s d", n=num_heads)
#     k = rearrange(k, "b s (n d) -> b n s d", n=num_heads)
#     v = rearrange(v, "b s (n d) -> b n s d", n=num_heads)

#     if enable:
#         if SWAP_K:
#             k = swap_attention(k, swp)
#         v = swap_attention(v, swp)

#     x = F.scaled_dot_product_attention(q, k, v)
#     x = rearrange(x, "b n s d -> b s (n d)", n=num_heads)
#     return x


# def modulate(x: torch.Tensor, shift: torch.Tensor, scale: torch.Tensor):
#     return x * (1 + scale) + shift


# def sinusoidal_embedding_1d(dim, position):
#     sinusoid = torch.outer(
#         position.type(torch.float64),
#         torch.pow(10000, -torch.arange(dim // 2, dtype=torch.float64, device=position.device).div(dim // 2)),
#     )
#     x = torch.cat([torch.cos(sinusoid), torch.sin(sinusoid)], dim=1)
#     return x.to(position.dtype)


# def precompute_freqs_cis_3d(dim: int, end: int = 1024, theta: float = 10000.0):
#     # 3d rope precompute
#     f_freqs_cis = precompute_freqs_cis(dim - 2 * (dim // 3), end, theta)
#     h_freqs_cis = precompute_freqs_cis(dim // 3, end, theta)
#     w_freqs_cis = precompute_freqs_cis(dim // 3, end, theta)
#     return f_freqs_cis, h_freqs_cis, w_freqs_cis


# def precompute_freqs_cis(dim: int, end: int = 1024, theta: float = 10000.0):
#     # 1d rope precompute
#     freqs = 1.0 / (theta ** (torch.arange(0, dim, 2)[: (dim // 2)].double() / dim))
#     freqs = torch.outer(torch.arange(end, device=freqs.device), freqs)
#     freqs_cis = torch.polar(torch.ones_like(freqs), freqs)  # complex64
#     return freqs_cis


# def rope_apply(x, freqs, num_heads):
#     x = rearrange(x, "b s (n d) -> b s n d", n=num_heads)
#     x_out = torch.view_as_complex(x.to(torch.float64).reshape(x.shape[0], x.shape[1], x.shape[2], -1, 2))
#     freqs = freqs.to(torch.complex64) if freqs.device.type == "npu" else freqs
#     x_out = torch.view_as_real(x_out * freqs).flatten(2)
#     return x_out.to(x.dtype)


# def set_to_torch_norm(models):
#     for model in models:
#         for module in model.modules():
#             if isinstance(module, RMSNorm):
#                 module.use_torch_norm = True


# class RMSNorm(nn.Module):
#     def __init__(self, dim, eps=1e-5):
#         super().__init__()
#         self.eps = eps
#         self.weight = nn.Parameter(torch.ones(dim))
#         self.use_torch_norm = False
#         self.normalized_shape = (dim,)

#     def norm(self, x):
#         return x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.eps)

#     def forward(self, x):
#         dtype = x.dtype
#         if self.use_torch_norm:
#             return F.rms_norm(x, self.normalized_shape, self.weight, self.eps)
#         else:
#             return self.norm(x.float()).to(dtype) * self.weight


# class AttentionModule(nn.Module):
#     def __init__(self, num_heads):
#         super().__init__()
#         self.num_heads = num_heads
#         self.swp = [0.0, 1.0, 0.0]
#         self.name = None
#         self.swapping_enabled = False


#     def forward(self, q, k, v):
#         x = flash_attention(q=q, k=k, v=v, num_heads=self.num_heads, swp=self.swp, name=self.name, enable=self.swapping_enabled)
#         return x


# _swap_debug_done = set()

# # def swap_attention(att, swp):
# #     # print(f"[SWAP] enabled, swp={[round(float(x),3) for x in swp]}")
# #     key = (tuple(float(x) for x in swp), att.shape[0])
# #     if key not in _swap_debug_done:
# #         _swap_debug_done.add(key)
# #         print(f"[SWAP] batch={att.shape[0]} swp={[round(float(x),3) for x in swp]}")
# #     ref_w, mid_w, obj_w = swp
# #     ref_att, mid_att, obj_att = att.chunk(3)
# #     att = torch.cat([ref_att, ref_att * ref_w + mid_att * mid_w + obj_att * obj_w, obj_att])
# #     return att

# def swap_attention(att, swp):
#     """Replace the mid stream's K or V with a convex combination of all 3 streams.

#     att: [3, n_heads, S, d]  (ref, mid, obj stacked in the batch dim)
#     swp: either
#       - tensor [3, T_lat]: PER-LATENT-FRAME weights (mvpbr's [3, frames] analogue).
#         Tokens are frame-major (patchify flattens f*h*w with f outermost, matching
#         the RoPE freqs layout), so the sequence splits cleanly into T_lat blocks.
#       - list/tensor [3]: legacy global weights (kept so run_wan_train.py still runs).
#     """
#     ref_att, mid_att, obj_att = att.chunk(3)
#     if torch.is_tensor(swp) and swp.dim() == 2:
#         t_lat = swp.shape[1]
#         _, n, S, d = mid_att.shape
#         assert S % t_lat == 0, f"seq len {S} not divisible by t_lat {t_lat}"
#         hw = S // t_lat
#         w = swp.to(att.dtype).view(3, 1, 1, t_lat, 1, 1)
#         ref5 = ref_att.view(1, n, t_lat, hw, d)
#         mid5 = mid_att.view(1, n, t_lat, hw, d)
#         obj5 = obj_att.view(1, n, t_lat, hw, d)
#         mix = (ref5 * w[0] + mid5 * w[1] + obj5 * w[2]).view(1, n, S, d)
#         return torch.cat([ref_att, mix, obj_att])
#     ref_w, mid_w, obj_w = swp
#     return torch.cat([ref_att, ref_att * ref_w + mid_att * mid_w + obj_att * obj_w, obj_att])

# class SelfAttention(nn.Module):
#     def __init__(self, dim: int, num_heads: int, eps: float = 1e-6):
#         super().__init__()
#         self.dim = dim
#         self.num_heads = num_heads
#         self.head_dim = dim // num_heads

#         self.q = nn.Linear(dim, dim)
#         self.k = nn.Linear(dim, dim)
#         self.v = nn.Linear(dim, dim)
#         self.o = nn.Linear(dim, dim)
#         self.norm_q = RMSNorm(dim, eps=eps)
#         self.norm_k = RMSNorm(dim, eps=eps)

#         self.attn = AttentionModule(self.num_heads)

#         self.name = None

#     def forward(self, x, freqs):
#         q = self.norm_q(self.q(x))
#         k = self.norm_k(self.k(x))
#         v = self.v(x)
#         q = rope_apply(q, freqs, self.num_heads)
#         k = rope_apply(k, freqs, self.num_heads)

#         # k, v = swap_attention(k, v, self.swp)

#         x = self.attn(q, k, v)
#         out = self.o(x)

#         return out


# SELF_ATTENTION_LAYERS = [
#     "blocks.0.self_attn",
#     "blocks.1.self_attn",
#     "blocks.2.self_attn",
#     "blocks.3.self_attn",
#     "blocks.4.self_attn",
#     "blocks.5.self_attn",
#     "blocks.6.self_attn",
#     "blocks.7.self_attn",
#     "blocks.8.self_attn",
#     "blocks.9.self_attn",
#     "blocks.10.self_attn",
#     "blocks.11.self_attn",
#     "blocks.12.self_attn",
#     "blocks.13.self_attn",
#     "blocks.14.self_attn",
#     "blocks.15.self_attn",
#     "blocks.16.self_attn",
#     "blocks.17.self_attn",
#     "blocks.18.self_attn",
#     "blocks.19.self_attn",
#     "blocks.20.self_attn",
#     "blocks.21.self_attn",
#     "blocks.22.self_attn",
#     "blocks.23.self_attn",
#     "blocks.24.self_attn",
#     "blocks.25.self_attn",
#     "blocks.26.self_attn",
#     "blocks.27.self_attn",
#     "blocks.28.self_attn",
#     "blocks.29.self_attn",
# ]

# # SWAP_SETUP = {
# #     "blocks.0.self_attn": [1.0, 0.0, 0.0],
# #     "blocks.1.self_attn": [1.0, 0.0, 0.0],
# #     "blocks.2.self_attn": [1.0, 0.0, 0.0],
# #     "blocks.3.self_attn": [1.0, 0.0, 0.0],
# #     "blocks.4.self_attn": [1.0, 0.0, 0.0],

# #     "blocks.5.self_attn": [0.0, 1.0, 0.0],
# #     "blocks.6.self_attn": [0.0, 1.0, 0.0],
# #     "blocks.7.self_attn": [0.0, 1.0, 0.0],
# #     "blocks.8.self_attn": [0.0, 1.0, 0.0],
# #     "blocks.9.self_attn": [0.0, 1.0, 0.0],

# #     "blocks.10.self_attn": [0.0, 0.0, 1.0],
# #     "blocks.11.self_attn": [0.0, 0.0, 1.0],
# #     "blocks.12.self_attn": [0.0, 0.0, 1.0],
# #     "blocks.13.self_attn": [0.0, 0.0, 1.0],
# #     "blocks.14.self_attn": [0.0, 0.0, 1.0],

# #     "blocks.15.self_attn": [0.0, 1.0, 0.0],
# #     "blocks.16.self_attn": [0.0, 1.0, 0.0],
# #     "blocks.17.self_attn": [0.0, 1.0, 0.0],
# #     "blocks.18.self_attn": [0.0, 1.0, 0.0],
# #     "blocks.19.self_attn": [0.0, 1.0, 0.0],

# #     "blocks.20.self_attn": [0.0, 0.0, 1.0],
# #     "blocks.21.self_attn": [0.0, 0.0, 1.0],
# #     "blocks.22.self_attn": [0.0, 0.0, 1.0],
# #     "blocks.23.self_attn": [0.0, 0.0, 1.0],
# #     "blocks.24.self_attn": [0.0, 0.0, 1.0],

# #     "blocks.25.self_attn": [1.0, 0.0, 0.0],
# #     "blocks.26.self_attn": [1.0, 0.0, 0.0],
# #     "blocks.27.self_attn": [1.0, 0.0, 0.0],
# #     "blocks.28.self_attn": [1.0, 0.0, 0.0],
# #     "blocks.29.self_attn": [1.0, 0.0, 0.0],
# # }


# # blocks.0.self_attn torch.Size([3, 3388, 3072]) after rope torch.Size([3, 3388, 3072]) after attn torch.Size([3, 3388, 3072])
# # blocks.1.self_attn torch.Size([3, 3388, 3072]) after rope torch.Size([3, 3388, 3072]) after attn torch.Size([3, 3388, 3072])
# # blocks.2.self_attn torch.Size([3, 3388, 3072]) after rope torch.Size([3, 3388, 3072]) after attn torch.Size([3, 3388, 3072])
# # blocks.3.self_attn torch.Size([3, 3388, 3072]) after rope torch.Size([3, 3388, 3072]) after attn torch.Size([3, 3388, 3072])
# # blocks.4.self_attn torch.Size([3, 3388, 3072]) after rope torch.Size([3, 3388, 3072]) after attn torch.Size([3, 3388, 3072])
# # blocks.5.self_attn torch.Size([3, 3388, 3072]) after rope torch.Size([3, 3388, 3072]) after attn torch.Size([3, 3388, 3072])
# # blocks.6.self_attn torch.Size([3, 3388, 3072]) after rope torch.Size([3, 3388, 3072]) after attn torch.Size([3, 3388, 3072])
# # blocks.7.self_attn torch.Size([3, 3388, 3072]) after rope torch.Size([3, 3388, 3072]) after attn torch.Size([3, 3388, 3072])
# # blocks.8.self_attn torch.Size([3, 3388, 3072]) after rope torch.Size([3, 3388, 3072]) after attn torch.Size([3, 3388, 3072])
# # blocks.9.self_attn torch.Size([3, 3388, 3072]) after rope torch.Size([3, 3388, 3072]) after attn torch.Size([3, 3388, 3072])
# # blocks.10.self_attn torch.Size([3, 3388, 3072]) after rope torch.Size([3, 3388, 3072]) after attn torch.Size([3, 3388, 3072])
# # blocks.11.self_attn torch.Size([3, 3388, 3072]) after rope torch.Size([3, 3388, 3072]) after attn torch.Size([3, 3388, 3072])
# # blocks.12.self_attn torch.Size([3, 3388, 3072]) after rope torch.Size([3, 3388, 3072]) after attn torch.Size([3, 3388, 3072])
# # blocks.13.self_attn torch.Size([3, 3388, 3072]) after rope torch.Size([3, 3388, 3072]) after attn torch.Size([3, 3388, 3072])
# # blocks.14.self_attn torch.Size([3, 3388, 3072]) after rope torch.Size([3, 3388, 3072]) after attn torch.Size([3, 3388, 3072])
# # blocks.15.self_attn torch.Size([3, 3388, 3072]) after rope torch.Size([3, 3388, 3072]) after attn torch.Size([3, 3388, 3072])
# # blocks.16.self_attn torch.Size([3, 3388, 3072]) after rope torch.Size([3, 3388, 3072]) after attn torch.Size([3, 3388, 3072])
# # blocks.17.self_attn torch.Size([3, 3388, 3072]) after rope torch.Size([3, 3388, 3072]) after attn torch.Size([3, 3388, 3072])
# # blocks.18.self_attn torch.Size([3, 3388, 3072]) after rope torch.Size([3, 3388, 3072]) after attn torch.Size([3, 3388, 3072])
# # blocks.19.self_attn torch.Size([3, 3388, 3072]) after rope torch.Size([3, 3388, 3072]) after attn torch.Size([3, 3388, 3072])
# # blocks.20.self_attn torch.Size([3, 3388, 3072]) after rope torch.Size([3, 3388, 3072]) after attn torch.Size([3, 3388, 3072])
# # blocks.21.self_attn torch.Size([3, 3388, 3072]) after rope torch.Size([3, 3388, 3072]) after attn torch.Size([3, 3388, 3072])
# # blocks.22.self_attn torch.Size([3, 3388, 3072]) after rope torch.Size([3, 3388, 3072]) after attn torch.Size([3, 3388, 3072])
# # blocks.23.self_attn torch.Size([3, 3388, 3072]) after rope torch.Size([3, 3388, 3072]) after attn torch.Size([3, 3388, 3072])
# # blocks.24.self_attn torch.Size([3, 3388, 3072]) after rope torch.Size([3, 3388, 3072]) after attn torch.Size([3, 3388, 3072])
# # blocks.25.self_attn torch.Size([3, 3388, 3072]) after rope torch.Size([3, 3388, 3072]) after attn torch.Size([3, 3388, 3072])
# # blocks.26.self_attn torch.Size([3, 3388, 3072]) after rope torch.Size([3, 3388, 3072]) after attn torch.Size([3, 3388, 3072])
# # blocks.27.self_attn torch.Size([3, 3388, 3072]) after rope torch.Size([3, 3388, 3072]) after attn torch.Size([3, 3388, 3072])
# # blocks.28.self_attn torch.Size([3, 3388, 3072]) after rope torch.Size([3, 3388, 3072]) after attn torch.Size([3, 3388, 3072])


# class CrossAttention(nn.Module):
#     def __init__(self, dim: int, num_heads: int, eps: float = 1e-6, has_image_input: bool = False):
#         super().__init__()
#         self.dim = dim
#         self.num_heads = num_heads
#         self.head_dim = dim // num_heads

#         self.q = nn.Linear(dim, dim)
#         self.k = nn.Linear(dim, dim)
#         self.v = nn.Linear(dim, dim)
#         self.o = nn.Linear(dim, dim)
#         self.norm_q = RMSNorm(dim, eps=eps)
#         self.norm_k = RMSNorm(dim, eps=eps)
#         self.has_image_input = has_image_input
#         if has_image_input:
#             self.k_img = nn.Linear(dim, dim)
#             self.v_img = nn.Linear(dim, dim)
#             self.norm_k_img = RMSNorm(dim, eps=eps)

#         self.attn = AttentionModule(self.num_heads)

#     def forward(self, x: torch.Tensor, y: torch.Tensor):
#         if self.has_image_input:
#             img = y[:, :257]
#             ctx = y[:, 257:]
#         else:
#             ctx = y
#         q = self.norm_q(self.q(x))
#         k = self.norm_k(self.k(ctx))
#         v = self.v(ctx)
#         x = self.attn(q, k, v)
#         if self.has_image_input:
#             k_img = self.norm_k_img(self.k_img(img))
#             v_img = self.v_img(img)
#             y = flash_attention(q, k_img, v_img, num_heads=self.num_heads)
#             x = x + y
#         return self.o(x)


# class GateModule(nn.Module):
#     def __init__(
#         self,
#     ):
#         super().__init__()

#     def forward(self, x, gate, residual):
#         return x + gate * residual


# class DiTBlock(nn.Module):
#     def __init__(self, has_image_input: bool, dim: int, num_heads: int, ffn_dim: int, eps: float = 1e-6):
#         super().__init__()
#         self.dim = dim
#         self.num_heads = num_heads
#         self.ffn_dim = ffn_dim

#         self.self_attn = SelfAttention(dim, num_heads, eps)
#         self.cross_attn = CrossAttention(dim, num_heads, eps, has_image_input=has_image_input)
#         self.norm1 = nn.LayerNorm(dim, eps=eps, elementwise_affine=False)
#         self.norm2 = nn.LayerNorm(dim, eps=eps, elementwise_affine=False)
#         self.norm3 = nn.LayerNorm(dim, eps=eps)
#         self.ffn = nn.Sequential(nn.Linear(dim, ffn_dim), nn.GELU(approximate="tanh"), nn.Linear(ffn_dim, dim))
#         self.modulation = nn.Parameter(torch.randn(1, 6, dim) / dim**0.5)
#         self.gate = GateModule()

#     def forward(self, x, context, t_mod, freqs):
#         has_seq = len(t_mod.shape) == 4
#         chunk_dim = 2 if has_seq else 1
#         # msa: multi-head self-attention  mlp: multi-layer perceptron
#         shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = (
#             self.modulation.to(dtype=t_mod.dtype, device=t_mod.device) + t_mod
#         ).chunk(6, dim=chunk_dim)
#         if has_seq:
#             shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = (
#                 shift_msa.squeeze(2),
#                 scale_msa.squeeze(2),
#                 gate_msa.squeeze(2),
#                 shift_mlp.squeeze(2),
#                 scale_mlp.squeeze(2),
#                 gate_mlp.squeeze(2),
#             )
#         input_x = modulate(self.norm1(x), shift_msa, scale_msa)
#         x = self.gate(x, gate_msa, self.self_attn(input_x, freqs))
#         x = x + self.cross_attn(self.norm3(x), context)
#         input_x = modulate(self.norm2(x), shift_mlp, scale_mlp)
#         x = self.gate(x, gate_mlp, self.ffn(input_x))
#         return x


# class MLP(torch.nn.Module):
#     def __init__(self, in_dim, out_dim, has_pos_emb=False):
#         super().__init__()
#         self.proj = torch.nn.Sequential(
#             nn.LayerNorm(in_dim),
#             nn.Linear(in_dim, in_dim),
#             nn.GELU(),
#             nn.Linear(in_dim, out_dim),
#             nn.LayerNorm(out_dim),
#         )
#         self.has_pos_emb = has_pos_emb
#         if has_pos_emb:
#             self.emb_pos = torch.nn.Parameter(torch.zeros((1, 514, 1280)))

#     def forward(self, x):
#         if self.has_pos_emb:
#             x = x + self.emb_pos.to(dtype=x.dtype, device=x.device)
#         return self.proj(x)


# class Head(nn.Module):
#     def __init__(self, dim: int, out_dim: int, patch_size: Tuple[int, int, int], eps: float):
#         super().__init__()
#         self.dim = dim
#         self.patch_size = patch_size
#         self.norm = nn.LayerNorm(dim, eps=eps, elementwise_affine=False)
#         self.head = nn.Linear(dim, out_dim * math.prod(patch_size))
#         self.modulation = nn.Parameter(torch.randn(1, 2, dim) / dim**0.5)

#     def forward(self, x, t_mod):
#         if len(t_mod.shape) == 3:
#             shift, scale = (
#                 self.modulation.unsqueeze(0).to(dtype=t_mod.dtype, device=t_mod.device) + t_mod.unsqueeze(2)
#             ).chunk(2, dim=2)
#             x = self.head(self.norm(x) * (1 + scale.squeeze(2)) + shift.squeeze(2))
#         else:
#             shift, scale = (self.modulation.to(dtype=t_mod.dtype, device=t_mod.device) + t_mod).chunk(2, dim=1)
#             x = self.head(self.norm(x) * (1 + scale) + shift)
#         return x


# def wantodance_torch_dfs(model: nn.Module, parent_name="root"):
#     module_names, modules = [], []
#     current_name = parent_name if parent_name else "root"
#     module_names.append(current_name)
#     modules.append(model)
#     for name, child in model.named_children():
#         if parent_name:
#             child_name = f"{parent_name}.{name}"
#         else:
#             child_name = name
#         child_modules, child_names = wantodance_torch_dfs(child, child_name)
#         module_names += child_names
#         modules += child_modules
#     return modules, module_names


# class WanToDanceInjector(nn.Module):
#     def __init__(self, all_modules, all_modules_names, dim=2048, num_heads=32, inject_layer=[0, 27]):
#         super().__init__()
#         self.injected_block_id = {}
#         injector_id = 0
#         for mod_name, mod in zip(all_modules_names, all_modules):
#             if isinstance(mod, DiTBlock):
#                 for inject_id in inject_layer:
#                     if f"root.transformer_blocks.{inject_id}" == mod_name:
#                         self.injected_block_id[inject_id] = injector_id
#                         injector_id += 1

#         self.injector = nn.ModuleList(
#             [
#                 CrossAttention(
#                     dim=dim,
#                     num_heads=num_heads,
#                 )
#                 for _ in range(injector_id)
#             ]
#         )
#         self.injector_pre_norm_feat = nn.ModuleList(
#             [
#                 nn.LayerNorm(
#                     dim,
#                     elementwise_affine=False,
#                     eps=1e-6,
#                 )
#                 for _ in range(injector_id)
#             ]
#         )
#         self.injector_pre_norm_vec = nn.ModuleList(
#             [
#                 nn.LayerNorm(
#                     dim,
#                     elementwise_affine=False,
#                     eps=1e-6,
#                 )
#                 for _ in range(injector_id)
#             ]
#         )


# class WanModel(torch.nn.Module):
#     _repeated_blocks = ["DiTBlock"]

#     def __init__(
#         self,
#         dim: int,
#         in_dim: int,
#         ffn_dim: int,
#         out_dim: int,
#         text_dim: int,
#         freq_dim: int,
#         eps: float,
#         patch_size: Tuple[int, int, int],
#         num_heads: int,
#         num_layers: int,
#         has_image_input: bool,
#         has_image_pos_emb: bool = False,
#         has_ref_conv: bool = False,
#         add_control_adapter: bool = False,
#         in_dim_control_adapter: int = 24,
#         seperated_timestep: bool = False,
#         require_vae_embedding: bool = True,
#         require_clip_embedding: bool = True,
#         fuse_vae_embedding_in_latents: bool = False,
#         wantodance_enable_music_inject: bool = False,
#         wantodance_music_inject_layers=[0, 4, 8, 12, 16, 20, 24, 27],
#         wantodance_enable_refimage: bool = False,
#         wantodance_enable_refface: bool = False,
#         wantodance_enable_global: bool = False,
#         wantodance_enable_dynamicfps: bool = False,
#         wantodance_enable_unimodel: bool = False,
#     ):
#         super().__init__()
#         self.dim = dim
#         self.in_dim = in_dim
#         self.freq_dim = freq_dim
#         self.has_image_input = has_image_input
#         self.patch_size = patch_size
#         self.seperated_timestep = seperated_timestep
#         self.require_vae_embedding = require_vae_embedding
#         self.require_clip_embedding = require_clip_embedding
#         self.fuse_vae_embedding_in_latents = fuse_vae_embedding_in_latents

#         self.patch_embedding = nn.Conv3d(in_dim, dim, kernel_size=patch_size, stride=patch_size)
#         self.text_embedding = nn.Sequential(nn.Linear(text_dim, dim), nn.GELU(approximate="tanh"), nn.Linear(dim, dim))
#         self.time_embedding = nn.Sequential(nn.Linear(freq_dim, dim), nn.SiLU(), nn.Linear(dim, dim))
#         self.time_projection = nn.Sequential(nn.SiLU(), nn.Linear(dim, dim * 6))
#         self.blocks = nn.ModuleList(
#             [DiTBlock(has_image_input, dim, num_heads, ffn_dim, eps) for _ in range(num_layers)]
#         )
#         self.head = Head(dim, out_dim, patch_size, eps)
#         head_dim = dim // num_heads

#         if wantodance_enable_dynamicfps or wantodance_enable_unimodel:
#             end = int(22350 / 8 + 0.5)  # 149f * 30fps * 5s = 22350
#             self.freqs = precompute_freqs_cis_3d(head_dim, end=end)
#         else:
#             self.freqs = precompute_freqs_cis_3d(head_dim)

#         if has_image_input:
#             self.img_emb = MLP(1280, dim, has_pos_emb=has_image_pos_emb)  # clip_feature_dim = 1280
#         if has_ref_conv:
#             self.ref_conv = nn.Conv2d(16, dim, kernel_size=(2, 2), stride=(2, 2))
#         self.has_image_pos_emb = has_image_pos_emb
#         self.has_ref_conv = has_ref_conv
#         if add_control_adapter:
#             self.control_adapter = SimpleAdapter(
#                 in_dim_control_adapter, dim, kernel_size=patch_size[1:], stride=patch_size[1:]
#             )
#         else:
#             self.control_adapter = None

#         self.prepare_wantodance(
#             in_dim,
#             dim,
#             num_heads,
#             has_image_pos_emb,
#             out_dim,
#             patch_size,
#             eps,
#             wantodance_enable_music_inject,
#             wantodance_music_inject_layers,
#             wantodance_enable_refimage,
#             wantodance_enable_refface,
#             wantodance_enable_global,
#             wantodance_enable_dynamicfps,
#             wantodance_enable_unimodel,
#         )

#     def prepare_wantodance(
#         self,
#         in_dim,
#         dim,
#         num_heads,
#         has_image_pos_emb,
#         out_dim,
#         patch_size,
#         eps,
#         wantodance_enable_music_inject: bool = False,
#         wantodance_music_inject_layers=[0, 4, 8, 12, 16, 20, 24, 27],
#         wantodance_enable_refimage: bool = False,
#         wantodance_enable_refface: bool = False,
#         wantodance_enable_global: bool = False,
#         wantodance_enable_dynamicfps: bool = False,
#         wantodance_enable_unimodel: bool = False,
#     ):
#         if wantodance_enable_music_inject:
#             all_modules, all_modules_names = wantodance_torch_dfs(self.blocks, parent_name="root.transformer_blocks")
#             self.music_injector = WanToDanceInjector(
#                 all_modules,
#                 all_modules_names,
#                 dim=dim,
#                 num_heads=num_heads,
#                 inject_layer=wantodance_music_inject_layers,
#             )
#         if wantodance_enable_refimage:
#             self.img_emb_refimage = MLP(1280, dim, has_pos_emb=has_image_pos_emb)  # clip_feature_dim = 1280
#         if wantodance_enable_refface:
#             self.img_emb_refface = MLP(1280, dim, has_pos_emb=has_image_pos_emb)  # clip_feature_dim = 1280
#         if wantodance_enable_global or wantodance_enable_dynamicfps or wantodance_enable_unimodel:
#             music_feature_dim = 35
#             ff_size = 1024
#             dropout = 0.1
#             latent_dim = 256
#             nhead = 4
#             activation = F.gelu
#             rotary = WanToDanceRotaryEmbedding(dim=latent_dim)
#             self.music_projection = nn.Linear(music_feature_dim, latent_dim)
#             self.music_encoder = nn.Sequential()
#             for _ in range(2):
#                 self.music_encoder.append(
#                     WanToDanceMusicEncoderLayer(
#                         d_model=latent_dim,
#                         nhead=nhead,
#                         dim_feedforward=ff_size,
#                         dropout=dropout,
#                         activation=activation,
#                         batch_first=True,
#                         rotary=rotary,
#                         device="cuda",
#                     )
#                 )
#         if wantodance_enable_unimodel:
#             self.patch_embedding_global = nn.Conv3d(in_dim, dim, kernel_size=patch_size, stride=patch_size)
#         if wantodance_enable_unimodel:
#             self.head_global = Head(dim, out_dim, patch_size, eps)
#         self.wantodance_enable_music_inject = wantodance_enable_music_inject
#         self.wantodance_enable_refimage = wantodance_enable_refimage
#         self.wantodance_enable_refface = wantodance_enable_refface
#         self.wantodance_enable_global = wantodance_enable_global
#         self.wantodance_enable_dynamicfps = wantodance_enable_dynamicfps
#         self.wantodance_enable_unimodel = wantodance_enable_unimodel

#     def wantodance_after_transformer_block(self, block_idx, hidden_states):
#         if self.wantodance_enable_music_inject:
#             if block_idx in self.music_injector.injected_block_id.keys():
#                 audio_attn_id = self.music_injector.injected_block_id[block_idx]
#                 audio_emb = self.merged_audio_emb  # b f n c
#                 num_frames = audio_emb.shape[1]
#                 input_hidden_states = hidden_states.clone()  # b (f h w) c
#                 input_hidden_states = rearrange(input_hidden_states, "b (t n) c -> (b t) n c", t=num_frames)
#                 attn_hidden_states = self.music_injector.injector_pre_norm_feat[audio_attn_id](input_hidden_states)
#                 audio_emb = rearrange(audio_emb, "b t c -> (b t) 1 c", t=num_frames)
#                 attn_audio_emb = audio_emb
#                 residual_out = self.music_injector.injector[audio_attn_id](attn_hidden_states, attn_audio_emb)
#                 residual_out = rearrange(residual_out, "(b t) n c -> b (t n) c", t=num_frames)
#                 hidden_states = hidden_states + residual_out
#         return hidden_states

#     def patchify(
#         self,
#         x: torch.Tensor,
#         control_camera_latents_input: Optional[torch.Tensor] = None,
#         enable_wantodance_global=False,
#     ):
#         if enable_wantodance_global:
#             x = self.patch_embedding_global(x)
#         else:
#             x = self.patch_embedding(x)
#         if self.control_adapter is not None and control_camera_latents_input is not None:
#             y_camera = self.control_adapter(control_camera_latents_input)
#             x = [u + v for u, v in zip(x, y_camera)]
#             x = x[0].unsqueeze(0)
#         return x

#     def unpatchify(self, x: torch.Tensor, grid_size: torch.Tensor):
#         return rearrange(
#             x,
#             "b (f h w) (x y z c) -> b c (f x) (h y) (w z)",
#             f=grid_size[0],
#             h=grid_size[1],
#             w=grid_size[2],
#             x=self.patch_size[0],
#             y=self.patch_size[1],
#             z=self.patch_size[2],
#         )

#     def forward(
#         self,
#         x: torch.Tensor,
#         timestep: torch.Tensor,
#         context: torch.Tensor,
#         clip_feature: Optional[torch.Tensor] = None,
#         y: Optional[torch.Tensor] = None,
#         use_gradient_checkpointing: bool = False,
#         use_gradient_checkpointing_offload: bool = False,
#         **kwargs,
#     ):
#         t = self.time_embedding(sinusoidal_embedding_1d(self.freq_dim, timestep).to(x.dtype))
#         t_mod = self.time_projection(t).unflatten(1, (6, self.dim))
#         context = self.text_embedding(context)

#         if self.has_image_input:
#             x = torch.cat([x, y], dim=1)  # (b, c_x + c_y, f, h, w)
#             clip_embdding = self.img_emb(clip_feature)
#             context = torch.cat([clip_embdding, context], dim=1)

#         x, (f, h, w) = self.patchify(x)

#         freqs = (
#             torch.cat(
#                 [
#                     self.freqs[0][:f].view(f, 1, 1, -1).expand(f, h, w, -1),
#                     self.freqs[1][:h].view(1, h, 1, -1).expand(f, h, w, -1),
#                     self.freqs[2][:w].view(1, 1, w, -1).expand(f, h, w, -1),
#                 ],
#                 dim=-1,
#             )
#             .reshape(f * h * w, 1, -1)
#             .to(x.device)
#         )

#         for block in self.blocks:
#             if self.training:
#                 x = gradient_checkpoint_forward(
#                     block, use_gradient_checkpointing, use_gradient_checkpointing_offload, x, context, t_mod, freqs
#                 )
#             else:
#                 x = block(x, context, t_mod, freqs)

#         x = self.head(x, t)
#         x = self.unpatchify(x, (f, h, w))
#         return x



import math
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange

from ..core.gradient import gradient_checkpoint_forward
from .wan_video_camera_controller import SimpleAdapter
from .wantodance import WanToDanceMusicEncoderLayer, WanToDanceRotaryEmbedding

try:
    import flash_attn_interface

    FLASH_ATTN_3_AVAILABLE = True
except ModuleNotFoundError:
    FLASH_ATTN_3_AVAILABLE = False

try:
    import flash_attn

    FLASH_ATTN_2_AVAILABLE = True
except ModuleNotFoundError:
    FLASH_ATTN_2_AVAILABLE = False

try:
    from sageattention import sageattn

    SAGE_ATTN_AVAILABLE = True
except ModuleNotFoundError:
    SAGE_ATTN_AVAILABLE = False


def flash_attention_old(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, num_heads: int, compatibility_mode=False):
    if compatibility_mode:
        q = rearrange(q, "b s (n d) -> b n s d", n=num_heads)
        k = rearrange(k, "b s (n d) -> b n s d", n=num_heads)
        v = rearrange(v, "b s (n d) -> b n s d", n=num_heads)
        x = F.scaled_dot_product_attention(q, k, v)
        x = rearrange(x, "b n s d -> b s (n d)", n=num_heads)
    elif FLASH_ATTN_3_AVAILABLE:
        q = rearrange(q, "b s (n d) -> b s n d", n=num_heads)
        k = rearrange(k, "b s (n d) -> b s n d", n=num_heads)
        v = rearrange(v, "b s (n d) -> b s n d", n=num_heads)
        x = flash_attn_interface.flash_attn_func(q, k, v)
        if isinstance(x, tuple):
            x = x[0]
        x = rearrange(x, "b s n d -> b s (n d)", n=num_heads)
    elif FLASH_ATTN_2_AVAILABLE:
        q = rearrange(q, "b s (n d) -> b s n d", n=num_heads)
        k = rearrange(k, "b s (n d) -> b s n d", n=num_heads)
        v = rearrange(v, "b s (n d) -> b s n d", n=num_heads)
        x = flash_attn.flash_attn_func(q, k, v)
        x = rearrange(x, "b s n d -> b s (n d)", n=num_heads)
    elif SAGE_ATTN_AVAILABLE:
        q = rearrange(q, "b s (n d) -> b n s d", n=num_heads)
        k = rearrange(k, "b s (n d) -> b n s d", n=num_heads)
        v = rearrange(v, "b s (n d) -> b n s d", n=num_heads)
        x = sageattn(q, k, v)
        x = rearrange(x, "b n s d -> b s (n d)", n=num_heads)
    else:
        q = rearrange(q, "b s (n d) -> b n s d", n=num_heads)
        k = rearrange(k, "b s (n d) -> b n s d", n=num_heads)
        v = rearrange(v, "b s (n d) -> b n s d", n=num_heads)
        x = F.scaled_dot_product_attention(q, k, v)
        x = rearrange(x, "b n s d -> b s (n d)", n=num_heads)
    return x


def flash_attention(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, num_heads: int, compatibility_mode=False, swp=None, name=None, enable=False):
    # Plain SDPA. Stream-swapping no longer lives here — it is done inside
    # AttentionModule.forward (see swap_streams), so gradients can flow into
    # learnable per-frame weights and the K-scale. `swp`/`name`/`enable` are
    # kept in the signature only for backward compatibility and are ignored.
    q = rearrange(q, "b s (n d) -> b n s d", n=num_heads)
    k = rearrange(k, "b s (n d) -> b n s d", n=num_heads)
    v = rearrange(v, "b s (n d) -> b n s d", n=num_heads)
    x = F.scaled_dot_product_attention(q, k, v)
    x = rearrange(x, "b n s d -> b s (n d)", n=num_heads)
    return x


def swap_streams(att, swp, scale=1.0, frames=None):
    """Mix the MID stream's K or V from the three streams [ref | mid | obj].

    att:    [3, n_heads, s, d]  (batch dim must be exactly the 3 streams)
    swp:    tensor [3] (per-layer weights) or [3, F] (per-token-frame weights),
            expected to be a convex combination over dim 0 (softmax'd logits).
            May carry gradients — everything here is differentiable.
    scale:  float or 0-dim tensor in [0, 1] — how much of the mixed result
            replaces the native mid stream (K uses a learnable partial scale,
            V typically uses 1.0). Differentiable if a tensor.
    frames: token frame count F (= latent_frames // patch_size[0]); required
            when swp is per-frame, ignored otherwise.
    """
    ref, mid, obj = att.chunk(3)
    if swp.dim() == 1:
        mixed = swp[0] * ref + swp[1] * mid + swp[2] * obj
    else:
        F_ = swp.shape[1]
        assert frames == F_, (
            f"per-frame swap weights have F={F_} but attention was given frames={frames}; "
            "make sure WanModel.forward broadcasts the grid and the weight table matches "
            "the token frame count (interpolate at inference if num_frames differs)."
        )
        r = rearrange(ref, "b n (f hw) d -> b n f hw d", f=F_)
        m = rearrange(mid, "b n (f hw) d -> b n f hw d", f=F_)
        o = rearrange(obj, "b n (f hw) d -> b n f hw d", f=F_)
        w = swp.view(3, 1, 1, F_, 1, 1)
        mixed = w[0] * r + w[1] * m + w[2] * o
        mixed = rearrange(mixed, "b n f hw d -> b n (f hw) d")
    new_mid = scale * mixed + (1.0 - scale) * mid
    return torch.cat([ref, new_mid, obj])


def modulate(x: torch.Tensor, shift: torch.Tensor, scale: torch.Tensor):
    return x * (1 + scale) + shift


def sinusoidal_embedding_1d(dim, position):
    sinusoid = torch.outer(
        position.type(torch.float64),
        torch.pow(10000, -torch.arange(dim // 2, dtype=torch.float64, device=position.device).div(dim // 2)),
    )
    x = torch.cat([torch.cos(sinusoid), torch.sin(sinusoid)], dim=1)
    return x.to(position.dtype)


def precompute_freqs_cis_3d(dim: int, end: int = 1024, theta: float = 10000.0):
    # 3d rope precompute
    f_freqs_cis = precompute_freqs_cis(dim - 2 * (dim // 3), end, theta)
    h_freqs_cis = precompute_freqs_cis(dim // 3, end, theta)
    w_freqs_cis = precompute_freqs_cis(dim // 3, end, theta)
    return f_freqs_cis, h_freqs_cis, w_freqs_cis


def precompute_freqs_cis(dim: int, end: int = 1024, theta: float = 10000.0):
    # 1d rope precompute
    freqs = 1.0 / (theta ** (torch.arange(0, dim, 2)[: (dim // 2)].double() / dim))
    freqs = torch.outer(torch.arange(end, device=freqs.device), freqs)
    freqs_cis = torch.polar(torch.ones_like(freqs), freqs)  # complex64
    return freqs_cis


def rope_apply(x, freqs, num_heads):
    x = rearrange(x, "b s (n d) -> b s n d", n=num_heads)
    x_out = torch.view_as_complex(x.to(torch.float64).reshape(x.shape[0], x.shape[1], x.shape[2], -1, 2))
    freqs = freqs.to(torch.complex64) if freqs.device.type == "npu" else freqs
    x_out = torch.view_as_real(x_out * freqs).flatten(2)
    return x_out.to(x.dtype)


def set_to_torch_norm(models):
    for model in models:
        for module in model.modules():
            if isinstance(module, RMSNorm):
                module.use_torch_norm = True


class RMSNorm(nn.Module):
    def __init__(self, dim, eps=1e-5):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))
        self.use_torch_norm = False
        self.normalized_shape = (dim,)

    def norm(self, x):
        return x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.eps)

    def forward(self, x):
        dtype = x.dtype
        if self.use_torch_norm:
            return F.rms_norm(x, self.normalized_shape, self.weight, self.eps)
        else:
            return self.norm(x.float()).to(dtype) * self.weight


class AttentionModule(nn.Module):
    def __init__(self, num_heads):
        super().__init__()
        self.num_heads = num_heads
        self.name = None
        self.swapping_enabled = False
        # Mixing state — set externally (training hook or inference loader):
        self.swp = None        # tensor [3] or [3, F], or a plain 3-list (legacy)
        self.swp_v = None      # V routing: same shape. None -> falls back to self.swp
        self.k_scale = 0.3     # float or 0-dim tensor: partial K blend (learnable)
        self.v_scale = 1.0     # float or 0-dim tensor: V blend (usually full)
        self.frames = None     # token frame count F, broadcast by WanModel.forward

    def forward(self, q, k, v):
        q = rearrange(q, "b s (n d) -> b n s d", n=self.num_heads)
        k = rearrange(k, "b s (n d) -> b n s d", n=self.num_heads)
        v = rearrange(v, "b s (n d) -> b n s d", n=self.num_heads)

        if self.swapping_enabled and self.swp is not None and k.shape[0] == 3:
            swp_k = self.swp
            if isinstance(swp_k, (list, tuple)):        # legacy manual configs
                swp_k = torch.tensor(swp_k, dtype=k.dtype, device=k.device)

            # V routes independently (v5). Falls back to K's weights so v4-era
            # checkpoints and hand-tuned SWAP_SETUP dicts still behave as before.
            swp_v = self.swp_v
            if swp_v is None:
                swp_v = swp_k
            elif isinstance(swp_v, (list, tuple)):
                swp_v = torch.tensor(swp_v, dtype=v.dtype, device=v.device)

            k = swap_streams(k, swp_k, scale=self.k_scale, frames=self.frames)
            v = swap_streams(v, swp_v, scale=self.v_scale, frames=self.frames)
        x = F.scaled_dot_product_attention(q, k, v)
        x = rearrange(x, "b n s d -> b s (n d)", n=self.num_heads)
        return x


_swap_debug_done = set()

# def swap_attention(att, swp):
#     # print(f"[SWAP] enabled, swp={[round(float(x),3) for x in swp]}")
#     key = (tuple(float(x) for x in swp), att.shape[0])
#     if key not in _swap_debug_done:
#         _swap_debug_done.add(key)
#         print(f"[SWAP] batch={att.shape[0]} swp={[round(float(x),3) for x in swp]}")
#     ref_w, mid_w, obj_w = swp
#     ref_att, mid_att, obj_att = att.chunk(3)
#     att = torch.cat([ref_att, ref_att * ref_w + mid_att * mid_w + obj_att * obj_w, obj_att])
#     return att

def swap_attention(att, swp, scale=1.0):
    if scale < 1.0:
        ref_w, mid_w, obj_w = swp
        ref_att, mid_att, obj_att = att.chunk(3)
        swapped_mid = ref_att * ref_w + mid_att * mid_w + obj_att * obj_w
        blended_mid = scale * swapped_mid + (1.0 - scale) * mid_att   # partial
        return torch.cat([ref_att, blended_mid, obj_att])
    # scale == 1.0: original full swap
    ref_w, mid_w, obj_w = swp
    ref_att, mid_att, obj_att = att.chunk(3)
    return torch.cat([ref_att, ref_att * ref_w + mid_att * mid_w + obj_att * obj_w, obj_att])

class SelfAttention(nn.Module):
    def __init__(self, dim: int, num_heads: int, eps: float = 1e-6):
        super().__init__()
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads

        self.q = nn.Linear(dim, dim)
        self.k = nn.Linear(dim, dim)
        self.v = nn.Linear(dim, dim)
        self.o = nn.Linear(dim, dim)
        self.norm_q = RMSNorm(dim, eps=eps)
        self.norm_k = RMSNorm(dim, eps=eps)

        self.attn = AttentionModule(self.num_heads)

        self.name = None

    def forward(self, x, freqs):
        q = self.norm_q(self.q(x))
        k = self.norm_k(self.k(x))
        v = self.v(x)
        q = rope_apply(q, freqs, self.num_heads)
        k = rope_apply(k, freqs, self.num_heads)

        # k, v = swap_attention(k, v, self.swp)

        x = self.attn(q, k, v)
        out = self.o(x)

        return out


SELF_ATTENTION_LAYERS = [
    "blocks.0.self_attn",
    "blocks.1.self_attn",
    "blocks.2.self_attn",
    "blocks.3.self_attn",
    "blocks.4.self_attn",
    "blocks.5.self_attn",
    "blocks.6.self_attn",
    "blocks.7.self_attn",
    "blocks.8.self_attn",
    "blocks.9.self_attn",
    "blocks.10.self_attn",
    "blocks.11.self_attn",
    "blocks.12.self_attn",
    "blocks.13.self_attn",
    "blocks.14.self_attn",
    "blocks.15.self_attn",
    "blocks.16.self_attn",
    "blocks.17.self_attn",
    "blocks.18.self_attn",
    "blocks.19.self_attn",
    "blocks.20.self_attn",
    "blocks.21.self_attn",
    "blocks.22.self_attn",
    "blocks.23.self_attn",
    "blocks.24.self_attn",
    "blocks.25.self_attn",
    "blocks.26.self_attn",
    "blocks.27.self_attn",
    "blocks.28.self_attn",
    "blocks.29.self_attn",
]

# SWAP_SETUP = {
#     "blocks.0.self_attn": [1.0, 0.0, 0.0],
#     "blocks.1.self_attn": [1.0, 0.0, 0.0],
#     "blocks.2.self_attn": [1.0, 0.0, 0.0],
#     "blocks.3.self_attn": [1.0, 0.0, 0.0],
#     "blocks.4.self_attn": [1.0, 0.0, 0.0],

#     "blocks.5.self_attn": [0.0, 1.0, 0.0],
#     "blocks.6.self_attn": [0.0, 1.0, 0.0],
#     "blocks.7.self_attn": [0.0, 1.0, 0.0],
#     "blocks.8.self_attn": [0.0, 1.0, 0.0],
#     "blocks.9.self_attn": [0.0, 1.0, 0.0],

#     "blocks.10.self_attn": [0.0, 0.0, 1.0],
#     "blocks.11.self_attn": [0.0, 0.0, 1.0],
#     "blocks.12.self_attn": [0.0, 0.0, 1.0],
#     "blocks.13.self_attn": [0.0, 0.0, 1.0],
#     "blocks.14.self_attn": [0.0, 0.0, 1.0],

#     "blocks.15.self_attn": [0.0, 1.0, 0.0],
#     "blocks.16.self_attn": [0.0, 1.0, 0.0],
#     "blocks.17.self_attn": [0.0, 1.0, 0.0],
#     "blocks.18.self_attn": [0.0, 1.0, 0.0],
#     "blocks.19.self_attn": [0.0, 1.0, 0.0],

#     "blocks.20.self_attn": [0.0, 0.0, 1.0],
#     "blocks.21.self_attn": [0.0, 0.0, 1.0],
#     "blocks.22.self_attn": [0.0, 0.0, 1.0],
#     "blocks.23.self_attn": [0.0, 0.0, 1.0],
#     "blocks.24.self_attn": [0.0, 0.0, 1.0],

#     "blocks.25.self_attn": [1.0, 0.0, 0.0],
#     "blocks.26.self_attn": [1.0, 0.0, 0.0],
#     "blocks.27.self_attn": [1.0, 0.0, 0.0],
#     "blocks.28.self_attn": [1.0, 0.0, 0.0],
#     "blocks.29.self_attn": [1.0, 0.0, 0.0],
# }


# blocks.0.self_attn torch.Size([3, 3388, 3072]) after rope torch.Size([3, 3388, 3072]) after attn torch.Size([3, 3388, 3072])
# blocks.1.self_attn torch.Size([3, 3388, 3072]) after rope torch.Size([3, 3388, 3072]) after attn torch.Size([3, 3388, 3072])
# blocks.2.self_attn torch.Size([3, 3388, 3072]) after rope torch.Size([3, 3388, 3072]) after attn torch.Size([3, 3388, 3072])
# blocks.3.self_attn torch.Size([3, 3388, 3072]) after rope torch.Size([3, 3388, 3072]) after attn torch.Size([3, 3388, 3072])
# blocks.4.self_attn torch.Size([3, 3388, 3072]) after rope torch.Size([3, 3388, 3072]) after attn torch.Size([3, 3388, 3072])
# blocks.5.self_attn torch.Size([3, 3388, 3072]) after rope torch.Size([3, 3388, 3072]) after attn torch.Size([3, 3388, 3072])
# blocks.6.self_attn torch.Size([3, 3388, 3072]) after rope torch.Size([3, 3388, 3072]) after attn torch.Size([3, 3388, 3072])
# blocks.7.self_attn torch.Size([3, 3388, 3072]) after rope torch.Size([3, 3388, 3072]) after attn torch.Size([3, 3388, 3072])
# blocks.8.self_attn torch.Size([3, 3388, 3072]) after rope torch.Size([3, 3388, 3072]) after attn torch.Size([3, 3388, 3072])
# blocks.9.self_attn torch.Size([3, 3388, 3072]) after rope torch.Size([3, 3388, 3072]) after attn torch.Size([3, 3388, 3072])
# blocks.10.self_attn torch.Size([3, 3388, 3072]) after rope torch.Size([3, 3388, 3072]) after attn torch.Size([3, 3388, 3072])
# blocks.11.self_attn torch.Size([3, 3388, 3072]) after rope torch.Size([3, 3388, 3072]) after attn torch.Size([3, 3388, 3072])
# blocks.12.self_attn torch.Size([3, 3388, 3072]) after rope torch.Size([3, 3388, 3072]) after attn torch.Size([3, 3388, 3072])
# blocks.13.self_attn torch.Size([3, 3388, 3072]) after rope torch.Size([3, 3388, 3072]) after attn torch.Size([3, 3388, 3072])
# blocks.14.self_attn torch.Size([3, 3388, 3072]) after rope torch.Size([3, 3388, 3072]) after attn torch.Size([3, 3388, 3072])
# blocks.15.self_attn torch.Size([3, 3388, 3072]) after rope torch.Size([3, 3388, 3072]) after attn torch.Size([3, 3388, 3072])
# blocks.16.self_attn torch.Size([3, 3388, 3072]) after rope torch.Size([3, 3388, 3072]) after attn torch.Size([3, 3388, 3072])
# blocks.17.self_attn torch.Size([3, 3388, 3072]) after rope torch.Size([3, 3388, 3072]) after attn torch.Size([3, 3388, 3072])
# blocks.18.self_attn torch.Size([3, 3388, 3072]) after rope torch.Size([3, 3388, 3072]) after attn torch.Size([3, 3388, 3072])
# blocks.19.self_attn torch.Size([3, 3388, 3072]) after rope torch.Size([3, 3388, 3072]) after attn torch.Size([3, 3388, 3072])
# blocks.20.self_attn torch.Size([3, 3388, 3072]) after rope torch.Size([3, 3388, 3072]) after attn torch.Size([3, 3388, 3072])
# blocks.21.self_attn torch.Size([3, 3388, 3072]) after rope torch.Size([3, 3388, 3072]) after attn torch.Size([3, 3388, 3072])
# blocks.22.self_attn torch.Size([3, 3388, 3072]) after rope torch.Size([3, 3388, 3072]) after attn torch.Size([3, 3388, 3072])
# blocks.23.self_attn torch.Size([3, 3388, 3072]) after rope torch.Size([3, 3388, 3072]) after attn torch.Size([3, 3388, 3072])
# blocks.24.self_attn torch.Size([3, 3388, 3072]) after rope torch.Size([3, 3388, 3072]) after attn torch.Size([3, 3388, 3072])
# blocks.25.self_attn torch.Size([3, 3388, 3072]) after rope torch.Size([3, 3388, 3072]) after attn torch.Size([3, 3388, 3072])
# blocks.26.self_attn torch.Size([3, 3388, 3072]) after rope torch.Size([3, 3388, 3072]) after attn torch.Size([3, 3388, 3072])
# blocks.27.self_attn torch.Size([3, 3388, 3072]) after rope torch.Size([3, 3388, 3072]) after attn torch.Size([3, 3388, 3072])
# blocks.28.self_attn torch.Size([3, 3388, 3072]) after rope torch.Size([3, 3388, 3072]) after attn torch.Size([3, 3388, 3072])


class CrossAttention(nn.Module):
    def __init__(self, dim: int, num_heads: int, eps: float = 1e-6, has_image_input: bool = False):
        super().__init__()
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads

        self.q = nn.Linear(dim, dim)
        self.k = nn.Linear(dim, dim)
        self.v = nn.Linear(dim, dim)
        self.o = nn.Linear(dim, dim)
        self.norm_q = RMSNorm(dim, eps=eps)
        self.norm_k = RMSNorm(dim, eps=eps)
        self.has_image_input = has_image_input
        if has_image_input:
            self.k_img = nn.Linear(dim, dim)
            self.v_img = nn.Linear(dim, dim)
            self.norm_k_img = RMSNorm(dim, eps=eps)

        self.attn = AttentionModule(self.num_heads)

    def forward(self, x: torch.Tensor, y: torch.Tensor):
        if self.has_image_input:
            img = y[:, :257]
            ctx = y[:, 257:]
        else:
            ctx = y
        q = self.norm_q(self.q(x))
        k = self.norm_k(self.k(ctx))
        v = self.v(ctx)
        x = self.attn(q, k, v)
        if self.has_image_input:
            k_img = self.norm_k_img(self.k_img(img))
            v_img = self.v_img(img)
            y = flash_attention(q, k_img, v_img, num_heads=self.num_heads)
            x = x + y
        return self.o(x)


class GateModule(nn.Module):
    def __init__(
        self,
    ):
        super().__init__()

    def forward(self, x, gate, residual):
        return x + gate * residual


class DiTBlock(nn.Module):
    def __init__(self, has_image_input: bool, dim: int, num_heads: int, ffn_dim: int, eps: float = 1e-6):
        super().__init__()
        self.dim = dim
        self.num_heads = num_heads
        self.ffn_dim = ffn_dim

        self.self_attn = SelfAttention(dim, num_heads, eps)
        self.cross_attn = CrossAttention(dim, num_heads, eps, has_image_input=has_image_input)
        self.norm1 = nn.LayerNorm(dim, eps=eps, elementwise_affine=False)
        self.norm2 = nn.LayerNorm(dim, eps=eps, elementwise_affine=False)
        self.norm3 = nn.LayerNorm(dim, eps=eps)
        self.ffn = nn.Sequential(nn.Linear(dim, ffn_dim), nn.GELU(approximate="tanh"), nn.Linear(ffn_dim, dim))
        self.modulation = nn.Parameter(torch.randn(1, 6, dim) / dim**0.5)
        self.gate = GateModule()

    def forward(self, x, context, t_mod, freqs):
        has_seq = len(t_mod.shape) == 4
        chunk_dim = 2 if has_seq else 1
        # msa: multi-head self-attention  mlp: multi-layer perceptron
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = (
            self.modulation.to(dtype=t_mod.dtype, device=t_mod.device) + t_mod
        ).chunk(6, dim=chunk_dim)
        if has_seq:
            shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = (
                shift_msa.squeeze(2),
                scale_msa.squeeze(2),
                gate_msa.squeeze(2),
                shift_mlp.squeeze(2),
                scale_mlp.squeeze(2),
                gate_mlp.squeeze(2),
            )
        input_x = modulate(self.norm1(x), shift_msa, scale_msa)
        x = self.gate(x, gate_msa, self.self_attn(input_x, freqs))
        x = x + self.cross_attn(self.norm3(x), context)
        input_x = modulate(self.norm2(x), shift_mlp, scale_mlp)
        x = self.gate(x, gate_mlp, self.ffn(input_x))
        return x


class MLP(torch.nn.Module):
    def __init__(self, in_dim, out_dim, has_pos_emb=False):
        super().__init__()
        self.proj = torch.nn.Sequential(
            nn.LayerNorm(in_dim),
            nn.Linear(in_dim, in_dim),
            nn.GELU(),
            nn.Linear(in_dim, out_dim),
            nn.LayerNorm(out_dim),
        )
        self.has_pos_emb = has_pos_emb
        if has_pos_emb:
            self.emb_pos = torch.nn.Parameter(torch.zeros((1, 514, 1280)))

    def forward(self, x):
        if self.has_pos_emb:
            x = x + self.emb_pos.to(dtype=x.dtype, device=x.device)
        return self.proj(x)


class Head(nn.Module):
    def __init__(self, dim: int, out_dim: int, patch_size: Tuple[int, int, int], eps: float):
        super().__init__()
        self.dim = dim
        self.patch_size = patch_size
        self.norm = nn.LayerNorm(dim, eps=eps, elementwise_affine=False)
        self.head = nn.Linear(dim, out_dim * math.prod(patch_size))
        self.modulation = nn.Parameter(torch.randn(1, 2, dim) / dim**0.5)

    def forward(self, x, t_mod):
        if len(t_mod.shape) == 3:
            shift, scale = (
                self.modulation.unsqueeze(0).to(dtype=t_mod.dtype, device=t_mod.device) + t_mod.unsqueeze(2)
            ).chunk(2, dim=2)
            x = self.head(self.norm(x) * (1 + scale.squeeze(2)) + shift.squeeze(2))
        else:
            shift, scale = (self.modulation.to(dtype=t_mod.dtype, device=t_mod.device) + t_mod).chunk(2, dim=1)
            x = self.head(self.norm(x) * (1 + scale) + shift)
        return x


def wantodance_torch_dfs(model: nn.Module, parent_name="root"):
    module_names, modules = [], []
    current_name = parent_name if parent_name else "root"
    module_names.append(current_name)
    modules.append(model)
    for name, child in model.named_children():
        if parent_name:
            child_name = f"{parent_name}.{name}"
        else:
            child_name = name
        child_modules, child_names = wantodance_torch_dfs(child, child_name)
        module_names += child_names
        modules += child_modules
    return modules, module_names


class WanToDanceInjector(nn.Module):
    def __init__(self, all_modules, all_modules_names, dim=2048, num_heads=32, inject_layer=[0, 27]):
        super().__init__()
        self.injected_block_id = {}
        injector_id = 0
        for mod_name, mod in zip(all_modules_names, all_modules):
            if isinstance(mod, DiTBlock):
                for inject_id in inject_layer:
                    if f"root.transformer_blocks.{inject_id}" == mod_name:
                        self.injected_block_id[inject_id] = injector_id
                        injector_id += 1

        self.injector = nn.ModuleList(
            [
                CrossAttention(
                    dim=dim,
                    num_heads=num_heads,
                )
                for _ in range(injector_id)
            ]
        )
        self.injector_pre_norm_feat = nn.ModuleList(
            [
                nn.LayerNorm(
                    dim,
                    elementwise_affine=False,
                    eps=1e-6,
                )
                for _ in range(injector_id)
            ]
        )
        self.injector_pre_norm_vec = nn.ModuleList(
            [
                nn.LayerNorm(
                    dim,
                    elementwise_affine=False,
                    eps=1e-6,
                )
                for _ in range(injector_id)
            ]
        )


class WanModel(torch.nn.Module):
    _repeated_blocks = ["DiTBlock"]

    def __init__(
        self,
        dim: int,
        in_dim: int,
        ffn_dim: int,
        out_dim: int,
        text_dim: int,
        freq_dim: int,
        eps: float,
        patch_size: Tuple[int, int, int],
        num_heads: int,
        num_layers: int,
        has_image_input: bool,
        has_image_pos_emb: bool = False,
        has_ref_conv: bool = False,
        add_control_adapter: bool = False,
        in_dim_control_adapter: int = 24,
        seperated_timestep: bool = False,
        require_vae_embedding: bool = True,
        require_clip_embedding: bool = True,
        fuse_vae_embedding_in_latents: bool = False,
        wantodance_enable_music_inject: bool = False,
        wantodance_music_inject_layers=[0, 4, 8, 12, 16, 20, 24, 27],
        wantodance_enable_refimage: bool = False,
        wantodance_enable_refface: bool = False,
        wantodance_enable_global: bool = False,
        wantodance_enable_dynamicfps: bool = False,
        wantodance_enable_unimodel: bool = False,
    ):
        super().__init__()
        self.dim = dim
        self.in_dim = in_dim
        self.freq_dim = freq_dim
        self.has_image_input = has_image_input
        self.patch_size = patch_size
        self.seperated_timestep = seperated_timestep
        self.require_vae_embedding = require_vae_embedding
        self.require_clip_embedding = require_clip_embedding
        self.fuse_vae_embedding_in_latents = fuse_vae_embedding_in_latents

        self.patch_embedding = nn.Conv3d(in_dim, dim, kernel_size=patch_size, stride=patch_size)
        self.text_embedding = nn.Sequential(nn.Linear(text_dim, dim), nn.GELU(approximate="tanh"), nn.Linear(dim, dim))
        self.time_embedding = nn.Sequential(nn.Linear(freq_dim, dim), nn.SiLU(), nn.Linear(dim, dim))
        self.time_projection = nn.Sequential(nn.SiLU(), nn.Linear(dim, dim * 6))
        self.blocks = nn.ModuleList(
            [DiTBlock(has_image_input, dim, num_heads, ffn_dim, eps) for _ in range(num_layers)]
        )
        self.head = Head(dim, out_dim, patch_size, eps)
        head_dim = dim // num_heads

        if wantodance_enable_dynamicfps or wantodance_enable_unimodel:
            end = int(22350 / 8 + 0.5)  # 149f * 30fps * 5s = 22350
            self.freqs = precompute_freqs_cis_3d(head_dim, end=end)
        else:
            self.freqs = precompute_freqs_cis_3d(head_dim)

        if has_image_input:
            self.img_emb = MLP(1280, dim, has_pos_emb=has_image_pos_emb)  # clip_feature_dim = 1280
        if has_ref_conv:
            self.ref_conv = nn.Conv2d(16, dim, kernel_size=(2, 2), stride=(2, 2))
        self.has_image_pos_emb = has_image_pos_emb
        self.has_ref_conv = has_ref_conv
        if add_control_adapter:
            self.control_adapter = SimpleAdapter(
                in_dim_control_adapter, dim, kernel_size=patch_size[1:], stride=patch_size[1:]
            )
        else:
            self.control_adapter = None

        self.prepare_wantodance(
            in_dim,
            dim,
            num_heads,
            has_image_pos_emb,
            out_dim,
            patch_size,
            eps,
            wantodance_enable_music_inject,
            wantodance_music_inject_layers,
            wantodance_enable_refimage,
            wantodance_enable_refface,
            wantodance_enable_global,
            wantodance_enable_dynamicfps,
            wantodance_enable_unimodel,
        )

    def prepare_wantodance(
        self,
        in_dim,
        dim,
        num_heads,
        has_image_pos_emb,
        out_dim,
        patch_size,
        eps,
        wantodance_enable_music_inject: bool = False,
        wantodance_music_inject_layers=[0, 4, 8, 12, 16, 20, 24, 27],
        wantodance_enable_refimage: bool = False,
        wantodance_enable_refface: bool = False,
        wantodance_enable_global: bool = False,
        wantodance_enable_dynamicfps: bool = False,
        wantodance_enable_unimodel: bool = False,
    ):
        if wantodance_enable_music_inject:
            all_modules, all_modules_names = wantodance_torch_dfs(self.blocks, parent_name="root.transformer_blocks")
            self.music_injector = WanToDanceInjector(
                all_modules,
                all_modules_names,
                dim=dim,
                num_heads=num_heads,
                inject_layer=wantodance_music_inject_layers,
            )
        if wantodance_enable_refimage:
            self.img_emb_refimage = MLP(1280, dim, has_pos_emb=has_image_pos_emb)  # clip_feature_dim = 1280
        if wantodance_enable_refface:
            self.img_emb_refface = MLP(1280, dim, has_pos_emb=has_image_pos_emb)  # clip_feature_dim = 1280
        if wantodance_enable_global or wantodance_enable_dynamicfps or wantodance_enable_unimodel:
            music_feature_dim = 35
            ff_size = 1024
            dropout = 0.1
            latent_dim = 256
            nhead = 4
            activation = F.gelu
            rotary = WanToDanceRotaryEmbedding(dim=latent_dim)
            self.music_projection = nn.Linear(music_feature_dim, latent_dim)
            self.music_encoder = nn.Sequential()
            for _ in range(2):
                self.music_encoder.append(
                    WanToDanceMusicEncoderLayer(
                        d_model=latent_dim,
                        nhead=nhead,
                        dim_feedforward=ff_size,
                        dropout=dropout,
                        activation=activation,
                        batch_first=True,
                        rotary=rotary,
                        device="cuda",
                    )
                )
        if wantodance_enable_unimodel:
            self.patch_embedding_global = nn.Conv3d(in_dim, dim, kernel_size=patch_size, stride=patch_size)
        if wantodance_enable_unimodel:
            self.head_global = Head(dim, out_dim, patch_size, eps)
        self.wantodance_enable_music_inject = wantodance_enable_music_inject
        self.wantodance_enable_refimage = wantodance_enable_refimage
        self.wantodance_enable_refface = wantodance_enable_refface
        self.wantodance_enable_global = wantodance_enable_global
        self.wantodance_enable_dynamicfps = wantodance_enable_dynamicfps
        self.wantodance_enable_unimodel = wantodance_enable_unimodel

    def wantodance_after_transformer_block(self, block_idx, hidden_states):
        if self.wantodance_enable_music_inject:
            if block_idx in self.music_injector.injected_block_id.keys():
                audio_attn_id = self.music_injector.injected_block_id[block_idx]
                audio_emb = self.merged_audio_emb  # b f n c
                num_frames = audio_emb.shape[1]
                input_hidden_states = hidden_states.clone()  # b (f h w) c
                input_hidden_states = rearrange(input_hidden_states, "b (t n) c -> (b t) n c", t=num_frames)
                attn_hidden_states = self.music_injector.injector_pre_norm_feat[audio_attn_id](input_hidden_states)
                audio_emb = rearrange(audio_emb, "b t c -> (b t) 1 c", t=num_frames)
                attn_audio_emb = audio_emb
                residual_out = self.music_injector.injector[audio_attn_id](attn_hidden_states, attn_audio_emb)
                residual_out = rearrange(residual_out, "(b t) n c -> b (t n) c", t=num_frames)
                hidden_states = hidden_states + residual_out
        return hidden_states

    def patchify(
        self,
        x: torch.Tensor,
        control_camera_latents_input: Optional[torch.Tensor] = None,
        enable_wantodance_global=False,
    ):
        if enable_wantodance_global:
            x = self.patch_embedding_global(x)
        else:
            x = self.patch_embedding(x)
        if self.control_adapter is not None and control_camera_latents_input is not None:
            y_camera = self.control_adapter(control_camera_latents_input)
            x = [u + v for u, v in zip(x, y_camera)]
            x = x[0].unsqueeze(0)
        return x

    def unpatchify(self, x: torch.Tensor, grid_size: torch.Tensor):
        return rearrange(
            x,
            "b (f h w) (x y z c) -> b c (f x) (h y) (w z)",
            f=grid_size[0],
            h=grid_size[1],
            w=grid_size[2],
            x=self.patch_size[0],
            y=self.patch_size[1],
            z=self.patch_size[2],
        )

    def forward(
        self,
        x: torch.Tensor,
        timestep: torch.Tensor,
        context: torch.Tensor,
        clip_feature: Optional[torch.Tensor] = None,
        y: Optional[torch.Tensor] = None,
        use_gradient_checkpointing: bool = False,
        use_gradient_checkpointing_offload: bool = False,
        **kwargs,
    ):
        t = self.time_embedding(sinusoidal_embedding_1d(self.freq_dim, timestep).to(x.dtype))
        t_mod = self.time_projection(t).unflatten(1, (6, self.dim))
        context = self.text_embedding(context)

        if self.has_image_input:
            x = torch.cat([x, y], dim=1)  # (b, c_x + c_y, f, h, w)
            clip_embdding = self.img_emb(clip_feature)
            context = torch.cat([clip_embdding, context], dim=1)

        x, (f, h, w) = self.patchify(x)

        # Broadcast the token grid to the swap-capable attention modules so
        # per-frame mixing weights [3, F] know where the frame axis lives.
        for block in self.blocks:
            block.self_attn.attn.frames = f

        freqs = (
            torch.cat(
                [
                    self.freqs[0][:f].view(f, 1, 1, -1).expand(f, h, w, -1),
                    self.freqs[1][:h].view(1, h, 1, -1).expand(f, h, w, -1),
                    self.freqs[2][:w].view(1, 1, w, -1).expand(f, h, w, -1),
                ],
                dim=-1,
            )
            .reshape(f * h * w, 1, -1)
            .to(x.device)
        )

        for block in self.blocks:
            if self.training:
                x = gradient_checkpoint_forward(
                    block, use_gradient_checkpointing, use_gradient_checkpointing_offload, x, context, t_mod, freqs
                )
            else:
                x = block(x, context, t_mod, freqs)

        x = self.head(x, t)
        x = self.unpatchify(x, (f, h, w))
        return x