"""Export EdgeTAM with five memory slots and three mask candidates for HTP v79.

Use --size 768x512 (default), 768x768, or 640x640. All variants share the
prompt model and use FP16 image encoding, W8A8 memory encoding, and W8A16
decoding and memory attention. Run with uv run --torch-backend cpu.
"""
# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = [
#   "ultralytics==8.4.265", "onnx==1.24.0", "onnxruntime==1.32.0",
#   "onnxruntime-qnn==2.9.0", "onnxslim==0.1.101",
#   "torch==2.16.0", "torchvision==0.29.2",
#   "timm", "hydra-core", "iopath", "opencv-python>=4.9",
# ]
# ///
import argparse
import math
import os
import sys
import types
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("YOLO_CONFIG_DIR", str(ROOT / ".npu" / "ultralytics_cfg"))
EDGETAM_DIR = ROOT / ".npu" / "edgetam"
REPO_DIR = EDGETAM_DIR / "EdgeTAM_repo"
sys.path.insert(0, str(REPO_DIR))

import cv2
import numpy as np
import onnx
import onnxruntime as ort
import torch
import torch.nn as nn
import torch.nn.functional as F
from hydra import initialize_config_dir
from hydra.core.global_hydra import GlobalHydra
from onnxruntime.quantization import CalibrationDataReader, QuantType, quantize
from onnxruntime.quantization.execution_providers.qnn import get_qnn_qdq_config
from onnxruntime.quantization.shape_inference import quant_pre_process
from sam2.build_sam import build_sam2
from ultralytics.utils import QNN_HTP_TARGETS
from ultralytics.utils.export.qnn import qnn_session

CKPT_PATH = EDGETAM_DIR / "edgetam.pt"
SIZES = {"768x768": "edgetam768", "768x512": "edgetam512", "640x640": "edgetam640"}
SIZE = "768x768"
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--size", choices=SIZES, default="768x512")
    SIZE = parser.parse_args().size
PREFIX = SIZES[SIZE]
WORK = EDGETAM_DIR / f"work_{SIZE}"
ASSETS = ROOT / "app" / "src" / "npu" / "assets"
# Keep experimental 640 exports out of app builds.
OUTPUT = WORK / "assets" if SIZE == "640x640" else ASSETS

IMG_W, IMG_H = map(int, SIZE.split("x"))
FEAT_H, FEAT_W = IMG_H // 16, IMG_W // 16
MASK_H, MASK_W = IMG_H // 4, IMG_W // 4
NUM_MEM_SLOTS = 5       # Slot 0: cond; Slots 1..2: DRM; Slots 3..4: RAM
TOKENS_PER_MEM = 512
NUM_PTR_SLOTS = 5
PTR_TOKENS = NUM_PTR_SLOTS * 4
ATTN_MASK_NEG = -50.0
SLOT_TPOS_IDX = (6, 4, 3, 1, 0)


def replace_gelu_with_tanh(module: nn.Module) -> int:
    """Replace exact GELU (which exports ONNX Erf, unsupported in QNN INT8/INT16) with tanh-approx GELU."""
    replaced = 0
    for name, child in list(module.named_children()):
        if isinstance(child, nn.GELU) and child.approximate != "tanh":
            setattr(module, name, nn.GELU(approximate="tanh"))
            replaced += 1
        else:
            replaced += replace_gelu_with_tanh(child)
    return replaced


def patch_perceiver_rect(perceiver):
    """Support rectangular (H, W) divisible by 16 (e.g. 32x48 -> 16x16 grid of 2x3 windows)."""
    def forward_2d_rect(self, x):
        B, C, H, W = x.shape
        latents_2d = self.latents_2d.unsqueeze(0).expand(B, -1, -1).view(-1, 1, C)
        nw = int(math.sqrt(self.num_latents_2d))  # 16
        # Preserve the trained 16x16 local memory grid. For 640 only the
        # local branch needs resampling; global memory sees all 40x40 tokens.
        if FEAT_H % nw or FEAT_W % nw:
            H, W = math.ceil(FEAT_H / nw) * nw, math.ceil(FEAT_W / nw) * nw
            x = F.interpolate(x, size=(H, W), mode="bilinear", align_corners=False)
        wh, ww = H // nw, W // nw
        x = x.permute(0, 2, 3, 1)
        x = x.view(B, nw, wh, nw, ww, C).permute(0, 1, 3, 2, 4, 5).contiguous().view(-1, wh * ww, C)
        for layer in self.layers:
            latents_2d = layer(latents_2d, x)
        latents_2d = latents_2d.view(B, nw, nw, C).permute(0, 3, 1, 2)
        pos_2d = self.position_encoding(latents_2d).permute(0, 2, 3, 1).flatten(1, 2)
        latents_2d = self.norm(latents_2d.permute(0, 2, 3, 1).flatten(1, 2))
        return latents_2d, pos_2d

    perceiver.forward_2d = types.MethodType(forward_2d_rect, perceiver)


def position_embedding_sine(h: int, w: int) -> torch.Tensor:
    num_pos_feats = 128
    temperature = 10000
    scale = 2.0 * math.pi
    y_embed = torch.arange(1, h + 1, dtype=torch.float32).view(1, h, 1).repeat(1, 1, w)
    x_embed = torch.arange(1, w + 1, dtype=torch.float32).view(1, 1, w).repeat(1, h, 1)
    eps = 1e-6
    y_embed = y_embed / (y_embed[:, -1:, :] + eps) * scale
    x_embed = x_embed / (x_embed[:, :, -1:] + eps) * scale
    dim_t = torch.arange(num_pos_feats, dtype=torch.float32)
    dim_t = temperature ** (2 * (dim_t // 2) / num_pos_feats)
    pos_x = x_embed[:, :, :, None] / dim_t
    pos_y = y_embed[:, :, :, None] / dim_t
    pos_x = torch.stack((pos_x[:, :, :, 0::2].sin(), pos_x[:, :, :, 1::2].cos()), dim=4).flatten(3)
    pos_y = torch.stack((pos_y[:, :, :, 0::2].sin(), pos_y[:, :, :, 1::2].cos()), dim=4).flatten(3)
    pos = torch.cat((pos_y, pos_x), dim=3).permute(0, 3, 1, 2)  # (1, 256, h, w)
    return pos.flatten(2).permute(0, 2, 1).contiguous()  # (1, h*w, 256)


def compute_axial_cos_sin(dim: int, end_x: int, end_y: int, theta: float = 10000.0,
                          scale_to_64: bool = False):
    freqs_x = 1.0 / (theta ** (torch.arange(0, dim, 4)[: (dim // 4)].float() / dim))
    freqs_y = 1.0 / (theta ** (torch.arange(0, dim, 4)[: (dim // 4)].float() / dim))
    t = torch.arange(end_x * end_y, dtype=torch.float32)
    t_x = (t % end_x).float()
    t_y = torch.div(t, end_x, rounding_mode="floor").float()
    if scale_to_64:
        # Position-interpolated RoPE aligned to EdgeTAM's trained 64x64 grid vs 16x16 perceiver keys!
        t_x = t_x * (64.0 / end_x)
        t_y = t_y * (64.0 / end_y)
    ang = torch.cat([torch.outer(t_x, freqs_x), torch.outer(t_y, freqs_y)], dim=-1)
    return torch.cos(ang).unsqueeze(0), torch.sin(ang).unsqueeze(0)


def apply_real_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    x_even = x[..., 0::2]
    x_odd = x[..., 1::2]
    out_re = x_even * cos - x_odd * sin
    out_im = x_even * sin + x_odd * cos
    return torch.stack((out_re, out_im), dim=-1).flatten(-2)


class RectImageEncoderExport(nn.Module):
    """[1, 3, H, W] float in [0, 1] -> (image_embeddings, hr1, hr2, pix_feat)."""

    def __init__(self, sam2):
        super().__init__()
        self.image_encoder = sam2.image_encoder
        self.conv_s0 = sam2.sam_mask_decoder.conv_s0
        self.conv_s1 = sam2.sam_mask_decoder.conv_s1
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))
        self.register_buffer("no_mem_embed", sam2.no_mem_embed.detach().float().view(1, 256, 1, 1))

    def forward(self, image: torch.Tensor):
        x = (image - self.mean) / self.std
        out = self.image_encoder(x)
        fpn = out["backbone_fpn"]
        hr1 = self.conv_s0(fpn[0])
        hr2 = self.conv_s1(fpn[1])
        emb = fpn[2]
        pix = emb + self.no_mem_embed
        return emb, hr1, hr2, pix


class RectMemoryEncoderExport(nn.Module):
    """(pix_feat [1,256,H/16,W/16], mask_for_mem [1,1,H,W]) -> maskmem_features [1,512,64]."""

    def __init__(self, sam2):
        super().__init__()
        self.memory_encoder = sam2.memory_encoder
        self.spatial_perceiver = sam2.spatial_perceiver
        self.sigmoid_scale = sam2.sigmoid_scale_for_mem_enc
        self.sigmoid_bias = sam2.sigmoid_bias_for_mem_enc

    def forward(self, pix_feat: torch.Tensor, mask_for_mem: torch.Tensor):
        m = mask_for_mem * self.sigmoid_scale + self.sigmoid_bias
        out = self.memory_encoder(pix_feat, m, skip_mask_sigmoid=True)
        feats, _ = self.spatial_perceiver(out["vision_features"], out["vision_pos_enc"][0])
        return feats


class RectVideoDecoderExport(nn.Module):
    """Outputs all 3 SAMURAI multimask candidates (masks [1,3,128,192], scores [1,3], obj_ptrs [1,3,256], obj_logit [1,1])."""

    def __init__(self, sam2):
        super().__init__()
        self.mask_decoder = sam2.sam_mask_decoder
        self.obj_ptr_proj = sam2.obj_ptr_proj
        dense_pe = sam2.sam_prompt_encoder.pe_layer((FEAT_H, FEAT_W)).unsqueeze(0).detach().float()
        dense_prompt = sam2.sam_prompt_encoder.no_mask_embed.weight.reshape(1, 256, 1, 1).expand(1, 256, FEAT_H, FEAT_W).detach().float().clone()
        self.register_buffer("dense_pe", dense_pe)
        self.register_buffer("dense_prompt", dense_prompt)

    def forward(self, image_embeddings, high_res_features1, high_res_features2, sparse_embedding):
        low_res, ious, sam_tokens, obj_logit = self.mask_decoder(
            image_embeddings=image_embeddings,
            image_pe=self.dense_pe,
            sparse_prompt_embeddings=sparse_embedding,
            dense_prompt_embeddings=self.dense_prompt,
            multimask_output=True,
            repeat_image=False,
            high_res_features=[high_res_features1, high_res_features2],
        )
        # Project all 3 multimask tokens into 3 candidate object pointers [1, 3, 256]
        obj_ptrs = self.obj_ptr_proj(sam_tokens)
        return low_res, ious, obj_ptrs, obj_logit


class RealRoPESelfAttn(nn.Module):
    def __init__(self, d_model: int = 256):
        super().__init__()
        self.q_proj = nn.Linear(d_model, d_model)
        self.k_proj = nn.Linear(d_model, d_model)
        self.v_proj = nn.Linear(d_model, d_model)
        self.out_proj = nn.Linear(d_model, d_model)
        self.scale = d_model ** -0.5

    def forward(self, x, cos_q, sin_q):
        q = apply_real_rope(self.q_proj(x), cos_q, sin_q)
        k = apply_real_rope(self.k_proj(x), cos_q, sin_q)
        v = self.v_proj(x)
        attn = F.softmax(torch.matmul(q, k.transpose(-2, -1)) * self.scale, dim=-1)
        return self.out_proj(torch.matmul(attn, v))


class RealRoPECrossAttn(nn.Module):
    def __init__(self, d_model: int = 256, kv_dim: int = 64):
        super().__init__()
        self.q_proj = nn.Linear(d_model, d_model)
        self.k_proj = nn.Linear(kv_dim, d_model)
        self.v_proj = nn.Linear(kv_dim, d_model)
        self.out_proj = nn.Linear(d_model, d_model)
        self.scale = d_model ** -0.5

    def forward(self, q_in, k_in, v_in, cos_q, sin_q, cos_k, sin_k, attn_bias):
        q = apply_real_rope(self.q_proj(q_in), cos_q, sin_q)
        k = apply_real_rope(self.k_proj(k_in), cos_k, sin_k)
        v = self.v_proj(v_in)
        attn = F.softmax(torch.matmul(q, k.transpose(-2, -1)) * self.scale + attn_bias, dim=-1)
        return self.out_proj(torch.matmul(attn, v))


class MemoryAttentionLayerExport(nn.Module):
    def __init__(self, d_model: int = 256, kv_dim: int = 64, ffn_dim: int = 2048):
        super().__init__()
        self.self_attn = RealRoPESelfAttn(d_model)
        self.cross_attn_image = RealRoPECrossAttn(d_model, kv_dim)
        self.linear1 = nn.Linear(d_model, ffn_dim)
        self.linear2 = nn.Linear(ffn_dim, d_model)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.norm3 = nn.LayerNorm(d_model)

    def forward(self, tgt, mem_k, mem_v, cos_q, sin_q, cos_k, sin_k, attn_bias):
        tgt = tgt + self.self_attn(self.norm1(tgt), cos_q, sin_q)
        tgt = tgt + self.cross_attn_image(self.norm2(tgt), mem_k, mem_v, cos_q, sin_q, cos_k, sin_k, attn_bias)
        tgt = tgt + self.linear2(F.relu(self.linear1(self.norm3(tgt))))
        return tgt


class RectMemoryAttentionExport(nn.Module):
    """2-layer RoPE MemoryAttention with M=5 static RAM/DRM slots."""

    def __init__(self, sd: dict[str, torch.Tensor], maskmem_pos_enc: np.ndarray):
        super().__init__()
        self.layers = nn.ModuleList([MemoryAttentionLayerExport() for _ in range(2)])
        self.norm = nn.LayerNorm(256)
        own = self.state_dict()
        loaded = 0
        for k in list(own.keys()):
            src_k = "memory_attention." + k
            if src_k in sd:
                own[k].copy_(sd[src_k].float())
                loaded += 1
        assert loaded == len(own), f"Loaded {loaded}/{len(own)}"

        self.register_buffer("curr_pos_01", 0.1 * position_embedding_sine(FEAT_H, FEAT_W))

        tpos = sd["maskmem_tpos_enc"].float()
        mpos = torch.from_numpy(maskmem_pos_enc.astype(np.float32))
        bank_pos = [mpos[0] + tpos[SLOT_TPOS_IDX[slot], 0, 0] for slot in range(NUM_MEM_SLOTS)]
        ptr_zero_pos = torch.zeros(PTR_TOKENS, 64, dtype=torch.float32)
        self.register_buffer("mem_pos_full", torch.cat(bank_pos + [ptr_zero_pos], dim=0).unsqueeze(0))

        cos_q, sin_q = compute_axial_cos_sin(256, FEAT_W, FEAT_H, scale_to_64=True)
        self.register_buffer("cos_q", cos_q)
        self.register_buffer("sin_q", sin_q)

        cos_16, sin_16 = compute_axial_cos_sin(256, 16, 16)
        slot_cos = torch.cat([torch.ones(1, 256, 128), cos_16], dim=1)
        slot_sin = torch.cat([torch.zeros(1, 256, 128), sin_16], dim=1)
        ptr_cos = torch.ones(1, PTR_TOKENS, 128)
        ptr_sin = torch.zeros(1, PTR_TOKENS, 128)
        self.register_buffer("cos_k", torch.cat([slot_cos] * NUM_MEM_SLOTS + [ptr_cos], dim=1))
        self.register_buffer("sin_k", torch.cat([slot_sin] * NUM_MEM_SLOTS + [ptr_sin], dim=1))

    def forward(self, curr_feat, mem_feats, obj_ptrs, slot_mask, ptr_mask):
        tgt = curr_feat.flatten(2).transpose(1, 2) + self.curr_pos_01
        spatial_mem = mem_feats.reshape(1, NUM_MEM_SLOTS * TOKENS_PER_MEM, 64)
        ptr_mem = obj_ptrs.reshape(1, PTR_TOKENS, 64)
        mem_v = torch.cat([spatial_mem, ptr_mem], dim=1)
        mem_k = mem_v + self.mem_pos_full

        m_valid = slot_mask.unsqueeze(-1).expand(1, NUM_MEM_SLOTS, TOKENS_PER_MEM).reshape(1, 1, -1)
        p_valid = ptr_mask.unsqueeze(-1).expand(1, NUM_PTR_SLOTS, 4).reshape(1, 1, -1)
        attn_bias = (1.0 - torch.cat([m_valid, p_valid], dim=-1)) * ATTN_MASK_NEG

        for layer in self.layers:
            tgt = layer(tgt, mem_k, mem_v, self.cos_q, self.sin_q, self.cos_k, self.sin_k, attn_bias)
        tgt = self.norm(tgt)
        return tgt.transpose(1, 2).reshape(1, 256, FEAT_H, FEAT_W)


class CalibReader(CalibrationDataReader):
    def __init__(self, samples):
        self._it = iter(samples)

    def get_next(self):
        return next(self._it, None)


def prep_img_f32(bgr: np.ndarray) -> np.ndarray:
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    rs = cv2.resize(rgb, (IMG_W, IMG_H), interpolation=cv2.INTER_LINEAR)
    return (rs.astype(np.float32) / 255.0).transpose(2, 0, 1)[None, ...]


def compile_htp79(src_onnx: Path, dst_onnx: Path, tag: str, fp16: bool = False):
    ctx = WORK / f"{tag}_ctx.onnx"
    ctx.unlink(missing_ok=True)
    option, soc_model = QNN_HTP_TARGETS["79"]
    ep_options = {
        "htp_graph_finalization_optimization_mode": "3",
        "enable_htp_shared_memory_allocator": "0",
        option: "79" if option == "htp_arch" else soc_model,
    }
    if fp16:
        ep_options["enable_htp_fp16_precision"] = "1"
    else:
        ep_options["offload_graph_io_quantization"] = "0"
    opts = ort.SessionOptions()
    opts.add_session_config_entry("ep.context_enable", "1")
    opts.add_session_config_entry("ep.context_file_path", str(ctx))
    opts.add_session_config_entry("ep.context_embed_mode", "1")
    qnn_session(src_onnx, opts, ep_options)
    assert ctx.exists(), f"Failed to compile {tag}"
    m = onnx.load(str(ctx))
    nodes = [(n.domain, n.op_type) for n in m.graph.node]
    assert len(nodes) == 1 and nodes[0] == ("com.microsoft", "EPContext"), f"Unexpected nodes for {tag}: {nodes}"
    m.ir_version = 13
    for op in m.opset_import:
        if not op.domain:
            op.version = 18
    onnx.checker.check_model(m)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    onnx.save(m, str(dst_onnx))
    print(f"Saved HTP v79 {tag} -> {dst_onnx} ({dst_onnx.stat().st_size / 1e6:.2f} MB)")


def quantize_and_compile(src_onnx: Path, samples: list, tag: str, act_type: QuantType,
                         weight_type: QuantType = QuantType.QUInt8) -> Path:
    pre = WORK / f"{tag}_pre.onnx"
    qdq = WORK / f"{tag}_qdq.onnx"
    quant_pre_process(str(src_onnx), str(pre))
    cfg = get_qnn_qdq_config(str(pre), CalibReader(samples),
                             activation_type=act_type, weight_type=weight_type, per_channel=True)
    quantize(str(pre), str(qdq), cfg)
    compile_htp79(qdq, OUTPUT / f"{tag}.onnx", tag, fp16=False)
    return qdq


def main():
    WORK.mkdir(parents=True, exist_ok=True)
    OUTPUT.mkdir(parents=True, exist_ok=True)

    if not (ASSETS / "edgetam_prompt.onnx").is_file():
        from export_edgetam import build_prompt_encoder
        ASSETS.mkdir(parents=True, exist_ok=True)
        build_prompt_encoder()

    print(f"=== [1/5] Loading EdgeTAM & Exporting {SIZE} FP32 ONNX Modules ===")
    GlobalHydra.instance().clear()
    initialize_config_dir(config_dir=str(REPO_DIR / "sam2" / "configs"), version_base="1.2")
    sam2 = build_sam2("edgetam.yaml", str(CKPT_PATH), device="cpu").eval()
    n_gelu = replace_gelu_with_tanh(sam2)
    print(f"Replaced {n_gelu} nn.GELU modules with tanh-approx GELU for QNN HTP v79")
    patch_perceiver_rect(sam2.spatial_perceiver)

    # Precompute constant maskmem_pos_enc (identical 16x16 2D sine pos + 256 zero 1D pos)
    with torch.no_grad():
        dummy_feat = torch.zeros(1, 256, FEAT_H, FEAT_W)
        dummy_mask = torch.zeros(1, 1, IMG_H, IMG_W)
        mo = sam2.memory_encoder(dummy_feat, dummy_mask, skip_mask_sigmoid=True)
        _, mpos = sam2.spatial_perceiver(mo["vision_features"], mo["vision_pos_enc"][0])
        maskmem_pos_enc = mpos.detach().cpu().numpy()

    ckpt = torch.load(str(CKPT_PATH), map_location="cpu", weights_only=True)
    sd = ckpt.get("model", ckpt)
    no_obj_ptr = sd["no_obj_ptr"].float().numpy().reshape(256)

    enc_mod = RectImageEncoderExport(sam2).eval()
    menc_mod = RectMemoryEncoderExport(sam2).eval()
    dec_mod = RectVideoDecoderExport(sam2).eval()
    mattn_mod = RectMemoryAttentionExport(sd, maskmem_pos_enc).eval()

    enc_fp32 = WORK / f"{PREFIX}_encoder_fp32.onnx"
    menc_fp32 = WORK / f"{PREFIX}_mem_enc_fp32.onnx"
    dec_fp32 = WORK / f"{PREFIX}_decoder_fp32.onnx"
    mattn_fp32 = WORK / f"{PREFIX}_mem_attn_fp32.onnx"

    with torch.no_grad():
        d_img = torch.zeros(1, 3, IMG_H, IMG_W)
        emb, hr1, hr2, pf = enc_mod(d_img)
        d_sp = torch.zeros(1, 3, 256)
        torch.onnx.export(enc_mod, (d_img,), str(enc_fp32),
                          input_names=["image"],
                          output_names=["image_embeddings", "high_res_features1", "high_res_features2", "pix_feat"],
                          opset_version=18, do_constant_folding=True, dynamo=False)
        torch.onnx.export(menc_mod, (emb, torch.zeros(1, 1, IMG_H, IMG_W)), str(menc_fp32),
                          input_names=["pix_feat", "mask_for_mem"],
                          output_names=["maskmem_features"],
                          opset_version=18, do_constant_folding=True, dynamo=False)
        torch.onnx.export(dec_mod, (pf, hr1, hr2, d_sp), str(dec_fp32),
                          input_names=["image_embeddings", "high_res_features1", "high_res_features2", "sparse_embedding"],
                          output_names=["masks", "scores", "obj_ptr", "object_score_logits"],
                          opset_version=18, do_constant_folding=True, dynamo=False)
        torch.onnx.export(mattn_mod, (emb, torch.zeros(1, NUM_MEM_SLOTS, 512, 64),
                                      torch.zeros(1, NUM_PTR_SLOTS, 256),
                                      torch.ones(1, NUM_MEM_SLOTS), torch.ones(1, NUM_PTR_SLOTS)),
                          str(mattn_fp32),
                          input_names=["curr_feat", "mem_feats", "obj_ptrs", "slot_mask", "ptr_mask"],
                          output_names=["pix_feat"],
                          opset_version=18, do_constant_folding=True, dynamo=False)

    print(f"=== [2/5] Running {SIZE} FP32 Multi-Frame Tracking & Collecting Calibration ===")
    enc_s = ort.InferenceSession(str(enc_fp32), providers=["CPUExecutionProvider"])
    prm_s = ort.InferenceSession(str(ASSETS / "edgetam_prompt.onnx"), providers=["CPUExecutionProvider"])
    dec_s = ort.InferenceSession(str(dec_fp32), providers=["CPUExecutionProvider"])
    menc_s = ort.InferenceSession(str(menc_fp32), providers=["CPUExecutionProvider"])
    ma_s = ort.InferenceSession(str(mattn_fp32), providers=["CPUExecutionProvider"])

    null_sp = prm_s.run(None, {
        "unnorm_coords": np.zeros((1, 2, 2), dtype=np.float32),
        "labels": np.full((1, 2), -1.0, dtype=np.float32),
    })[0]

    seq_imgs = [ASSETS / "bus.jpg"]
    coco_dir = ROOT / ".npu" / "datasets" / "coco128" / "images" / "train2017"
    if coco_dir.is_dir():
        seq_imgs.extend(sorted(coco_dir.glob("*.jpg"))[:10])

    click_grid = [
        (0.48, 0.52), (0.82, 0.55), (0.22, 0.58), (0.75, 0.30),
        (0.30, 0.75), (0.65, 0.65), (0.15, 0.40), (0.85, 0.45),
        (0.50, 0.50), (0.35, 0.45), (0.60, 0.55),
    ]
    dec_calib, menc_calib, mattn_calib = [], [], []
    bus_log = []

    for si, img_path in enumerate(seq_imgs):
        bgr0 = cv2.imread(str(img_path))
        if bgr0 is None:
            continue
        h, w = bgr0.shape[:2]
        shifts = [0, 24, 48, 72, 40] if si == 0 else [0, 30]
        mem_bank = np.zeros((1, NUM_MEM_SLOTS, TOKENS_PER_MEM, 64), dtype=np.float32)
        ptr_bank = np.zeros((1, NUM_PTR_SLOTS, 256), dtype=np.float32)
        slot_mask = np.zeros((1, NUM_MEM_SLOTS), dtype=np.float32)
        ptr_mask = np.zeros((1, NUM_PTR_SLOTS), dtype=np.float32)
        px, py = click_grid[si % len(click_grid)]

        for fi, dx in enumerate(shifts):
            bgr = cv2.warpAffine(bgr0, np.float32([[1, 0, dx], [0, 1, 0]]), (w, h), borderMode=cv2.BORDER_REPLICATE)
            emb, hr1, hr2, pf = enc_s.run(None, {"image": prep_img_f32(bgr)})
            if fi == 0:
                sp = prm_s.run(None, {
                    "unnorm_coords": np.array([[[px, py], [0.0, 0.0]]], dtype=np.float32),
                    "labels": np.array([[1.0, -1.0]], dtype=np.float32),
                })[0]
                pix = pf
            else:
                sp = null_sp
                ma_in = {
                    "curr_feat": emb.copy(), "mem_feats": mem_bank.copy(),
                    "obj_ptrs": ptr_bank.copy(), "slot_mask": slot_mask.copy(), "ptr_mask": ptr_mask.copy(),
                }
                mattn_calib.append(ma_in)
                pix = ma_s.run(None, ma_in)[0]

            dec_in = {"image_embeddings": pix, "high_res_features1": hr1, "high_res_features2": hr2, "sparse_embedding": sp}
            dec_calib.append(dec_in)
            masks3, scores3, ptrs3, obj_l = dec_s.run(None, dec_in)
            best = int(np.argmax(scores3[0]))
            sc = float(scores3[0, best])
            ob = float(obj_l.item())
            m_best = masks3[0, best] if ob > 0.0 else np.full((MASK_H, MASK_W), -1024.0, dtype=np.float32)
            ptr_best = ptrs3[0, best] if ob > 0.0 else no_obj_ptr.copy()

            mask_hi = cv2.resize(m_best, (IMG_W, IMG_H), interpolation=cv2.INTER_LINEAR)
            mask_mem = (mask_hi > 0.0).astype(np.float32) if fi == 0 else (1.0 / (1.0 + np.exp(-np.clip(mask_hi, -30.0, 30.0))))
            menc_in = {"pix_feat": emb, "mask_for_mem": mask_mem[None, None, ...]}
            menc_calib.append(menc_in)
            mem_feat = menc_s.run(None, menc_in)[0]

            if si == 0:
                ys, xs = np.where(m_best > 0.0)
                cx = float(xs.mean() / MASK_W) if len(xs) else -1.0
                cy = float(ys.mean() / MASK_H) if len(ys) else -1.0
                bus_log.append((fi, dx, best, sc, ob, len(xs), cx, cy))

            if fi == 0:
                mem_bank[0, 0] = mem_feat[0]; ptr_bank[0, 0] = ptr_best
                slot_mask[0, 0] = 1.0; ptr_mask[0, 0] = 1.0
            else:
                mem_bank[0, 1:NUM_MEM_SLOTS - 1] = mem_bank[0, 2:NUM_MEM_SLOTS]
                slot_mask[0, 1:NUM_MEM_SLOTS - 1] = slot_mask[0, 2:NUM_MEM_SLOTS]
                mem_bank[0, NUM_MEM_SLOTS - 1] = mem_feat[0]; slot_mask[0, NUM_MEM_SLOTS - 1] = 1.0
                ptr_bank[0, 1:NUM_PTR_SLOTS - 1] = ptr_bank[0, 2:NUM_PTR_SLOTS]
                ptr_mask[0, 1:NUM_PTR_SLOTS - 1] = ptr_mask[0, 2:NUM_PTR_SLOTS]
                ptr_bank[0, NUM_PTR_SLOTS - 1] = ptr_best; ptr_mask[0, NUM_PTR_SLOTS - 1] = 1.0

    print(f"=== {SIZE} FP32 Pan Verification (bus.jpg) ===")
    for fi, dx, best, sc, ob, px_n, cx, cy in bus_log:
        print(f"  frame {fi} (dx={dx:+3d}px): mask#{best} iou={sc:.3f} obj={ob:+.2f} px={px_n:4d} ctr=({cx:.3f},{cy:.3f})")

    print(f"=== [3/5] Compiling {PREFIX}_encoder (Native HTP v79 FP16 — exact RepViT features) ===")
    compile_htp79(enc_fp32, OUTPUT / f"{PREFIX}_encoder.onnx", f"{PREFIX}_encoder", fp16=True)

    print(f"=== [4/5] Quantizing & Compiling {PREFIX}_mem_enc (W8A8) + {PREFIX}_decoder (W8A16) ===")
    quantize_and_compile(menc_fp32, menc_calib, f"{PREFIX}_mem_enc", QuantType.QUInt8, QuantType.QUInt8)
    quantize_and_compile(dec_fp32, dec_calib, f"{PREFIX}_decoder", QuantType.QUInt16, QuantType.QUInt8)

    print(f"=== [5/5] Quantizing & Compiling {PREFIX}_mem_attn (W8A16, scaled RoPE->64, M=5) ===")
    mattn_qdq = quantize_and_compile(mattn_fp32, mattn_calib, f"{PREFIX}_mem_attn", QuantType.QUInt16, QuantType.QUInt8)
    q_ma = ort.InferenceSession(str(mattn_qdq), providers=["CPUExecutionProvider"])
    ref_ma = ma_s.run(None, mattn_calib[0])[0]
    got_ma = q_ma.run(None, mattn_calib[0])[0]
    cos_ma = float(np.dot(ref_ma.ravel(), got_ma.ravel()) / (np.linalg.norm(ref_ma) * np.linalg.norm(got_ma)))
    print(f"{PREFIX}_mem_attn W8A16 vs FP32 cosine={cos_ma:.6f}")
    assert cos_ma > 0.995
    print(f"SUCCESS! ALL 4 EDGETAM {SIZE} HTP v79 MODELS READY!")


if __name__ == "__main__":
    main()
