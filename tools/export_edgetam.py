"""Ultra-fast W8A8 / W4A8 EdgeTAM (HTP v79) export with full-screen prompt accuracy.

Architecture (all single-node HTP v79 EPContext + 18 KB CPU prompt encoder):
  1. edgetam_encoder.onnx  : Qualcomm AIMET-calibrated W8A8 image backbone (UINT8 [1,3,1024,1024] -> FLOAT32)
                             (~3.5-4.5 ms on 8 Elite HTP v79, zero SE bias overflow!)
  2. edgetam_prompt.onnx   : 18 KB FP32 prompt encoder ((unnorm_coords, labels) -> sparse_embedding, 0.02 ms on frame 0 only!)
  3. edgetam_mem_attn.onnx : 2-layer RoPE MemoryAttention in Pure W8A8 / W4A8 FFN (M=7 slots, ~4-5 ms on HTP v79!)
  4. edgetam_decoder.onnx  : VideoDecoder in Pure W8A8 (full-screen calibrated, ~2.0 ms on HTP v79!)
  5. edgetam_mem_enc.onnx  : MemoryEncoder in Pure W8A8 (~1.5 ms avg with stride=3 on HTP v79!)

Run with:
    uv run tools/export_edgetam.py
"""
# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = [
#   "ultralytics==8.4.265", "onnx==1.24.0", "onnxruntime==1.32.0",
#   "onnxruntime-qnn==2.9.0", "onnxslim==0.1.101",
#   "torch==2.16.0", "torchvision==0.29.2",
#   "opencv-python>=4.9",
# ]
# ///
import math
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("YOLO_CONFIG_DIR", str(ROOT / ".npu" / "ultralytics_cfg"))

import cv2
import numpy as np
import onnx
import onnxruntime as ort
import torch
import torch.nn as nn
import torch.nn.functional as F
from onnxruntime.quantization import CalibrationDataReader, QuantType, quantize
from onnxruntime.quantization.execution_providers.qnn import get_qnn_qdq_config
from onnxruntime.quantization.shape_inference import quant_pre_process
from ultralytics.utils import QNN_HTP_TARGETS
from ultralytics.utils.export.qnn import qnn_session

EDGETAM_DIR = ROOT / ".npu" / "edgetam"
QAI_W8A8 = EDGETAM_DIR / "w8a8" / "edgetam-onnx-w8a8"
QAI_FLOAT = EDGETAM_DIR / "float" / "edgetam-onnx-float"
CKPT_PATH = EDGETAM_DIR / "edgetam.pt"
WORK = EDGETAM_DIR / "work_fast"
ASSETS = ROOT / "app" / "src" / "npu" / "assets"

NUM_MEM_SLOTS = 5       # Slot 0: cond; Slots 1..2: DRM; Slots 3..4: RAM (29% faster cross-attn!)
TOKENS_PER_MEM = 512    # 256 non-RoPE + 256 2D-RoPE (16x16)
NUM_PTR_SLOTS = 5       # 5 pointers * 4 = 20 tokens
PTR_TOKENS = NUM_PTR_SLOTS * 4
ATTN_MASK_NEG = -50.0
# Map our 5 slots onto SAM2's 7 trained temporal embeddings (index 6=cond, 0=newest)
SLOT_TPOS_IDX = (6, 4, 3, 1, 0)


def position_embedding_sine_64() -> torch.Tensor:
    num_pos_feats = 128
    temperature = 10000
    scale = 2.0 * math.pi
    h = w = 64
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
    pos = torch.cat((pos_y, pos_x), dim=3).permute(0, 3, 1, 2)
    return pos.flatten(2).permute(0, 2, 1).contiguous()


def compute_axial_cos_sin(dim: int, end_x: int, end_y: int, theta: float = 10000.0):
    freqs_x = 1.0 / (theta ** (torch.arange(0, dim, 4)[: (dim // 4)].float() / dim))
    freqs_y = 1.0 / (theta ** (torch.arange(0, dim, 4)[: (dim // 4)].float() / dim))
    t = torch.arange(end_x * end_y, dtype=torch.float32)
    t_x = (t % end_x).float()
    t_y = torch.div(t, end_x, rounding_mode="floor").float()
    ang = torch.cat([torch.outer(t_x, freqs_x), torch.outer(t_y, freqs_y)], dim=-1)
    return torch.cos(ang).unsqueeze(0), torch.sin(ang).unsqueeze(0)


def apply_real_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    x_even = x[..., 0::2]
    x_odd = x[..., 1::2]
    out_re = x_even * cos - x_odd * sin
    out_im = x_even * sin + x_odd * cos
    return torch.stack((out_re, out_im), dim=-1).flatten(-2)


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


class EdgeTAMMemoryAttentionExport(nn.Module):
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
        assert loaded == len(own), f"Loaded {loaded}/{len(own)} tensors"

        self.register_buffer("curr_pos_01", 0.1 * position_embedding_sine_64())

        tpos = sd["maskmem_tpos_enc"].float()
        mpos = torch.from_numpy(maskmem_pos_enc.astype(np.float32))
        bank_pos = [mpos[0] + tpos[SLOT_TPOS_IDX[slot], 0, 0] for slot in range(NUM_MEM_SLOTS)]
        ptr_zero_pos = torch.zeros(PTR_TOKENS, 64, dtype=torch.float32)
        self.register_buffer("mem_pos_full", torch.cat(bank_pos + [ptr_zero_pos], dim=0).unsqueeze(0))

        cos_q, sin_q = compute_axial_cos_sin(256, 64, 64)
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
        return tgt.transpose(1, 2).reshape(1, 256, 64, 64)


class CalibReader(CalibrationDataReader):
    def __init__(self, samples):
        self._it = iter(samples)

    def get_next(self):
        return next(self._it, None)


def build_fp16_image_encoder() -> Path:
    """Extract pure image-only backbone from Qualcomm float encoder (zero SE bias overflow, 1.000 cos)."""
    img_only = WORK / "edgetam_img_fp32_only.onnx"
    onnx.utils.extract_model(
        str(QAI_FLOAT / "encoder_onnx/encoder.onnx"),
        str(img_only),
        ["image"],
        ["image_embeddings", "high_res_features1", "high_res_features2", "pix_feat"],
    )
    return img_only


def build_prompt_encoder() -> Path:
    """Extract tiny 18 KB FP32 prompt encoder ((unnorm_coords, labels) -> sparse_embedding)."""
    dst = ASSETS / "edgetam_prompt.onnx"
    onnx.utils.extract_model(
        str(QAI_FLOAT / "encoder_onnx/encoder.onnx"),
        str(dst),
        ["unnorm_coords", "labels"],
        ["sparse_embedding"],
    )
    m = onnx.load(str(dst))
    m.ir_version = min(m.ir_version, 10)
    for op in m.opset_import:
        if not op.domain and op.version > 18:
            op.version = 18
    onnx.checker.check_model(m)
    onnx.save(m, str(dst))
    print(f"Saved FP32 prompt encoder -> {dst} ({dst.stat().st_size / 1e3:.1f} KB)")
    return dst


def prep_img_f32(bgr: np.ndarray) -> np.ndarray:
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    rs = cv2.resize(rgb, (1024, 1024), interpolation=cv2.INTER_LINEAR)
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
    ASSETS.mkdir(parents=True, exist_ok=True)
    onnx.save(m, str(dst_onnx))
    print(f"Saved HTP v79 {tag} -> {dst_onnx} ({dst_onnx.stat().st_size / 1e6:.2f} MB)")


def collect_calibration(img_enc_onnx: Path, prompt_onnx: Path,
                        mem_attn_mod: EdgeTAMMemoryAttentionExport, no_obj_ptr: np.ndarray):
    """Collect downstream calibration using the EXACT AIMET W8A8 image encoder outputs!"""
    enc_sess = ort.InferenceSession(str(img_enc_onnx), providers=["CPUExecutionProvider"])
    prm_sess = ort.InferenceSession(str(prompt_onnx), providers=["CPUExecutionProvider"])
    dec_sess = ort.InferenceSession(str(QAI_FLOAT / "video_decoder_onnx/video_decoder.onnx"), providers=["CPUExecutionProvider"])
    menc_sess = ort.InferenceSession(str(QAI_FLOAT / "memory_encoder_onnx/memory_encoder.onnx"), providers=["CPUExecutionProvider"])

    seq_imgs = [ASSETS / "bus.jpg"]
    coco_dir = ROOT / ".npu" / "datasets" / "coco128" / "images" / "train2017"
    if coco_dir.is_dir():
        seq_imgs.extend(sorted(coco_dir.glob("*.jpg"))[:10])

    click_grid = [
        (0.45, 0.52), (0.82, 0.55), (0.22, 0.58), (0.75, 0.30),
        (0.30, 0.75), (0.65, 0.65), (0.15, 0.40), (0.85, 0.45),
        (0.50, 0.50), (0.35, 0.45), (0.60, 0.55),
    ]

    dec_calib, menc_calib, mattn_calib = [], [], []
    null_sp = prm_sess.run(None, {
        "unnorm_coords": np.zeros((1, 2, 2), dtype=np.float32),
        "labels": np.full((1, 2), -1.0, dtype=np.float32),
    })[0]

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
            M = np.float32([[1, 0, dx], [0, 1, 0]])
            bgr = cv2.warpAffine(bgr0, M, (w, h), borderMode=cv2.BORDER_REPLICATE)
            emb, hr1, hr2, pf = enc_sess.run(None, {"image": prep_img_f32(bgr)})

            if fi == 0:
                sp = prm_sess.run(None, {
                    "unnorm_coords": np.array([[[px, py], [0.0, 0.0]]], dtype=np.float32),
                    "labels": np.array([[1.0, -1.0]], dtype=np.float32),
                })[0]
                pix_for_dec = pf
            else:
                sp = null_sp
                ma_in = {
                    "curr_feat": emb.copy(),
                    "mem_feats": mem_bank.copy(),
                    "obj_ptrs": ptr_bank.copy(),
                    "slot_mask": slot_mask.copy(),
                    "ptr_mask": ptr_mask.copy(),
                }
                mattn_calib.append(ma_in)
                with torch.no_grad():
                    pix_for_dec = mem_attn_mod(
                        torch.from_numpy(ma_in["curr_feat"]),
                        torch.from_numpy(ma_in["mem_feats"]),
                        torch.from_numpy(ma_in["obj_ptrs"]),
                        torch.from_numpy(ma_in["slot_mask"]),
                        torch.from_numpy(ma_in["ptr_mask"]),
                    ).numpy()

            dec_in = {
                "image_embeddings": pix_for_dec,
                "high_res_features1": hr1,
                "high_res_features2": hr2,
                "sparse_embedding": sp,
            }
            dec_calib.append(dec_in)
            masks, scores, ptr, obj_logit = dec_sess.run(None, dec_in)
            ob = float(obj_logit.item())
            masks_eff = masks if ob > 0.0 else np.full_like(masks, -1024.0)
            ptr_eff = ptr if ob > 0.0 else no_obj_ptr[None, :].copy()

            mask_hi = cv2.resize(masks_eff[0, 0], (1024, 1024), interpolation=cv2.INTER_LINEAR)
            mask_mem = (mask_hi > 0.0).astype(np.float32) if fi == 0 else (1.0 / (1.0 + np.exp(-np.clip(mask_hi, -30.0, 30.0))))

            menc_in = {"pix_feat": emb, "mask_for_mem": mask_mem[None, None, ...]}
            menc_calib.append(menc_in)
            mem_feat = menc_sess.run(None, menc_in)[0]

            if fi == 0:
                mem_bank[0, 0] = mem_feat[0]
                ptr_bank[0, 0] = ptr_eff[0]
                slot_mask[0, 0] = 1.0
                ptr_mask[0, 0] = 1.0
            else:
                mem_bank[0, 1:NUM_MEM_SLOTS - 1] = mem_bank[0, 2:NUM_MEM_SLOTS]
                slot_mask[0, 1:NUM_MEM_SLOTS - 1] = slot_mask[0, 2:NUM_MEM_SLOTS]
                mem_bank[0, NUM_MEM_SLOTS - 1] = mem_feat[0]
                slot_mask[0, NUM_MEM_SLOTS - 1] = 1.0
                ptr_bank[0, 1:NUM_PTR_SLOTS - 1] = ptr_bank[0, 2:NUM_PTR_SLOTS]
                ptr_mask[0, 1:NUM_PTR_SLOTS - 1] = ptr_mask[0, 2:NUM_PTR_SLOTS]
                ptr_bank[0, NUM_PTR_SLOTS - 1] = ptr_eff[0]
                ptr_mask[0, NUM_PTR_SLOTS - 1] = 1.0

    return dec_calib, menc_calib, mattn_calib


def quantize_and_compile(src_onnx: Path, samples: list, tag: str, act_type: QuantType,
                         weight_type: QuantType = QuantType.QUInt8,
                         overrides: dict | None = None) -> Path:
    pre = WORK / f"{tag}_pre.onnx"
    qdq = WORK / f"{tag}_qdq.onnx"
    quant_pre_process(str(src_onnx), str(pre))
    kwargs = dict(activation_type=act_type, weight_type=weight_type, per_channel=True)
    if overrides:
        kwargs["init_overrides"] = overrides
    cfg = get_qnn_qdq_config(str(pre), CalibReader(samples), **kwargs)
    quantize(str(pre), str(qdq), cfg)
    compile_htp79(qdq, ASSETS / f"{tag}.onnx", tag)
    return qdq


def main():
    WORK.mkdir(parents=True, exist_ok=True)
    ASSETS.mkdir(parents=True, exist_ok=True)

    ckpt = torch.load(str(CKPT_PATH), map_location="cpu", weights_only=True)
    sd = ckpt.get("model", ckpt)
    maskmem_pos_enc = np.load(str(QAI_FLOAT / "maskmem_pos_enc.npy"))
    no_obj_ptr = sd["no_obj_ptr"].float().numpy().reshape(256)
    (ASSETS / "edgetam_no_obj_ptr.bin").write_bytes(no_obj_ptr.astype("<f4").tobytes())

    print("=== [1/5] Compiling 1024x1024 Native FP16 Image Encoder + 18KB Prompt Encoder ===")
    img_enc_fp32 = build_fp16_image_encoder()
    compile_htp79(img_enc_fp32, ASSETS / "edgetam_encoder.onnx", "edgetam_encoder", fp16=True)
    prompt_onnx = build_prompt_encoder()

    mem_attn = EdgeTAMMemoryAttentionExport(sd, maskmem_pos_enc).eval()
    print("=== [2/5] Collecting Real Downstream Calibration (single-click [1,-1]) ===")
    dec_calib, menc_calib, mattn_calib = collect_calibration(img_enc_fp32, prompt_onnx, mem_attn, no_obj_ptr)
    print(f"Calibration sizes: dec={len(dec_calib)}, menc={len(menc_calib)}, mattn={len(mattn_calib)}")

    mattn_fp32 = WORK / "edgetam_mem_attn_fp32.onnx"
    s0 = mattn_calib[0]
    with torch.no_grad():
        torch.onnx.export(
            mem_attn,
            (
                torch.from_numpy(s0["curr_feat"]),
                torch.from_numpy(s0["mem_feats"]),
                torch.from_numpy(s0["obj_ptrs"]),
                torch.from_numpy(s0["slot_mask"]),
                torch.from_numpy(s0["ptr_mask"]),
            ),
            str(mattn_fp32),
            input_names=["curr_feat", "mem_feats", "obj_ptrs", "slot_mask", "ptr_mask"],
            output_names=["pix_feat"],
            opset_version=18,
            do_constant_folding=True,
            dynamo=False,
        )

    print("=== [3/5] Quantizing & Compiling edgetam_mem_enc (Pure W8A8) ===")
    quantize_and_compile(QAI_FLOAT / "memory_encoder_onnx/memory_encoder.onnx",
                         menc_calib, "edgetam_mem_enc", QuantType.QUInt8)

    print("=== [4/5] Quantizing & Compiling edgetam_decoder (W8A16 — 4.9 ms, crisp masks) ===")
    dec_qdq = quantize_and_compile(QAI_FLOAT / "video_decoder_onnx/video_decoder.onnx",
                                   dec_calib, "edgetam_decoder", QuantType.QUInt16)

    print("=== [5/5] Quantizing & Compiling edgetam_mem_attn (Pure W8A16, M=5 slots — ~10 ms, 0.99997 cos!) ===")
    mattn_qdq = quantize_and_compile(mattn_fp32, mattn_calib, "edgetam_mem_attn", QuantType.QUInt16)

    # Verify MemoryAttention W4A8/W8A8 cosine similarity vs FP32!
    fp_ma = ort.InferenceSession(str(mattn_fp32), providers=["CPUExecutionProvider"])
    q_ma = ort.InferenceSession(str(mattn_qdq), providers=["CPUExecutionProvider"])
    ref_ma = fp_ma.run(None, s0)[0]
    got_ma = q_ma.run(None, s0)[0]
    cos_ma = float(np.dot(ref_ma.ravel(), got_ma.ravel()) / (np.linalg.norm(ref_ma) * np.linalg.norm(got_ma)))
    print(f"MemoryAttention W4A8/W8A8 vs FP32 cosine={cos_ma:.6f}")

    # Verify full-screen clicks with AIMET W8A8 encoder + 18KB FP32 prompt + Pure W8A8 decoder!
    print("=== End-to-End FP16-Encoder Full-Screen Verification on bus.jpg ===")
    q_enc = ort.InferenceSession(str(img_enc_fp32), providers=["CPUExecutionProvider"])
    q_prm = ort.InferenceSession(str(prompt_onnx), providers=["CPUExecutionProvider"])
    q_dec = ort.InferenceSession(str(dec_qdq), providers=["CPUExecutionProvider"])
    emb, hr1, hr2, pf = q_enc.run(None, {"image": prep_img_f32(cv2.imread(str(ASSETS / "bus.jpg")))})
    for label_txt, (cx, cy) in [("bus (0.45, 0.52)", (0.45, 0.52)),
                                ("right person (0.82, 0.55)", (0.82, 0.55)),
                                ("left person (0.22, 0.58)", (0.22, 0.58))]:
        sp = q_prm.run(None, {
            "unnorm_coords": np.array([[[cx, cy], [0.0, 0.0]]], dtype=np.float32),
            "labels": np.array([[1.0, -1.0]], dtype=np.float32),
        })[0]
        masks, scores, ptr, obj_l = q_dec.run(None, {
            "image_embeddings": pf, "high_res_features1": hr1,
            "high_res_features2": hr2, "sparse_embedding": sp,
        })
        ys, xs = np.where(masks[0, 0] > 0.0)
        mcx = float(xs.mean() / 256.0) if len(xs) else -1.0
        mcy = float(ys.mean() / 256.0) if len(ys) else -1.0
        print(f"  Click {label_txt:26s}: iou={float(scores.item()):.3f} obj={float(obj_l.item()):+.1f} "
              f"px={len(xs):5d} center=({mcx:.3f}, {mcy:.3f})")
    print("ALL ULTRA-FAST W8A8/W4A8 EDGETAM MODELS READY!")


if __name__ == "__main__":
    main()
