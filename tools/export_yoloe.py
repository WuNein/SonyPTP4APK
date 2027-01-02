"""Export dynamic-prompt YOLOE-26 (HTP v79) + MobileCLIP2-B + reprta text encoder for Android.

Examples:
    uv run tools/export_yoloe.py
    uv run tools/export_yoloe.py --size l --imgsz 640 960 --quant w8a16
    uv run tools/export_yoloe.py --size s --reprta-only
"""
# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = [
#   "ultralytics==8.4.265", "onnx==1.24.0", "onnxruntime==1.32.0",
#   "onnxruntime-qnn==2.9.0", "onnxslim==0.1.101",
#   "torch==2.16.0", "torchvision==0.29.2",
#   "clip @ git+https://github.com/ultralytics/CLIP.git",
# ]
# ///
import argparse
import os
import shutil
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
from onnxruntime.quantization import (
    CalibrationDataReader,
    QuantType,
    quantize,
)
from onnxruntime.quantization.execution_providers.qnn import get_qnn_qdq_config
from onnxruntime.quantization.shape_inference import quant_pre_process
from ultralytics import YOLOE
from ultralytics.nn.text_model import MobileCLIPTS
from ultralytics.utils import QNN_HTP_TARGETS, SETTINGS
from ultralytics.utils.downloads import attempt_download_asset
from ultralytics.utils.export.qnn import qnn_session

NPU_CACHE = ROOT / ".npu"
WORK = NPU_CACHE / "yoloe_work"
ASSETS = ROOT / "app/src/yoloe/assets"
SETTINGS["datasets_dir"] = str(NPU_CACHE / "datasets")

MAX_CLASSES = 16


class CleanMobileClip2Text(nn.Module):
    """Pure-PyTorch reconstruction of MobileCLIP2-B text encoder + YOLOE reprta + L2 norm."""

    def __init__(self, ts_encoder: torch.jit.ScriptModule, reprta: nn.Module):
        super().__init__()
        consts = [
            n.output().toIValue()
            for n in ts_encoder.graph.nodes()
            if n.kind() == "prim::Constant" and isinstance(n.output().toIValue(), torch.Tensor)
        ][::-1]
        assert len(consts) == 151, f"Unexpected constant count {len(consts)}"
        assert consts[0].shape == (49408, 512) and consts[1].shape == (77, 512)
        assert consts[7].shape == (1, 1, 77, 77) and consts[150].shape == (512, 512)

        self.register_buffer("token_emb", consts[0].float())
        self.register_buffer("pos_emb", consts[1].float())
        self.register_buffer("attn_mask", consts[7].float())
        self.register_buffer("ln_final_w", consts[148].float())
        self.register_buffer("ln_final_b", consts[149].float())
        self.register_buffer("text_proj", consts[150].float())

        blocks = []
        # Block 0 has c4 (scalar 8) and c7 (attn_mask) interleaved
        b0 = [consts[2], consts[3], consts[5], consts[6], consts[8], consts[9],
              consts[10], consts[11], consts[12], consts[13], consts[14], consts[15]]
        blocks.append(b0)
        for bi in range(1, 12):
            k = 16 + (bi - 1) * 12
            blocks.append(consts[k : k + 12])

        self.blocks = nn.ModuleList()
        for blk in blocks:
            m = nn.Module()
            names = ("ln1_w", "ln1_b", "qkv_w", "qkv_b", "out_w", "out_b",
                     "ln2_w", "ln2_b", "fc1_w", "fc1_b", "fc2_w", "fc2_b")
            for name, t in zip(names, blk):
                m.register_buffer(name, t.float())
            self.blocks.append(m)

        self.reprta = reprta

    def forward_clip(self, tokens: torch.Tensor) -> torch.Tensor:
        # tokens: int32 (1, 77)
        x = F.embedding(tokens.long(), self.token_emb) + self.pos_emb  # (1, 77, 512)
        for b in self.blocks:
            h = F.layer_norm(x, (512,), b.ln1_w, b.ln1_b, 1e-5)
            qkv = torch.matmul(h, b.qkv_w) + b.qkv_b  # (1, 77, 1536)
            q, k, v = torch.split(qkv, 512, dim=-1)
            # (1, 77, 8, 64) -> (1, 8, 77, 64)
            q = q.view(1, 77, 8, 64).transpose(1, 2)
            k = k.view(1, 77, 8, 64).transpose(1, 2)
            v = v.view(1, 77, 8, 64).transpose(1, 2)
            attn = torch.matmul(q, k.transpose(-2, -1)) * (64.0 ** -0.5) + self.attn_mask
            attn = F.softmax(attn, dim=-1)
            out = torch.matmul(attn, v).transpose(1, 2).reshape(1, 77, 512)
            out = torch.matmul(out, b.out_w) + b.out_b
            x = x + out
            h2 = F.layer_norm(x, (512,), b.ln2_w, b.ln2_b, 1e-5)
            mlp = torch.matmul(F.gelu(torch.matmul(h2, b.fc1_w) + b.fc1_b), b.fc2_w) + b.fc2_b
            x = x + mlp
        x = F.layer_norm(x, (512,), self.ln_final_w, self.ln_final_b, 1e-5)
        eot = torch.argmax(tokens, dim=-1)  # (1,)
        pooled = x[0, eot[0]].unsqueeze(0)  # (1, 512)
        proj = torch.matmul(pooled, self.text_proj)
        return F.normalize(proj, dim=-1, p=2)

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        x = self.forward_clip(tokens)
        if self.reprta is None:
            return x
        x = self.reprta(x.unsqueeze(1)).squeeze(1)
        return F.normalize(x, dim=-1, p=2)


class ReprtaHead(nn.Module):
    """Lightweight per-scale YOLOE reprta projection + L2 norm: (1, 512) -> (1, 512)."""

    def __init__(self, reprta: nn.Module):
        super().__init__()
        self.reprta = reprta

    def forward(self, clip_emb: torch.Tensor) -> torch.Tensor:
        x = self.reprta(clip_emb.unsqueeze(1)).squeeze(1)
        return F.normalize(x, dim=-1, p=2)


def fuse_conv_bn_scale(conv: nn.Conv2d, bn: nn.BatchNorm2d, scale: float) -> nn.Conv2d:
    """Fold BatchNorm2d and scalar logit_scale into the preceding 1x1 Conv2d."""
    fused = nn.Conv2d(
        conv.in_channels,
        conv.out_channels,
        conv.kernel_size,
        stride=conv.stride,
        padding=conv.padding,
        dilation=conv.dilation,
        groups=conv.groups,
        bias=True,
    )
    w_conv = conv.weight.detach().float().view(conv.out_channels, -1)
    b_conv = (
        conv.bias.detach().float()
        if conv.bias is not None
        else torch.zeros(conv.out_channels)
    )
    gamma = bn.weight.detach().float()
    beta = bn.bias.detach().float()
    mean = bn.running_mean.detach().float()
    var = bn.running_var.detach().float()
    inv_std = gamma / torch.sqrt(var + bn.eps)

    w_new = (w_conv * (inv_std * scale).unsqueeze(1)).view_as(conv.weight)
    b_new = ((b_conv - mean) * inv_std + beta) * scale
    fused.weight.data.copy_(w_new)
    fused.bias.data.copy_(b_new)
    return fused


class DynamicYoloe26Detect(nn.Module):
    """NHWC RGB [0,1] + dynamic TPE (1, 16, 512) -> [1, 4 + 16, anchors] detection head only."""

    def __init__(self, yoloe_model, img_h: int, img_w: int):
        super().__init__()
        self.layers = nn.ModuleList(list(yoloe_model.model[:-1]))
        self.save = list(yoloe_model.save)
        head = yoloe_model.model[-1]
        assert head.reg_max == 1, f"Expected reg_max=1, got {head.reg_max}"
        self.head_from = list(head.f) if isinstance(head.f, (list, tuple)) else [16, 19, 22]

        self.nl = head.nl
        self.cv2 = head.cv2
        self.cv3 = nn.ModuleList()
        biases = []
        for i in range(self.nl):
            seq = list(head.cv3[i].children())
            bn_head = head.cv4[i]
            scale = float(bn_head.logit_scale.detach().float().exp().item())
            fused_last = fuse_conv_bn_scale(seq[-1], bn_head.norm, scale)
            self.cv3.append(nn.Sequential(*seq[:-1], fused_last))
            biases.append(bn_head.bias.detach().float().clone())
        self.cls_bias = nn.ParameterList([nn.Parameter(b, requires_grad=False) for b in biases])

        # Precompute static anchors & strides for (img_h, img_w)
        strides = head.stride.detach().float()
        anchor_pts, stride_vals = [], []
        for s in strides:
            gh, gw = int(img_h // s.item()), int(img_w // s.item())
            sy = torch.arange(gh, dtype=torch.float32) + 0.5
            sx = torch.arange(gw, dtype=torch.float32) + 0.5
            gy, gx = torch.meshgrid(sy, sx, indexing="ij")
            anchor_pts.append(torch.stack((gx, gy), dim=-1).view(-1, 2))
            stride_vals.append(torch.full((gh * gw, 1), s.item(), dtype=torch.float32))
        self.register_buffer("anchors", torch.cat(anchor_pts, dim=0).transpose(0, 1).unsqueeze(0))
        self.register_buffer("strides", torch.cat(stride_vals, dim=0).transpose(0, 1).unsqueeze(0))

    def forward(self, images: torch.Tensor, tpe: torch.Tensor) -> torch.Tensor:
        # images: (1, img_h, img_w, 3) float32 in [0, 1] -> NCHW
        x = images.permute(0, 3, 1, 2)
        y = []
        for m in self.layers:
            if m.f != -1:
                x = y[m.f] if isinstance(m.f, int) else [x if j == -1 else y[j] for j in m.f]
            x = m(x)
            y.append(x if m.i in self.save else None)
        feats = [y[j] for j in self.head_from]

        boxes_list, scores_list = [], []
        for i in range(self.nl):
            b = self.cv2[i](feats[i]).flatten(2)  # (1, 4, N_i)
            e = self.cv3[i](feats[i]).flatten(2)  # (1, 512, N_i)
            s = torch.matmul(tpe, e) + self.cls_bias[i].view(1, 1, 1)  # (1, 16, N_i)
            boxes_list.append(b)
            scores_list.append(s)

        raw_box = torch.cat(boxes_list, dim=2)  # (1, 4, 5880)
        raw_cls = torch.cat(scores_list, dim=2)  # (1, 16, 5880)

        lt = raw_box[:, :2, :]
        rb = raw_box[:, 2:, :]
        x1y1 = self.anchors - lt
        x2y2 = self.anchors + rb
        cxy = (x1y1 + x2y2) * 0.5 * self.strides
        wh = (x2y2 - x1y1) * self.strides
        dbox = torch.cat((cxy, wh), dim=1)  # (1, 4, 5880)
        scores = torch.sigmoid(raw_cls)  # (1, 16, 5880)
        return torch.cat((dbox, scores), dim=1)  # (1, 20, 5880)


def use_rgb_bytes(path: Path):
    """Replace float [0,1] RGB input with raw uint8 RGB bytes, preserving QDQ scale 1/255."""
    model = onnx.load(str(path))
    graph = model.graph

    def consumer(value, op):
        nodes = [node for node in graph.node if value in node.input]
        if len(nodes) != 1 or nodes[0].op_type != op:
            raise ValueError(f"Expected one {op} consumer of {value}, got {[(n.name, n.op_type) for n in nodes]}")
        return nodes[0]

    # Depending on preprocessing order, either images -> QuantizeLinear -> DequantizeLinear -> Transpose
    # or images -> Transpose -> QuantizeLinear -> DequantizeLinear
    first_consumers = [n for n in graph.node if "images" in n.input]
    assert len(first_consumers) == 1
    c0 = first_consumers[0]
    const = {i.name: i for i in graph.initializer}

    if c0.op_type == "Transpose":
        quant = consumer(c0.output[0], "QuantizeLinear")
        dequant = consumer(quant.output[0], "DequantizeLinear")
        scale, zero = (const[i] for i in quant.input[1:])
        assert quant.input[1:] == dequant.input[1:]
        assert zero.data_type == onnx.TensorProto.UINT8
        assert onnx.numpy_helper.to_array(zero).item() == 0
        assert abs(onnx.numpy_helper.to_array(scale).item() - 1 / 255) < 1e-6
        graph.input[0].type.tensor_type.elem_type = onnx.TensorProto.UINT8
        dequant.input[0] = "images"
        c0.input[0] = "dequantized"
        c0.output[0] = dequant.output[0]
        dequant.output[0] = "dequantized"
        graph.node.remove(c0)
        graph.node.remove(quant)
        graph.node.insert(list(graph.node).index(dequant) + 1, c0)
    elif c0.op_type == "QuantizeLinear":
        quant = c0
        dequant = consumer(quant.output[0], "DequantizeLinear")
        scale, zero = (const[i] for i in quant.input[1:])
        assert quant.input[1:] == dequant.input[1:]
        assert zero.data_type == onnx.TensorProto.UINT8
        assert onnx.numpy_helper.to_array(zero).item() == 0
        assert abs(onnx.numpy_helper.to_array(scale).item() - 1 / 255) < 1e-6
        graph.input[0].type.tensor_type.elem_type = onnx.TensorProto.UINT8
        dequant.input[0] = "images"
        graph.node.remove(quant)
    else:
        raise ValueError(f"Unexpected consumer of images: {c0.op_type}")

    onnx.checker.check_model(model)
    onnx.save(model, str(path))


def letterbox_rgb_float(img_path: Path, img_h: int, img_w: int) -> np.ndarray:
    bgr = cv2.imread(str(img_path))
    assert bgr is not None, f"Failed to read {img_path}"
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    h, w = rgb.shape[:2]
    scale = min(img_w / w, img_h / h)
    nw, nh = int(round(w * scale)), int(round(h * scale))
    resized = cv2.resize(rgb, (nw, nh), interpolation=cv2.INTER_LINEAR)
    canvas = np.full((img_h, img_w, 3), 114, dtype=np.uint8)
    py, px = (img_h - nh) // 2, (img_w - nw) // 2
    canvas[py : py + nh, px : px + nw] = resized
    return (canvas.astype(np.float32) / 255.0)[None, ...]


def compress_text_encoder(fp32_path: Path, out_path: Path):
    """Store token_emb as FP16 (cast after Gather) and Transformer 2D weights as per-channel INT8.
    Preserves >0.9995 cosine similarity while shrinking ~255 MB -> ~91 MB.
    """
    from onnx import TensorProto, helper, numpy_helper

    m = onnx.load(str(fp32_path))
    g = m.graph
    new_inits = []
    actions = {}
    for init in list(g.initializer):
        arr = numpy_helper.to_array(init)
        if arr.dtype != np.float32 or arr.ndim != 2:
            new_inits.append(init)
            continue
        if arr.shape == (49408, 512):
            new_inits.append(numpy_helper.from_array(arr.astype(np.float16), name=init.name))
            actions[init.name] = "fp16_gather"
        elif arr.size >= 512 * 512 and "reprta" not in init.name:
            maxv = np.maximum(np.max(np.abs(arr), axis=0), 1e-8).astype(np.float32)
            scale = maxv / 127.0
            q = np.clip(np.round(arr / scale[None, :]), -127, 127).astype(np.int8)
            new_inits.append(numpy_helper.from_array(q, name=init.name + "_q"))
            new_inits.append(numpy_helper.from_array(scale, name=init.name + "_s"))
            actions[init.name] = ("dq", init.name + "_q", init.name + "_s")
        else:
            new_inits.append(init)

    del g.initializer[:]
    g.initializer.extend(new_inits)
    out_nodes = []
    for n in g.node:
        if n.op_type == "Gather" and actions.get(n.input[0]) == "fp16_gather":
            orig_out = n.output[0]
            n.output[0] = orig_out + "_f16"
            out_nodes.append(n)
            out_nodes.append(helper.make_node("Cast", [orig_out + "_f16"], [orig_out], to=TensorProto.FLOAT))
        else:
            for inp in n.input:
                info = actions.get(inp)
                if isinstance(info, tuple) and info[0] == "dq":
                    out_nodes.append(helper.make_node("DequantizeLinear", [info[1], info[2]], [inp], axis=1))
                    actions[inp] = "done"
            out_nodes.append(n)
    del g.node[:]
    g.node.extend(out_nodes)
    m.ir_version = min(m.ir_version, 10)
    for op in m.opset_import:
        if not op.domain and op.version > 18:
            op.version = 18
    onnx.save(m, str(out_path))


def export_text_encoders(yoloe_wrapper_model, size: str) -> tuple[Path, Path, MobileCLIPTS]:
    print(f"=== [1/3] Exporting shared MobileCLIP2-B + YOLOE-26{size} reprta ===")
    clip_ts = NPU_CACHE / "mobileclip2_b.ts"
    if not clip_ts.is_file():
        clip_ts = Path(attempt_download_asset("mobileclip2_b.ts"))
    ts = MobileCLIPTS(torch.device("cpu"), weight=str(clip_ts))
    head = yoloe_wrapper_model.model[-1]

    clip_mod = CleanMobileClip2Text(ts.encoder, None).eval()
    reprta_mod = ReprtaHead(head.reprta).eval()
    full_mod = CleanMobileClip2Text(ts.encoder, head.reprta).eval()

    sample_tokens = ts.tokenize(["race car"]).to(torch.int32)  # (1, 77)
    with torch.no_grad():
        ref_clip = ts.encoder(sample_tokens).float()
        got_clip = clip_mod(sample_tokens)
        clip_err = (ref_clip - got_clip).abs().max().item()
        print(f"Reconstructed MobileCLIP2-B max abs diff vs TorchScript: {clip_err:.2e}")
        assert clip_err < 1e-4, f"Mismatch in reconstructed MobileCLIP2-B: {clip_err}"

    clip_q8_path = ASSETS / "yoloe_clip_text.onnx"
    if not clip_q8_path.is_file():
        clip_fp32_path = WORK / "yoloe_clip_text_fp32.onnx"
        with torch.no_grad():
            torch.onnx.export(
                clip_mod,
                (sample_tokens,),
                str(clip_fp32_path),
                input_names=["tokens"],
                output_names=["clip_emb"],
                opset_version=18,
                do_constant_folding=True,
                dynamo=False,
            )
        compress_text_encoder(clip_fp32_path, clip_q8_path)
        print(f"Shared CLIP text encoder saved: {clip_q8_path} ({clip_q8_path.stat().st_size / 1e6:.1f} MB)")
    else:
        print(f"Reusing shared CLIP text encoder: {clip_q8_path} ({clip_q8_path.stat().st_size / 1e6:.1f} MB)")

    reprta_path = ASSETS / f"yoloe26{size}_reprta.onnx"
    with torch.no_grad():
        torch.onnx.export(
            reprta_mod,
            (got_clip,),
            str(reprta_path),
            input_names=["clip_emb"],
            output_names=["tpe"],
            opset_version=18,
            do_constant_folding=True,
            dynamo=False,
        )
    rm = onnx.load(str(reprta_path))
    rm.ir_version = min(rm.ir_version, 10)
    for op in rm.opset_import:
        if not op.domain and op.version > 18:
            op.version = 18
    onnx.save(rm, str(reprta_path))
    print(f"Reprta head saved: {reprta_path} ({reprta_path.stat().st_size / 1e6:.2f} MB)")

    # Copy CLIP BPE vocab to assets
    import clip

    bpe_src = Path(clip.__file__).parent / "bpe_simple_vocab_16e6.txt.gz"
    bpe_dst = ASSETS / "clip_bpe.bin"
    shutil.copy2(bpe_src, bpe_dst)

    # Verify cosine similarity between PyTorch FP32 and 2-stage Android ONNX (INT8 CLIP + FP32 reprta)
    clip_sess = ort.InferenceSession(str(clip_q8_path), providers=["CPUExecutionProvider"])
    reprta_sess = ort.InferenceSession(str(reprta_path), providers=["CPUExecutionProvider"])
    test_words = [
        "race car", "car", "helmet", "headlight", "wheel", "person", "bus",
        "bird", "dog", "airplane", "motorcycle", "rear wing", "windshield",
        "red car", "driver", "tire",
    ]
    sims = []
    with torch.no_grad():
        for w in test_words:
            tok = ts.tokenize([w]).to(torch.int32)
            ref = full_mod(tok).numpy()[0]
            c = clip_sess.run(None, {"tokens": tok.numpy()})[0]
            got = reprta_sess.run(None, {"clip_emb": c})[0][0]
            sim = float(np.dot(ref, got) / (np.linalg.norm(ref) * np.linalg.norm(got)))
            sims.append(sim)
    print(f"Cosine similarity FP32 vs split ONNX across {len(test_words)} prompts: min={min(sims):.5f}, mean={np.mean(sims):.5f}")
    assert min(sims) > 0.985, f"Text encoder quantization degraded too much: min sim={min(sims)}"
    return clip_q8_path, reprta_path, ts


class MultiInputCalibReader(CalibrationDataReader):
    def __init__(self, samples: list[dict[str, np.ndarray]]):
        self._iter = iter(samples)

    def get_next(self):
        return next(self._iter, None)


def export_vision_qnn(yoloe_wrapper_model, clip_onnx: Path, reprta_onnx: Path, ts: MobileCLIPTS,
                      size: str, img_h: int, img_w: int, quant: str):
    if (img_h, img_w) == (448, 640):
        tag = f"yoloe26{size}"
        final_onnx = ASSETS / f"{tag}_qnn.onnx"
    elif quant == "mixed":
        tag = f"yoloe26{size}_{img_w}_int8"
        final_onnx = ASSETS / f"{tag}.onnx"
    else:
        tag = f"yoloe26{size}_{img_w}"
        final_onnx = ASSETS / f"{tag}_qnn.onnx"
    print(f"=== [2/3] Exporting Dynamic 2-Input {tag} ({img_w}x{img_h}, {quant}) Detection ONNX ===")
    yoloe_wrapper_model.eval()
    yoloe_wrapper_model.fuse()
    vision = DynamicYoloe26Detect(yoloe_wrapper_model, img_h, img_w).eval()

    clip_sess = ort.InferenceSession(str(clip_onnx), providers=["CPUExecutionProvider"])
    reprta_sess = ort.InferenceSession(str(reprta_onnx), providers=["CPUExecutionProvider"])

    def encode_prompts(words: list[str]) -> np.ndarray:
        arr = np.zeros((1, MAX_CLASSES, 512), dtype=np.float32)
        for i, w in enumerate(words[:MAX_CLASSES]):
            tok = ts.tokenize([w]).to(torch.int32).numpy()
            c = clip_sess.run(None, {"tokens": tok})[0]
            arr[0, i] = reprta_sess.run(None, {"clip_emb": c})[0][0]
        return arr

    bus_img = letterbox_rgb_float(ASSETS / "bus.jpg", img_h, img_w)
    bus_prompts = ["bus", "person", "wheel", "headlight", "windshield", "tie"]
    bus_tpe = encode_prompts(bus_prompts)

    with torch.no_grad():
        pt_out = vision(torch.from_numpy(bus_img), torch.from_numpy(bus_tpe)).numpy()[0]
    print(f"PyTorch wrapper top scores on bus.jpg (shape={pt_out.shape}):")
    for ci, name in enumerate(bus_prompts):
        s = pt_out[4 + ci]
        print(f"  [{ci}] {name:12s}: max_conf={s.max():.3f}, count>=0.30={(s >= 0.30).sum()}")
    unused_max = pt_out[4 + len(bus_prompts) :].max()
    print(f"  unused zero-slots max score: {unused_max:.6f}")

    raw_onnx = WORK / f"{tag}_det_fp32.onnx"
    with torch.no_grad():
        torch.onnx.export(
            vision,
            (torch.from_numpy(bus_img), torch.from_numpy(bus_tpe)),
            str(raw_onnx),
            input_names=["images", "tpe"],
            output_names=["output0"],
            opset_version=18,
            do_constant_folding=True,
            dynamo=False,
        )

    print(f"=== [3/3] Quantizing ({quant}) & Compiling QNN HTP v79 ===")
    pre_onnx = WORK / f"{tag}_det_pre.onnx"
    qdq_onnx = WORK / f"{tag}_det_qdq.onnx"
    ctx_onnx = WORK / f"{tag}_det_ctx.onnx"

    quant_pre_process(str(raw_onnx), str(pre_onnx))

    # Gather calibration images (coco128 / coco8 + bus.jpg)
    img_paths = [ASSETS / "bus.jpg"]
    for cand_dir in (
        NPU_CACHE / "datasets" / "coco128" / "images" / "train2017",
        NPU_CACHE / "datasets" / "coco8" / "images" / "train",
        NPU_CACHE / "datasets" / "coco8" / "images" / "val",
        ROOT.parent / "datasets" / "coco128" / "images" / "train2017",
        ROOT.parent / "datasets" / "coco8" / "images" / "train",
    ):
        if cand_dir.is_dir():
            img_paths.extend(sorted(cand_dir.glob("*.jpg"))[:28])
    img_paths = img_paths[:28]
    print(f"Calibration images: {len(img_paths)}")

    prompt_sets = [
        ["race car", "car", "helmet", "headlight", "wheel", "rear wing", "windshield", "person",
         "motorcycle", "truck", "bus", "tire", "driver", "flag", "cone", "barrier"],
        ["person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck",
         "bird", "cat", "dog", "horse", "backpack", "umbrella", "handbag", "tie"],
        ["bus", "person", "wheel", "headlight", "windshield", "tie"],
        ["formula 1 car", "gt race car", "sports car", "racing helmet", "car front", "tail light",
         "exhaust", "cockpit", "pit crew", "camera", "lens", "phone", "laptop", "chair", "bottle", "cup"],
    ]
    encoded_sets = [encode_prompts(ps) for ps in prompt_sets]

    calib_samples = []
    for idx, p in enumerate(img_paths):
        im = letterbox_rgb_float(p, img_h, img_w)
        tpe = encoded_sets[idx % len(encoded_sets)]
        calib_samples.append({"images": im, "tpe": tpe})
    zeros_im = np.zeros((1, img_h, img_w, 3), dtype=np.float32)
    ones_im = np.ones((1, img_h, img_w, 3), dtype=np.float32)
    calib_samples.append({"images": zeros_im, "tpe": encoded_sets[0]})
    calib_samples.append({"images": ones_im, "tpe": encoded_sets[1]})

    if quant == "w8a16":
        qdq_config = get_qnn_qdq_config(
            str(pre_onnx),
            MultiInputCalibReader(calib_samples),
            activation_type=QuantType.QUInt16,
            weight_type=QuantType.QUInt8,
            per_channel=True,
        )
        quantize(str(pre_onnx), str(qdq_onnx), qdq_config)
        qdq_sess = ort.InferenceSession(str(qdq_onnx), providers=["CPUExecutionProvider"])
        qdq_out = qdq_sess.run(None, {"images": bus_img, "tpe": bus_tpe})[0][0]
    else:
        pre_model = onnx.load(str(pre_onnx))
        overrides = {
            "tpe": [{"quant_type": QuantType.QUInt16}],
            "output0": [{"quant_type": QuantType.QUInt16}],
        }
        for node in pre_model.graph.node:
            is_backbone = node.name.startswith("/layers.")
            if not is_backbone and node.op_type not in ("Constant", "Shape", "Transpose"):
                for out in node.output:
                    if out:
                        overrides[out] = [{"quant_type": QuantType.QUInt16}]
                for inp in node.input:
                    if inp == "tpe":
                        overrides[inp] = [{"quant_type": QuantType.QUInt16}]
        print(f"QUInt16 override tensors: {len(overrides)}")
        qdq_config = get_qnn_qdq_config(
            str(pre_onnx),
            MultiInputCalibReader(calib_samples),
            activation_type=QuantType.QUInt8,
            weight_type=QuantType.QUInt8,
            per_channel=True,
            init_overrides=overrides,
        )
        quantize(str(pre_onnx), str(qdq_onnx), qdq_config)
        use_rgb_bytes(qdq_onnx)
        qdq_sess = ort.InferenceSession(str(qdq_onnx), providers=["CPUExecutionProvider"])
        bus_u8 = np.clip(np.round(bus_img * 255.0), 0, 255).astype(np.uint8)
        qdq_out = qdq_sess.run(None, {"images": bus_u8, "tpe": bus_tpe})[0][0]

    print(f"QDQ ({quant}) simulated top scores on bus.jpg:")
    for ci, name in enumerate(bus_prompts):
        s = qdq_out[4 + ci]
        print(f"  [{ci}] {name:12s}: max_conf={s.max():.3f}, count>=0.30={(s >= 0.30).sum()}")
    print(f"  unused zero-slots max score: {qdq_out[4 + len(bus_prompts) :].max():.6f}")

    # Compile to QNN HTP v79 EPContext binary
    ctx_onnx.unlink(missing_ok=True)
    option, soc_model = QNN_HTP_TARGETS["79"]
    ep_options = {
        "htp_graph_finalization_optimization_mode": "3",
        "enable_htp_shared_memory_allocator": "0",
        "offload_graph_io_quantization": "0",
        option: "79" if option == "htp_arch" else soc_model,
    }
    opts = ort.SessionOptions()
    opts.add_session_config_entry("ep.context_enable", "1")
    opts.add_session_config_entry("ep.context_file_path", str(ctx_onnx))
    opts.add_session_config_entry("ep.context_embed_mode", "1")
    qnn_session(qdq_onnx, opts, ep_options)
    assert ctx_onnx.exists(), "QNN context binary not created!"

    ctx_model = onnx.load(str(ctx_onnx))
    nodes = ctx_model.graph.node
    print(f"Compiled EPContext nodes: {len(nodes)} -> {[(n.domain, n.op_type) for n in nodes]}")
    assert len(nodes) == 1 and nodes[0].domain == "com.microsoft" and nodes[0].op_type == "EPContext"
    print("Inputs:", [(i.name, i.type.tensor_type.elem_type, [d.dim_value for d in i.type.tensor_type.shape.dim]) for i in ctx_model.graph.input])
    print("Outputs:", [(o.name, o.type.tensor_type.elem_type, [d.dim_value for d in o.type.tensor_type.shape.dim]) for o in ctx_model.graph.output])

    ctx_model.ir_version = 13
    for op in ctx_model.opset_import:
        if not op.domain:
            op.version = 18
    onnx.checker.check_model(ctx_model)
    onnx.save(ctx_model, str(final_onnx))
    print(f"SUCCESS! Saved Android HTP v79 {tag} to {final_onnx} ({final_onnx.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--size", choices=("s", "m", "l"), default="l")
    parser.add_argument("--imgsz", nargs=2, type=int, default=[640, 960], metavar=("H", "W"))
    parser.add_argument("--quant", choices=("mixed", "w8a16"), default="mixed")
    parser.add_argument("--reprta-only", action="store_true")
    args = parser.parse_args()

    NPU_CACHE.mkdir(parents=True, exist_ok=True)
    WORK.mkdir(parents=True, exist_ok=True)
    os.chdir(NPU_CACHE)
    m = YOLOE(f"yoloe-26{args.size}-seg.pt")
    os.chdir(WORK)
    clip_onnx, reprta_onnx, ts = export_text_encoders(m.model, args.size)
    if not args.reprta_only:
        export_vision_qnn(m.model, clip_onnx, reprta_onnx, ts,
                          args.size, args.imgsz[0], args.imgsz[1], args.quant)
