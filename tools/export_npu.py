"""Run with uv run tools/export_npu.py from the Android project (Linux x86_64)."""
# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = [
#   "ultralytics==8.4.265", "onnx==1.24.0", "onnxruntime==1.32.0",
#   "onnxruntime-qnn==2.9.0", "onnxslim==0.1.101",
#   "torch==2.16.0", "torchvision==0.29.2",
# ]
# ///
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("YOLO_CONFIG_DIR", str(ROOT / ".npu" / "ultralytics_cfg"))

import onnx
from ultralytics import YOLO
from ultralytics.utils import SETTINGS

ASSETS = ROOT / "app/src/npu/assets"
SETTINGS["datasets_dir"] = str(ROOT / ".npu" / "datasets")


def input_size(name):
    if name == "center_s":
        return (320, 480)
    if name in ("yolo26l_960_qnn", "head_l_960"):
        return (640, 960)
    return (448, 640)


def prepare_android(path, name="yolo26n_qnn"):
    model = onnx.load(path)
    nodes = model.graph.node
    # Android ORT 1.29 supports IR <= 13. Only change the container for this
    # single compiled context. Never relabel general ONNX graphs.
    if (len(nodes) != 1 or nodes[0].domain != "com.microsoft"
            or nodes[0].op_type != "EPContext" or model.ir_version not in (13, 14)):
        raise ValueError("Unexpected QNN export. Check the exporter version.")
    h, w = input_size(name)
    for tensor, expected in [(model.graph.input[0], [1, h, w, 3]),
                             (model.graph.output[0], [1, 84, (h//32)*(w//32)*21])]:
        t = tensor.type.tensor_type
        dtype = onnx.TensorProto.UINT8 if name in ("head_s", "center_s", "head_l_960") and tensor.name == "images" else onnx.TensorProto.FLOAT
        if t.elem_type != dtype or [d.dim_value for d in t.shape.dim] != expected:
            raise ValueError(f"Unexpected tensor {tensor.name}")
    if model.graph.input[0].name != "images" or model.graph.output[0].name != "output0":
        raise ValueError("Unexpected input name")
    model.ir_version = 13
    for op in model.opset_import:
        if not op.domain:  # No standard ONNX nodes in this wrapper.
            op.version = 18
    onnx.checker.check_model(model)
    ASSETS.mkdir(parents=True, exist_ok=True)
    onnx.save(model, ASSETS / f"{name}.onnx")


def use_rgb_bytes(path):
    """Remove the exact inverse of RGB/255, keeping QNN's input scale unchanged."""
    model = onnx.load(path)
    graph = model.graph

    def consumer(value, op):
        nodes = [node for node in graph.node if value in node.input]
        if len(nodes) != 1 or nodes[0].op_type != op:
            raise ValueError(f"Expected one {op} consumer of {value}")
        return nodes[0]

    transpose = consumer("images", "Transpose")
    quant = consumer(transpose.output[0], "QuantizeLinear")
    dequant = consumer(quant.output[0], "DequantizeLinear")
    const = {i.name: i for i in graph.initializer}
    scale, zero = (const[i] for i in quant.input[1:])
    if (quant.input[1:] != dequant.input[1:] or zero.data_type != onnx.TensorProto.UINT8
            or onnx.numpy_helper.to_array(zero).item() != 0
            or abs(onnx.numpy_helper.to_array(scale).item() - 1/255) > 1e-9):
        raise ValueError("Expected scalar uint8 RGB calibration with scale 1/255 and zero point 0")
    graph.input[0].type.tensor_type.elem_type = onnx.TensorProto.UINT8
    dequant.input[0] = "images"
    transpose.input[0] = "dequantized"
    transpose.output[0] = dequant.output[0]
    dequant.output[0] = "dequantized"
    graph.node.remove(transpose)
    graph.node.remove(quant)
    graph.node.insert(list(graph.node).index(dequant)+1, transpose)
    onnx.checker.check_model(model)
    onnx.save(model, path)


def export_variant(name):
    # Ultralytics does not expose per-layer QDQ on the CLI. Override only the
    # QNN config factory for this export, leaving the installed package untouched.
    from unittest.mock import patch
    import onnxruntime.quantization.execution_providers.qnn as qnn
    from onnxruntime.quantization import QuantType as T
    original = qnn.get_qnn_qdq_config
    applied = False

    def mixed(path, *args, **kwargs):
        nonlocal applied
        overrides = {"output0": [{"quant_type": T.QUInt16}]}
        stages = set()
        for node in onnx.load(path).graph.node:
            if "/model.23/" in node.name and node.op_type not in ("Constant", "Shape"):
                for out in node.output:
                    overrides[out] = [{"quant_type": T.QUInt16}]
            if name == "lite4" and node.op_type == "Conv":
                for stage in (8, 22):
                    if f"/model.{stage}/" in node.name:
                        overrides[node.input[1]] = [{"quant_type": T.QInt4, "axis": 0, "symmetric": True}]
                        stages.add(stage)
        if len(overrides) < 20 or (name == "lite4" and stages != {8, 22}):
            raise ValueError("Unexpected YOLO26 graph. Check layer names.")
        kwargs.update(activation_type=T.QUInt8, init_overrides=overrides)
        applied = True
        return original(path, *args, **kwargs)

    standard = name in ("yolo26n_qnn", "yolo26s_qnn", "yolo26l_960_qnn")
    factory = original if standard else mixed
    checkpoint = {"head_m": "yolo26m.pt", "head_s": "yolo26s.pt", "center_s": "yolo26s.pt",
                  "yolo26s_qnn": "yolo26s.pt", "yolo26l_960_qnn": "yolo26l.pt",
                  "head_l_960": "yolo26l.pt"}.get(name, "yolo26n.pt")
    import onnxruntime.quantization as oq
    quantize = oq.quantize

    def quantize_model(source, output, *args, **kwargs):
        quantize(source, output, *args, **kwargs)
        if name in ("head_s", "center_s", "head_l_960"):
            use_rgb_bytes(output)

    with patch.object(qnn, "get_qnn_qdq_config", factory), patch.object(oq, "quantize", quantize_model):
        calib_data = "coco128.yaml" if name in ("yolo26l_960_qnn", "head_l_960") else "coco8.yaml"
        path = YOLO(checkpoint).export(format="qnn", name="79", imgsz=input_size(name),
                                         quantize="w8a16", data=calib_data)
    if not applied and not standard:
        raise RuntimeError("The mixed-precision config was not applied")
    prepare_android(path, name)


if __name__ == "__main__":
    work = ROOT / ".npu"
    work.mkdir(exist_ok=True)
    os.chdir(work)
    variants = sys.argv[1:] or ("head_s", "head_l_960")
    for variant in variants:
        export_variant(variant)
