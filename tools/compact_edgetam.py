"""Derive the three-slot 768 HTP attention model from its calibrated five-slot graph.

Run with the same Python environment as export_edgetam_rect.py.
"""
import numpy as np
import onnx
from onnx import numpy_helper as nh


def compact(model):
    # Anchor, second DRM position, most recent RAM. The Android caller supplies
    # the most recent valid DRM in the middle slot.
    keep = (0, 2, 4)
    counts = {5: 3, 20: 12, 2560: 1536, 2580: 1548}
    selected = np.concatenate([np.arange(i*512, (i+1)*512) for i in keep] +
                              [np.arange(2560+i*4, 2560+(i+1)*4) for i in keep])
    for tensor in model.graph.input:
        if tensor.name in ('mem_feats','obj_ptrs','slot_mask','ptr_mask'):
            dim = tensor.type.tensor_type.shape.dim[1]
            assert dim.dim_value == 5
            dim.dim_value = 3
    shapes = {node.input[1] for node in model.graph.node if node.op_type in ('Reshape','Expand')}
    tables = {'mem_pos_full_quantized','cos_k_quantized','sin_k_quantized'}
    for t in model.graph.initializer:
        if t.name in shapes:
            x = nh.to_array(t).copy()
            for old,new in counts.items():
                x[x == old] = new
        elif t.name in tables:
            assert t.dims[1] == 2580
            x = nh.to_array(t)[:,selected,:]
            tables.remove(t.name)
        else:
            continue
        t.CopyFrom(nh.from_array(x,t.name))
    assert not tables
    del model.graph.value_info[:]
    model = onnx.shape_inference.infer_shapes(model,strict_mode=True)
    onnx.checker.check_model(model)
    return model


if __name__ == '__main__':
    from export_edgetam_rect import WORK, ASSETS, compile_htp79
    tag = 'edgetam768fast_mem_attn'
    src = WORK / 'edgetam768_mem_attn_qdq.onnx'
    dst = WORK / (tag + '_qdq.onnx')
    onnx.save(compact(onnx.load(src)),dst)
    compile_htp79(dst, ASSETS / (tag + '.onnx'),tag)
