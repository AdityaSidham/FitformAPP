"""small.py in.onnx out.onnx : stores every big weight as whole numbers from -127 to 127 with one scale per channel. The runtime turns them back into ordinary numbers as it loads."""
import sys, numpy as np, onnx
from onnx import helper as h, numpy_helper as nh, TensorProto as T
m = onnx.load(sys.argv[1]); g = m.graph; keep, extra = [], []; print("opset", [o.version for o in m.opset_import], "nodes", len(g.node))
for t in g.initializer:
    a = nh.to_array(t)
    if a.dtype != np.float32 or a.size < 2048: keep.append(t); continue
    ax = a.ndim - 1 if a.ndim == 2 else 0; other = tuple(i for i in range(a.ndim) if i != ax); s = np.maximum(np.abs(a).max(axis=other, keepdims=True), 1e-9) / 127
    n = t.name; keep += [nh.from_array(np.round(a / s).astype(np.int8), n + "_i"), nh.from_array(s.astype(np.float32), n + "_s")]
    extra += [h.make_node("Cast", [n + "_i"], [n + "_f"], to=T.FLOAT), h.make_node("Mul", [n + "_f", n + "_s"], [n])]
del g.initializer[:]; g.initializer.extend(keep); nodes = list(g.node); del g.node[:]; g.node.extend(extra + nodes); names = {t.name for t in keep}
ins = [i for i in g.input if i.name == "input"]; del g.input[:]; g.input.extend(ins); onnx.checker.check_model(m); onnx.save(m, sys.argv[2])
