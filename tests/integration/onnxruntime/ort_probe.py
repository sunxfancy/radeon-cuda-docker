# SPDX-License-Identifier: MPL-2.0
import json, sys, os
import numpy as np
import onnxruntime as ort
import onnx
from onnx import helper as h, TensorProto as T

print(ort.__version__,ort.get_available_providers())
opts=ort.SessionOptions()
opts.enable_profiling=True
opts.intra_op_num_threads=2
opts.add_session_config_entry("session.disable_cpu_ep_fallback","1")
opts.graph_optimization_level=ort.GraphOptimizationLevel.ORT_DISABLE_ALL
x=np.random.default_rng(1).normal(size=(16,32)).astype('f')
w=np.random.default_rng(2).normal(size=(32,8)).astype('f')
ref=x@w
tensor=lambda name,arr:h.make_tensor_value_info(name,T.FLOAT,arr.shape)
graph=h.make_graph([h.make_node("MatMul",["x","w"],["y"])],"test",
                   [tensor("x",x),tensor("w",w)],[tensor("y",ref)])
model=h.make_model(graph,opset_imports=[h.make_opsetid("",17)],ir_version=9)
feed={"x":x,"w":w}
source=model.SerializeToString()
if os.getenv("RCD_NET"):
    source="/net/resnet18.onnx"
    feed={"input":np.load("/net/input.npy")}
    ref=ort.InferenceSession(source,providers=["CPUExecutionProvider"]).run(None,feed)[0]
s=ort.InferenceSession(source,opts,providers=["CUDAExecutionProvider"])
s.disable_fallback()
assert "CUDAExecutionProvider" in s.get_providers()
actual=s.run(None,feed)[0]
events=json.load(open(s.end_profiling()))
nodes=[e["args"]["provider"] for e in events if e.get("cat")=="Node" and e.get("args",{}).get("provider")]
print("nodes",len(nodes),set(nodes),"max abs",abs(actual-ref).max(),"top",actual.argmax(),ref.argmax())
assert nodes and set(nodes)=={"CUDAExecutionProvider"}
np.testing.assert_allclose(actual,ref,rtol=1e-3,atol=3e-4)
print("PASS ONNX Runtime CUDA")
