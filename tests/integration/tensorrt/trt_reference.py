# SPDX-License-Identifier: MPL-2.0
import numpy as np
import onnxruntime as ort

import sys

model = "/net/resnet18.onnx"
if "--prefix" in sys.argv:
    import onnx
    onnx.utils.extract_model(model, "/tmp/prefix.onnx", ["input"], ["/layer1/layer1.0/relu/Relu_output_0"])
    model = "/tmp/prefix.onnx"
elif "--single" not in sys.argv:
    import onnx
    graph = onnx.load(model).graph
    cut, = [n.output[0] for n in graph.node if n.op_type == "GlobalAveragePool"]
    onnx.utils.extract_model(model, "/tmp/features.onnx", ["input"], [cut])
    onnx.utils.extract_model(model, "/tmp/head.onnx", [cut], [graph.output[0].name])
session = ort.InferenceSession(model, providers=["CPUExecutionProvider"])
result, = session.run(None, {"input": np.load("/net/input.npy")})
print("CPU reference", result.shape, result.argmax())
np.save("/tmp/res18-cpu.npy", result)
