# SPDX-License-Identifier: MPL-2.0
"""Build and execute a TensorRT FP32 ReLU or ResNet18. No deserialization of external engines."""
import sys
import ctypes as c
import tensorrt_bindings as trt
import numpy as np

cuda=c.CDLL("libcudart.so.12")
def check(code):
    if code: raise RuntimeError(f"CUDA Runtime error {code}")
check(cuda.cudaSetDevice(0))
device = c.create_string_buffer(256)
check(c.CDLL("libcuda.so.1").cuDeviceGetName(device,256,0))
print("device", device.value)
log=trt.Logger(trt.Logger.VERBOSE)
print("TensorRT",trt.__version__)
builder=trt.Builder(log)
config=builder.create_builder_config()
network=builder.create_network(0)
resnet = "--resnet18" in sys.argv
split = resnet and "--prefix" not in sys.argv and "--single" not in sys.argv
if resnet:
    parser = trt.OnnxParser(network, log)
    path = "/tmp/features.onnx" if split else "/net/resnet18.onnx"
    if "--prefix" in sys.argv:
        path = "/tmp/prefix.onnx"
    if not parser.parse_from_file(path):
        raise RuntimeError([str(parser.get_error(i)) for i in range(parser.num_errors)])
    # Keep the residual add independent from convolution tactic selection.
    # Retain every original node and the original first output.
    if "--prefix" not in sys.argv and "--fused" not in sys.argv:
        conv_outputs = {network.get_layer(i).get_output(0).name
                        for i in range(network.num_layers)
                        if network.get_layer(i).type == trt.LayerType.CONVOLUTION}
        for i in range(network.num_layers):
            layer = network.get_layer(i)
            if layer.type == trt.LayerType.ELEMENTWISE:
                for j in range(layer.num_inputs):
                    tensor = layer.get_input(j)
                    if tensor.name in conv_outputs and not tensor.is_network_output:
                        network.mark_output(tensor)
    config.clear_flag(trt.BuilderFlag.TF32)
    config.builder_optimization_level = 3
    print("Building ResNet18", network.num_layers, "layers")
    x, y = network.get_input(0), network.get_output(0)
else:
    x=network.add_input("x",trt.float32,(1,16))
    y=network.add_activation(x,trt.ActivationType.RELU).get_output(0)
    y.name="y"
    network.mark_output(y)
    print("Building ReLU")
plan=builder.build_serialized_network(network,config)
if plan is None: raise RuntimeError("TensorRT engine build failed")
runtime=trt.Runtime(log)
engine=runtime.deserialize_cuda_engine(plan)
context=engine.create_execution_context()
a=np.load("/net/input.npy") if resnet else np.arange(-8,8,dtype=np.float32)
mid = c.c_void_p()
if split:
    # Myelin requires optimization level zero for the final matrix multiply.
    # Both engines share the same device buffer and non-default stream.
    head = builder.create_network(0)
    hp = trt.OnnxParser(head, log)
    if not hp.parse_from_file("/tmp/head.onnx"):
        raise RuntimeError([str(hp.get_error(i)) for i in range(hp.num_errors)])
    hc = builder.create_builder_config()
    hc.clear_flag(trt.BuilderFlag.TF32)
    hc.builder_optimization_level = 0
    hp_plan = builder.build_serialized_network(head,hc)
    if hp_plan is None:
        raise RuntimeError("Classifier build failed")
    classifier = runtime.deserialize_cuda_engine(hp_plan)
    head_ctx = classifier.create_execution_context()
    inp = head.get_input(0)
    if tuple(y.shape) != tuple(inp.shape) or inp.dtype != trt.float32 or y.dtype != trt.float32:
        raise ValueError("Incompatible engine interface")
    check(cuda.cudaMalloc(c.byref(mid), int(np.prod(y.shape))*4))
    if not context.set_tensor_address(y.name,mid.value) or not head_ctx.set_tensor_address(inp.name,mid.value):
        raise RuntimeError("Intermediate binding failed")
    y = head.get_output(0)
out=np.empty(tuple(y.shape), dtype=np.float32)
if resnet and tuple(a.shape) != tuple(x.shape): raise ValueError("input shape")
stream=c.c_void_p()
check(cuda.cudaStreamCreate(c.byref(stream)))
src,dst=c.c_void_p(),c.c_void_p()
for name,p,size in ((x.name,src,a.nbytes),(y.name,dst,out.nbytes)):
    check(cuda.cudaMalloc(c.byref(p),size))
    target = head_ctx if split and p is dst else context
    if not target.set_tensor_address(name,p.value): raise RuntimeError(name)
    if p.value % 256: raise RuntimeError("unaligned allocation")
extras = []
for i in range(1, network.num_outputs):
    t = network.get_output(i)
    if t.dtype != trt.float32 or min(t.shape) <= 0:
        raise ValueError(t.name)
    buf = c.c_void_p()
    check(cuda.cudaMalloc(c.byref(buf),int(np.prod(t.shape))*4))
    if not context.set_tensor_address(t.name,buf.value):
        raise RuntimeError(t.name)
    extras.append(buf)


def execute():
    if not context.execute_async_v3(stream.value):
        raise RuntimeError("TensorRT enqueue failed")
    if split and not head_ctx.execute_async_v3(stream.value):
        raise RuntimeError("Classifier enqueue failed")
    check(cuda.cudaStreamSynchronize(stream))
    check(cuda.cudaMemcpy(c.c_void_p(out.ctypes.data),dst,out.nbytes,2))
    return out


for a in (a,) if resnet else (a, np.linspace(5,-2,16,dtype=np.float32), -np.ones_like(a), np.arange(16,dtype=np.float32)**2):
    check(cuda.cudaMemcpy(src,c.c_void_p(a.ctypes.data),a.nbytes,1))
    execute()
    if resnet:
        expected = np.load("/tmp/res18-cpu.npy")
        print("shape",out.shape,"argmax",out.argmax(),expected.argmax(),"max abs",np.max(np.abs(out-expected)))
        np.testing.assert_allclose(out,expected,rtol=1e-3,atol=1e-3,equal_nan=False)
        if out.argmax()!=expected.argmax(): raise RuntimeError("argmax mismatch")
        if "--prefix" not in sys.argv:
            from rcd_measure import measure
            measure("ResNet18-TRT",trt.__version__,execute,expected,1e-3,1e-3)
        print("PASS ResNet18 prefix" if "--prefix" in sys.argv else "PASS ResNet18")
        continue
    np.testing.assert_array_equal(out.ravel(),np.maximum(a,0))
    print("PASS ReLU",a.min(),a.max())
for buf in extras:
    check(cuda.cudaFree(buf))
if split: check(cuda.cudaFree(mid))
check(cuda.cudaFree(src))
check(cuda.cudaFree(dst))
check(cuda.cudaStreamDestroy(stream))
print("PASS TensorRT engine execution")
