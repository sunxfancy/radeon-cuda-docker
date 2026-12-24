# SPDX-License-Identifier: MPL-2.0
"""TensorRT 10.8 FP32 MNIST, with CPU weights and references from bench_train."""
import ctypes as c
import numpy as np
import tensorrt_bindings as trt
from rcd_measure import measure

cuda = c.CDLL("libcudart.so.12")


def check(code):
    if code:
        raise RuntimeError(f"CUDA status {code}")


check(cuda.cudaSetDevice(0))
name = c.create_string_buffer(256)
check(c.CDLL("libcuda.so.1").cuDeviceGetName(name,256,0))
print("device", name.value, "TensorRT", trt.__version__)
batch = 16
data = dict(np.load("/tmp/mnist.npz"))
log = trt.Logger(trt.Logger.VERBOSE)
builder = trt.Builder(log)
config = builder.create_builder_config()
# Default Myelin autotuning cannot obtain valid timing costs on this driver.
config.builder_optimization_level = 0
config.clear_flag(trt.BuilderFlag.TF32)
network = builder.create_network(0)
x = network.add_input("pixels", trt.float32, (batch,784))
weights = []


def constant(w):
    weights.append(np.ascontiguousarray(w))
    return network.add_constant(w.shape,weights[-1]).get_output(0)


def linear(x, i):
    w = constant(data[f"p{i}"].T)
    bias = constant(data[f"p{i+1}"][None])
    op = trt.MatrixOperation.NONE
    prod = network.add_matrix_multiply(x,op,w,op).get_output(0)
    return network.add_elementwise(prod,bias,trt.ElementWiseOperation.SUM).get_output(0)


hidden = network.add_activation(linear(x,0), trt.ActivationType.RELU).get_output(0)
y = linear(hidden,2)
y.name = "logits"
network.mark_output(y)
plan = builder.build_serialized_network(network,config)
if plan is None:
    raise RuntimeError("MNIST build failed")
runtime = trt.Runtime(log)
engine = runtime.deserialize_cuda_engine(plan)
ctx = engine.create_execution_context()
stream = c.c_void_p()
check(cuda.cudaStreamCreate(c.byref(stream)))
src,dst = c.c_void_p(),c.c_void_p()
out = np.empty((batch,10),np.float32)
for key,buf,n in (("pixels",src,batch*784*4),("logits",dst,out.nbytes)):
    check(cuda.cudaMalloc(c.byref(buf),n))
    if not ctx.set_tensor_address(key,buf.value):
        raise RuntimeError(key)


def upload(a):
    check(cuda.cudaMemcpy(src,c.c_void_p(a.ctypes.data),a.nbytes,1))


def run():
    if not ctx.execute_async_v3(stream.value):
        raise RuntimeError("enqueue")
    check(cuda.cudaStreamSynchronize(stream))
    check(cuda.cudaMemcpy(c.c_void_p(out.ctypes.data),dst,out.nbytes,2))
    return out


actual = np.empty_like(data["ref"])
for i in range(0,len(actual),batch):
    upload(data["x"][i:i+batch])
    actual[i:i+batch] = run()
ref = data["ref"]
print("test",actual.shape,"accuracy",np.mean(actual.argmax(1)==data["y"]),
      "max_abs",abs(actual-ref).max(),"top1 differences",np.sum(actual.argmax(1)!=ref.argmax(1)))
np.testing.assert_allclose(actual,ref,atol=1e-3,rtol=1e-4,equal_nan=False)
np.testing.assert_array_equal(actual.argmax(1),ref.argmax(1))
upload(data["x"][:batch])
measure("MNIST-784-64-10",trt.__version__,run,ref[:batch])
check(cuda.cudaFree(src))
check(cuda.cudaFree(dst))
check(cuda.cudaStreamDestroy(stream))
