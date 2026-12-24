# SPDX-License-Identifier: MPL-2.0
import ctypes,sys
cuda=ctypes.CDLL("libcuda.so.1")
assert cuda.cuInit(0)==0
device=ctypes.create_string_buffer(256)
assert cuda.cuDeviceGetName(device,256,0)==0
print(device.value)
import tensorrt_lean_bindings as trt
print('TRT',trt.__version__)
logger=trt.Logger(trt.Logger.VERBOSE)
runtime=trt.Runtime(logger)
assert runtime
print("PASS TensorRT Lean runtime creation")
