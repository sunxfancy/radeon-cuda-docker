# SPDX-License-Identifier: MPL-2.0
import numpy as np
import tensorflow as tf
tf.config.set_soft_device_placement(False)
x=np.random.default_rng(42).normal(size=(4,12,12,8)).astype('float32')
for op,window,padding in [(fn,k,pad) for fn in (tf.nn.max_pool2d,tf.nn.avg_pool2d) for k,pad in ((2,'VALID'),(3,'SAME'))]:
    with tf.device('/CPU:0'):
        ref=op(tf.constant(x),window,1 if padding=='SAME' else 2,padding).numpy()
    with tf.device('/GPU:0'):
        y=op(tf.constant(x),window,1 if padding=='SAME' else 2,padding)
        np.testing.assert_allclose(y.numpy(),ref,atol=1e-6)
        print('PASS',op.__name__,padding,y.device)
for width in (8,10,128):
    data=np.random.default_rng(23).normal(size=(250,width)).astype('float32')
    for op in (tf.nn.softmax,tf.reduce_max,tf.reduce_sum):
        with tf.device('/CPU:0'):
            ref=op(tf.constant(data),axis=-1).numpy()
        with tf.device('/GPU:0'):
            y=op(tf.constant(data),axis=-1)
            np.testing.assert_allclose(y.numpy(),ref,atol=1e-5,rtol=1e-5)
            print('PASS',op.__name__,width,y.device)

# Also execute both PTX forms in isolation with asymmetric lanes, signed
# zero, NaNs and subnormals. TensorFlow may select different Fatbins.
import ctypes as c
drv=c.CDLL("libcuda.so.1")
import struct
s=b""".version 8.0
.target sm_80
.address_size 64
.visible .entry half_cmp(.param .u64 buf){
.reg .b64 addr;
.reg .b32 a,b,d;
.reg .b16 x,y,z;
ld.param.u64 addr,[buf];
ld.global.b32 a,[addr];
ld.global.b32 b,[addr+4];
set.eq.f16x2.f16x2 d,a,b;
st.global.b32 [addr+8],d;
mov.b32 {x,y},a;
set.eq.f16.f16 z,x,y;
st.global.b16 [addr+12],z;
ret;
}
"""
# Raw PTX bypasses the worker. Send one uncompressed sm_80 PTX record
# through the driver so the native worker handles both equality forms.
payload = s + bytes(8 - len(s) % 8)
# The final two words point to an empty options string at offset 72.
record = struct.pack('<HHIQIIHHIIIQQQQQ', 1, 0x101, 80, len(payload),
                     0, 64, 0, 8, 80, 0, 0, 0x41, 0, 0, 72, 0) + payload
image = struct.pack('<IHHQ', 0xba55ed50, 1, 16, len(record)) + record
m=c.c_void_p()
f=c.c_void_p()
assert not drv.cuModuleLoadData(c.byref(m),image)
assert not drv.cuModuleGetFunction(c.byref(f),m,b'half_cmp')
x=c.c_void_p()
assert not drv.cuMemAlloc_v2(c.byref(x),16)
ptrs=(c.c_void_p*1)(c.addressof(x))
for a,b,packed,scalar in [(0x40003c00,0x40000000,0x3c000000,0),(0x80000000,0x40008000,0x3c00,0x3c00),(0x7e007e00,0x7e007e00,0,0),(0x00010001,0x00010001,0x3c003c00,0x3c00)]:
 data=(c.c_uint*4)(a,b,0,0)
 assert not drv.cuMemcpyHtoD_v2(x,data,16)
 assert not drv.cuLaunchKernel(f,1,1,1,1,1,1,0,None,ptrs,None)
 assert not drv.cuMemcpyDtoH_v2(data,x,16)
 print([hex(v) for v in data])
 assert (data[2],data[3])==(packed,scalar)
print("PASS FP16 scalar and packed equality")
assert not drv.cuMemFree_v2(x)
assert not drv.cuModuleUnload(m)
