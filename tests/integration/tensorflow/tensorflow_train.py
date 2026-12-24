# SPDX-License-Identifier: MPL-2.0
import gzip
import numpy as np
import tensorflow as tf

tf.config.set_soft_device_placement(False)
tf.keras.utils.set_random_seed(31)
def batch(kind,offset,count):
    with gzip.open(f"/mnist/train-{kind}.gz") as f:
        f.read(offset)
        return np.frombuffer(f.read(count),np.uint8)
x=batch("images-idx3-ubyte",16,128*784).reshape(128,784).astype("float32")/255.
labels=batch("labels-idx1-ubyte",8,128)
y=np.eye(10,dtype="float32")[labels]
L=tf.keras.layers
def create():
    return tf.keras.Sequential([L.Input((784,)),L.Dense(64,activation="relu"),L.Dense(10)])
with tf.device("/CPU:0"):
    cpu=create()
    weights=cpu.get_weights()
def train(device,model):
    with tf.device(device):
        model.set_weights(weights)
        opt=tf.keras.optimizers.SGD(learning_rate=0.05)
        a,b=tf.constant(x),tf.constant(y)
        losses=[]
        for i in range(5):
            with tf.GradientTape() as tape:
                pred=model(a,training=True)
                loss=tf.reduce_mean(tf.square(pred-b))
            grads=tape.gradient(loss,model.trainable_weights)
            for t in [pred,loss,*grads]:
                assert device[1:] in t.device, t.device
            opt.apply_gradients(zip(grads,model.trainable_weights))
            losses.append(loss.numpy())
        print(device,losses)
        assert losses[-1]<losses[0]
        return losses,model.get_weights()
ref,params=train("/CPU:0",cpu)
with tf.device("/GPU:0"):
    gpu=create()
    assert all("GPU:0" in v.handle.device for v in gpu.trainable_weights)
actual,updated=train("/GPU:0",gpu)
np.testing.assert_allclose(actual,ref,rtol=1e-4,atol=1e-6)
for a,b in zip(params,updated):
    np.testing.assert_allclose(a,b,atol=1e-5,rtol=1e-4)
print("PASS TensorFlow MLP SGD 5 steps")
