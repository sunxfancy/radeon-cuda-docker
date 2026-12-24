# SPDX-License-Identifier: MPL-2.0
import gzip
import numpy as np
import tensorflow as tf

tf.config.set_soft_device_placement(False)
tf.keras.utils.set_random_seed(208)
assert tf.config.list_physical_devices("GPU")

def load(split,n):
    def read(kind,offset):
        with gzip.open(f"/mnist/{split}-{kind}.gz") as f:
            return np.frombuffer(f.read(),np.uint8,offset=offset)
    x=read("images-idx3-ubyte",16).reshape(-1,28,28,1)[:n].astype("float32")/255
    return x,read("labels-idx1-ubyte",8)[:n].astype("int32")

L=tf.keras.layers
def make(name):
    layers=[L.Input((28,28,1))]
    if name=="cnn":
        layers += [L.Conv2D(8,5,strides=2,activation="relu"), L.MaxPooling2D(2), L.Conv2D(16,3,activation="relu"), L.BatchNormalization()]
    layers += [L.Flatten(),L.Dense(64,activation="relu"),L.Dense(10,activation="softmax")]
    return tf.keras.Sequential(layers)

train,labels=load("train",8192)
test,truth=load("t10k",10000)
for name in ("mlp","autoencoder","cnn"):
    with tf.device("/CPU:0"):
        ae=name=="autoencoder"
        model=(tf.keras.Sequential([L.Input((28,28,1)),L.Flatten(),
            L.Dense(128,activation="relu"),L.Dense(32,activation="relu"),
            L.Dense(128,activation="relu"),L.Dense(784),L.Reshape((28,28,1))])
            if ae else make(name))
        model.compile("adam","mse" if ae else tf.keras.losses.SparseCategoricalCrossentropy(from_logits=False),jit_compile=False)
        model.fit(train,train if ae else labels,epochs=3,batch_size=128,verbose=0)
        ref=np.concatenate([model(batch,training=False).numpy() for batch in np.split(test,40)])
        print(name,"CPU",np.mean((ref-test)**2) if ae else np.mean(ref.argmax(1)==truth))
    with tf.device("/GPU:0"):
        batches=[]
        for batch in np.split(test,40):
            out=model(tf.constant(batch),training=False)
            if "GPU:0" not in out.device:
                raise RuntimeError(out.device)
            batches.append(out.numpy())
        actual=np.concatenate(batches)
    print(name,"samples",len(actual),"max_abs_error",np.max(np.abs(ref-actual)))
    assert len(actual)==10000 and np.isfinite(actual).all()
    np.testing.assert_allclose(actual,ref,rtol=1e-3,atol=1e-4)
    if ae:
        mse=np.mean((actual-test)**2)
        assert mse<.06
        print("PASS",name,out.device,"MSE",mse)
        continue
    acc=np.mean(actual.argmax(1)==truth)
    assert acc>.85
    print("PASS",name,out.device,"accuracy",acc,"disagreements",np.sum(actual.argmax(1)!=ref.argmax(1)))
