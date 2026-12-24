# SPDX-License-Identifier: MPL-2.0
import os
import numpy as np
import tensorflow as tf

tf.config.set_soft_device_placement(False)
name = os.environ["RCD_IMAGENET"]
apps = tf.keras.applications
preprocess = {"MobileNetV2": apps.mobilenet_v2, "EfficientNetB0": apps.efficientnet,
              "ResNet50": apps.resnet50}[name].preprocess_input
if os.getenv("RCD_TF_ROOT"):
    print("TensorFlow",tf.__version__,tf.__file__)
    assert tf.__version__=="2.18.0" and tf.__file__.startswith("/usr/")
    with tf.device("/CPU:0"):
        img=tf.io.decode_jpeg(tf.io.read_file("/dog.jpg"),channels=3)
        side=min(img.shape[:2])
        square=tf.image.resize_with_crop_or_pad(img,side,side)
        pixels=tf.image.resize(square,(224,224),antialias=True).numpy()[None,...]
else:
    photo=tf.keras.utils.load_img("/dog.jpg",target_size=(224,224),interpolation="bilinear",keep_aspect_ratio=True)
    pixels=np.asarray(photo,dtype=np.float32)[None,...]
data = preprocess(pixels)
with tf.device("/CPU:0"):
    model = getattr(apps, name)(weights="imagenet")
    ref = model(tf.constant(data), training=False).numpy()
    print(name, "layers", len(model.layers), "CPU", ref.argmax(), ref.max())
with tf.device("/GPU:0"):
    out = model(tf.constant(data), training=False)
    if "GPU:0" not in out.device:
        raise RuntimeError(out.device)
    actual = out.numpy()
print(name, "GPU", actual.argmax(), actual.max(), "max_abs_error", abs(actual-ref).max())
np.testing.assert_allclose(actual, ref, atol=2e-4, rtol=2e-3)
np.testing.assert_equal(actual.argmax(), ref.argmax())
print("PASS", name, out.device)
if os.getenv("RCD_MEASURE"):
    from rcd_measure import measure
    with tf.device("/GPU:0"):
        gpu = tf.constant(data)
        measure(name, tf.__version__, lambda: model(gpu, training=False).numpy(), ref, 2e-4, 2e-3)
        if os.getenv("RCD_COMPARE_GRAPH"):
            @tf.function(autograph=False, jit_compile=False)
            def forward(x):
                return model(x, training=False)

            def graph_run():
                result = forward(gpu)
                if "GPU:0" not in result.device:
                    raise RuntimeError(result.device)
                return result.numpy()

            measure(name+"-graph", tf.__version__, graph_run, ref, 2e-4, 2e-3)
