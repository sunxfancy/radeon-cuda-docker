# SPDX-License-Identifier: MPL-2.0
import tensorflow as tf
import numpy as np

import os,sys
print(sys.executable,tf.__version__,tf.__file__)
if os.getenv('RCD_TF_ROOT'):
    assert tf.__version__=='2.18.0' and tf.__file__.startswith('/usr/')
tf.config.set_soft_device_placement(False)
assert tf.config.list_physical_devices("GPU"), "No GPU"
with tf.device("/GPU:0"):
    x = tf.constant([[1., 2.], [3., 4.]])
    with tf.GradientTape() as tape:
        tape.watch(x)
        y = tf.matmul(x, x)
    assert "GPU:0" in y.device
    np.testing.assert_allclose(y.numpy(), [[7, 10], [15, 22]])
    print("PASS", tf.__version__, y.device, "matmul")
    g = tape.gradient(y, x, output_gradients=tf.ones_like(y))
    assert "GPU:0" in g.device
    np.testing.assert_allclose(g.numpy(), [[7, 11], [9, 13]])
    print("PASS", g.device, "gradient")
