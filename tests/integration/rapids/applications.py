# SPDX-License-Identifier: MPL-2.0
"""Offline application checks for CUDA per-thread stream routing."""
import json
import os

import cupy as cp
import numpy as np


def pagerank():
    import cudf
    import cugraph

    graph = cugraph.Graph(directed=True)
    edges = cudf.DataFrame({"src": [0, 1, 2, 2], "dst": [1, 2, 0, 1]})
    graph.from_cudf_edgelist(edges, source="src", destination="dst", renumber=False)
    ranks = cugraph.pagerank(graph, tol=1e-6).sort_values("vertex")
    cp.cuda.runtime.deviceSynchronize()
    np.testing.assert_array_equal(ranks.vertex.to_numpy(), [0, 1, 2])
    actual = ranks.pagerank.to_numpy()
    ref = np.ones(3) / 3
    for _ in range(200):
        ref = .05 + .85 * np.array([ref[2] / 2, ref[0] + ref[2] / 2, ref[1]])
    np.testing.assert_allclose(actual, ref, atol=1e-5, rtol=0)
    print("PASS PageRank", cugraph.__version__, actual, "max error", abs(actual - ref).max())


def classifier():
    import xgboost as xgb

    x = np.arange(128, dtype=np.float32).reshape(64, 2)
    y = (x[:, 0] >= 64).astype(np.float32)

    def train(device):
        params = dict(device=device, tree_method="hist", objective="binary:logistic",
                      max_depth=2, nthread=1, seed=0)
        return xgb.train(params, xgb.DMatrix(x, label=y), num_boost_round=3)

    model = train("cuda")
    device = json.loads(model.save_config())["learner"]["generic_param"]["device"]
    data = cp.asarray(x)
    prediction = model.inplace_predict(data)
    cp.cuda.runtime.deviceSynchronize()
    assert device.startswith("cuda") and isinstance(prediction, cp.ndarray)
    actual = prediction.get()
    ref = train("cpu").inplace_predict(x)
    np.testing.assert_array_equal(actual > .5, y)
    np.testing.assert_allclose(actual, ref, atol=1e-5, rtol=0)
    print("PASS XGBoost", xgb.__version__, device, actual.shape, "max error", abs(actual - ref).max())


print(cp.cuda.runtime.getDeviceProperties(0)["name"])
{"pagerank": pagerank, "xgboost": classifier}[os.environ["WORKLOAD"]]()
