# SPDX-License-Identifier: MPL-2.0
"""Small, offline GPU data-frame tests with independent CPU reference values."""
from collections import Counter

import cudf
import cupy as cp


def check(label, actual, expected):
    cp.cuda.runtime.deviceSynchronize()
    if actual != expected:
        raise AssertionError(f"{label}: {str(actual)[:300]} != {str(expected)[:300]}")
    print("PASS", label)


def join(left, right):
    a = cudf.DataFrame(dict(k=[k for k, _ in left], v=[v for _, v in left]))
    b = cudf.DataFrame(dict(k=[k for k, _ in right], b=[v for _, v in right]))
    result = a.merge(b, on="k", how="inner").to_arrow().to_pydict()
    actual = Counter(zip(result["k"], result["v"], result["b"]))
    expected = Counter((k, v, w) for k, v in left for key, w in right if k == key)
    check(f"join {len(left)} x {len(right)}", actual, expected)


print(cudf.__version__, cp.cuda.runtime.getDeviceProperties(0)["name"])
keys = [1, 2, 1, 3, 2]
values = [7, 4, 5, -3, 8]
df = cudf.DataFrame(dict(k=keys, v=values))
join(list(zip(keys, values)), [(2, 2), (3, 6)])
join([(i % 17, i) for i in range(65)], [(2, 8), (2, 9), (5, -3), (16, 6)])
join([(1, 10), (2, 20)], [(3, 30)])
check("column", (df.v * 3 + df.k).to_arrow().to_pylist(), [22, 14, 16, -6, 26])
check("sum", int(df.v.sum()), 21)
check("sort", df.v.sort_values().to_arrow().to_pylist(), sorted(values))
for data in (values, list(range(513))):
    s = cudf.Series(data)
    check(f"filter {len(data)}", s[s > 4].to_arrow().to_pylist(), [x for x in data if x > 4])
g = df.groupby("k").v.sum().sort_index()
check("group keys", g.index.to_arrow().to_pylist(), [1, 2, 3])
check("group sums", g.to_arrow().to_pylist(), [12, 12, -3])
