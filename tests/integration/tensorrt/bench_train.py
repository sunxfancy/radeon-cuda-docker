# SPDX-License-Identifier: MPL-2.0
"""Deterministic CPU training and independent reference for the TensorRT test."""
import gzip
import numpy as np
import torch


def load(split):
    def read(part, offset):
        with gzip.open(f"/mnist/{split}-{part}.gz") as f:
            return torch.from_numpy(np.frombuffer(f.read(), np.uint8, offset=offset).copy())
    return (read("images-idx3-ubyte", 16).reshape(-1, 784).float()/255,
            read("labels-idx1-ubyte", 8).long())


torch.set_num_threads(4)
torch.manual_seed(971)
x, y = load("train")
net = torch.nn.Sequential(torch.nn.Linear(784, 64), torch.nn.ReLU(), torch.nn.Linear(64, 10))
optimizer = torch.optim.Adam(net.parameters(), lr=.003)
for epoch in range(3):
    for ids in torch.randperm(len(x)).split(256):
        optimizer.zero_grad()
        torch.nn.functional.cross_entropy(net(x[ids]), y[ids]).backward()
        optimizer.step()
x, y = load("t10k")
with torch.no_grad():
    ref = net(x)
    accuracy = (ref.argmax(1)==y).float().mean().item()
    print("CPU test accuracy", accuracy)
    if accuracy < .94:
        raise RuntimeError("undertrained")
    np.savez("/tmp/mnist.npz", x=x.numpy(), y=y.numpy(), ref=ref.numpy(),
             **{f"p{i}":p.numpy() for i,p in enumerate(net.parameters())})
