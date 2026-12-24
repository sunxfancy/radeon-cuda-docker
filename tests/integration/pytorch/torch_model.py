# SPDX-License-Identifier: MPL-2.0
"""Train a reproducible MNIST reference on CPU, then validate CUDA inference."""
import copy
import gzip
import struct
from pathlib import Path

import torch
from torch import nn


def dataset(split, count):
    def read(kind, header):
        with gzip.open(Path('/mnist') / f'{split}-{kind}-ubyte.gz') as f:
            assert f.read(4*len(header)) == struct.pack('>'+'I'*len(header), *header)
            return torch.frombuffer(bytearray(f.read()), dtype=torch.uint8)
    x = read('images-idx3', (2051,count,28,28)).reshape(count,784)
    y = read('labels-idx1', (2049,count)).reshape(count)
    return x.float().div_(255), y.long()


torch.set_num_threads(4)
torch.manual_seed(42)
train, labels = dataset('train',60000)
test, truth = dataset('t10k',10000)
ref = nn.Sequential(nn.Linear(784,128,bias=False), nn.ReLU(),
                    nn.Linear(128,10,bias=False))
opt = torch.optim.Adam(ref.parameters(), lr=0.003)
for epoch in range(4):
    for ids in torch.randperm(len(train)).split(256):
        opt.zero_grad(set_to_none=True)
        loss = nn.functional.cross_entropy(ref(train[ids]), labels[ids])
        loss.backward()
        opt.step()
    print('CPU training epoch',epoch+1,'last loss',loss.item())

ref.eval()
with torch.inference_mode():
    gpu = copy.deepcopy(ref).cuda()
    assert all(p.is_cuda for p in gpu.parameters())
    for n in (4,128,508,512,516,2048):
        values = torch.tensor([float('nan'),float('inf'),-float('inf'),-1.,0.,1.,-4.,3.])
        v = values.repeat((n+7)//8)[:n]
        torch.testing.assert_close(torch.relu(v.cuda()).cpu(),torch.relu(v), equal_nan=True)
    print('ReLU edges PASS')
    layers = []
    def capture(module, inputs, output):
        assert inputs[0].is_cuda and output.is_cuda
        layers.append(output)
    for layer in gpu:
        layer.register_forward_hook(capture)
    maxerr = [0.0]*len(gpu)
    results = []
    for batch in test.split(256):
        layers.clear()
        logits = gpu(batch.cuda())
        assert len(layers)==len(ref) and logits.is_cuda
        expected = batch
        for i, layer in enumerate(ref):
            expected = layer(expected)
            actual = layers[i].cpu()
            torch.testing.assert_close(actual,expected,rtol=1e-4,atol=2e-5)
            maxerr[i] = max(maxerr[i], (actual-expected).abs().max().item())
        results.append(logits.cpu())
    output = torch.cat(results)
    assert torch.isfinite(output).all()
    predictions = output.argmax(1)
    baseline = ref(test).argmax(1)
    correct = int((predictions==truth).sum())
    agree = int((predictions==baseline).sum())
    print('Max abs error by layer',maxerr)
    print('Correct GPU',correct,'CPU',int((baseline==truth).sum()),'agreement',agree,'of',len(test))
    assert correct>=9500 and agree==len(test)
    print('MNIST PASS')
