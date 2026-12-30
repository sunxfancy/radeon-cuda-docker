# SPDX-License-Identifier: MPL-2.0
"""Five small application-level CPU/CUDA comparisons, one per process."""
import hashlib
from pathlib import Path
import sys

import numpy as np
from PIL import Image
import torch
import torchvision
from torchvision import models
from torchvision.transforms.functional import pil_to_tensor

root = Path("/assets")


def photo(width, height):
    image = Image.open(root / "bus.jpg").convert("RGB").resize((width, height))
    return pil_to_tensor(image).float().div(255).contiguous()


def compare(name, ref, gpu, atol, rtol=0):
    assert not ref.is_cuda and gpu.is_cuda
    torch.cuda.synchronize()
    out = gpu.cpu()
    assert torch.isfinite(out).all() and torch.isfinite(ref).all()
    diff = (out - ref).abs()
    print(name, tuple(out.shape), "max_abs", diff.max().item(), "mean_abs", diff.float().mean().item())
    torch.testing.assert_close(out, ref, atol=atol, rtol=rtol)


def palette():
    pixels = photo(64, 80).permute(1, 2, 0).reshape(-1, 3).contiguous()
    seeds = pixels[torch.randperm(len(pixels))[:8]]

    def run(device):
        x, centers = pixels.to(device), seeds.to(device)
        for _ in range(6):
            labels = torch.cdist(x, centers, compute_mode="donot_use_mm_for_euclid_dist").argmin(1)
            counts = torch.bincount(labels, minlength=8)
            sums = torch.zeros_like(centers).index_add_(0, labels, x)
            centers = torch.where(counts[:, None] > 0, sums / counts[:, None].clamp_min(1), centers)
        return centers, labels

    cpu, gpu = run("cpu"), run("cuda")
    compare("centers", cpu[0], gpu[0], 2e-5)
    compare("labels", cpu[1], gpu[1], 0)
    print("palette RGB", (gpu[0].cpu() * 255).round().int().tolist())


def whisper():
    from transformers import WhisperFeatureExtractor
    from torch.overrides import TorchFunctionMode

    class TraceFFT(TorchFunctionMode):
        def __torch_function__(self, func, types, args=(), kwargs=None):
            result = func(*args, **(kwargs or {}))
            if func is torch.stft:
                devices.append(result.device.type)
            return result

    devices = []
    extractor = WhisperFeatureExtractor(chunk_length=2)
    t = np.arange(32000, dtype=np.float32) / 16000
    signal = np.sin(2 * np.pi * (300 * t + 600 * t**2)) * 0.4
    signal += np.random.default_rng(42).normal(0, 0.01, t.shape)
    with TraceFFT():
        cpu, gpu = [extractor(signal, sampling_rate=16000, return_tensors="pt",
                              device=d).input_features for d in ("cpu", "cuda")]
    torch.cuda.synchronize()
    print("FFT devices", devices, "features", gpu.shape, "max_abs", (cpu-gpu).abs().max().item())
    assert devices == ["cpu", "cuda"] and torch.isfinite(gpu).all()
    torch.testing.assert_close(gpu.cpu(), cpu, rtol=1e-4, atol=2e-4)


def pretrained(factory, weights):
    path = root / weights.url.rsplit("/", 1)[1]
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    assert digest.startswith(path.stem.rsplit("-", 1)[1])
    print(path.name, digest)
    model = factory(weights=None)
    model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    return model.eval()


def shuffle():
    weights = models.ShuffleNet_V2_X0_5_Weights.DEFAULT
    model = pretrained(models.shufflenet_v2_x0_5, weights)
    x = weights.transforms()(Image.open(root / "bus.jpg").convert("RGB"))[None]
    cpu = model(x)
    gpu = model.cuda()(x.cuda())
    compare("logits", cpu, gpu, 1e-3, 1e-4)
    top = gpu.cpu().topk(5).indices
    print("top5", [weights.meta["categories"][i] for i in top[0]])
    assert torch.equal(cpu.topk(5).indices, top)


def segment():
    weights = models.segmentation.LRASPP_MobileNet_V3_Large_Weights.DEFAULT
    model = pretrained(lambda weights: models.segmentation.lraspp_mobilenet_v3_large(
        weights=weights, weights_backbone=None), weights)
    x = weights.transforms(resize_size=192)(photo(192, 256))[None]
    cpu = model(x)["out"]
    gpu = model.cuda()(x.cuda())["out"]
    compare("segmentation", cpu, gpu, 1e-3, 1e-4)
    labels = gpu.cpu().argmax(1)
    print("mask mismatches", (labels != cpu.argmax(1)).sum().item())
    print("classes", [weights.meta["categories"][i] for i in labels.unique()])
    assert torch.equal(cpu.argmax(1), labels)


def flow():
    from torch.overrides import TorchFunctionMode

    class NativeSampler(TorchFunctionMode):
        calls = 0

        def __torch_function__(self, func, types, args=(), kwargs=None):
            if func is torch.nn.functional.grid_sample and args[0].is_cuda:
                self.calls += 1
                with torch.backends.cudnn.flags(enabled=False):
                    return func(*args, **(kwargs or {}))
            return func(*args, **(kwargs or {}))

    weights = models.optical_flow.Raft_Small_Weights.DEFAULT
    model = pretrained(models.optical_flow.raft_small, weights)
    image = photo(168, 136)
    a, b = weights.transforms()(image[:, 2:130, 4:164], image[:, :128, :160])
    a, b = a[None].contiguous(), b[None].contiguous()
    cpu = model(a, b)
    with NativeSampler() as sampler:
        gpu = model.cuda()(a.cuda(), b.cuda())
    print("native CUDA grid samples", sampler.calls)
    assert sampler.calls == 48
    assert len(cpu) == len(gpu) == 12
    for i, (ref, actual) in enumerate(zip(cpu, gpu)):
        compare(f"iteration {i+1}", ref, actual, 1e-4, 1e-5)
    field = gpu[-1].cpu()[0, :, 16:-16, 16:-16].flatten(1)
    median = field.median(1).values
    print("flow median", median.tolist())
    torch.testing.assert_close(median, torch.tensor([4., 2.]), atol=0.5, rtol=0)


if __name__ == "__main__":
    torch.manual_seed(42)
    print(sys.argv[1], torch.cuda.get_device_name(), torch.cuda.get_device_capability(),
          torch.__version__, torchvision.__version__)
    with torch.inference_mode():
        {"palette": palette, "whisper": whisper, "shuffle": shuffle, "segment": segment, "flow": flow}[sys.argv[1]]()
    print("PASS", sys.argv[1])
