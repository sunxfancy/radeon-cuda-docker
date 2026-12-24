# SPDX-License-Identifier: MPL-2.0
from pathlib import Path
import hashlib
import os
import sys
import torch
from torchvision import models

torch.set_num_threads(4)
torch.manual_seed(123)
name = sys.argv[1]
weights = models.get_model_weights(name).DEFAULT
root = Path('/weights')
if '--native' in sys.argv:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    if not torch.version.hip:
        raise RuntimeError("Native benchmark requires a ROCm build")
    print("HIP",torch.version.hip)
    root = Path(sys.argv[sys.argv.index('--native')+1])
    os.environ['RCD_MEASURE']='1'
path = root / weights.url.split('/')[-1]
assert hashlib.sha256(path.read_bytes()).hexdigest().startswith(path.stem.split('-')[-1])
model = models.get_model(name, weights=None)
model.load_state_dict(torch.load(path, map_location='cpu', weights_only=True))
model.eval()
from PIL import Image
photo = weights.transforms()(Image.open(root/'dog.jpg').convert('RGB'))
x = photo.unsqueeze(0) if os.getenv("RCD_MEASURE") else torch.stack([photo,torch.randn_like(photo)])
with torch.inference_mode():
    ref = model(x)
    print(name, path.name, 'CPU', ref.shape, ref.argmax(1).tolist())
    profile = bool(os.getenv("RCD_LAYER_PROFILE") or "--profile" in sys.argv)
    if profile:
        alternate = x.flip(-1).contiguous()
        other_ref = model(alternate)
    model.cuda()
    assert all(t.is_cuda for t in model.parameters())
    if os.getenv('RCD_VISION'):
        from vision_ops import VisionOps
        ops=VisionOps()
        with ops:
            out=model(x.cuda())
        print('GPU adapters',ops.counts)
    else:
        out=model(x.cuda())
    assert out.is_cuda
    y = out.cpu()
    print('max error', (ref-y).abs().max().item(), 'GPU top1', y.argmax(1).tolist())
    torch.testing.assert_close(y, ref, atol=0.001,rtol=0.0001)
    assert torch.equal(y.argmax(1),ref.argmax(1))
    print('Photo',weights.meta['categories'][y[0].argmax()], 'top5',y[0].topk(5).indices.tolist())
    print(name, 'PASS')
    if os.getenv("RCD_MEASURE"):
        from rcd_measure import measure
        print(torch.cuda.get_device_name(0))
        gpu = x.cuda()
        measure(name, torch.__version__, lambda: model(gpu).cpu().numpy(), ref.numpy())
        if profile:
            alt = alternate.cuda()
            torch.cuda.synchronize()
            streams = [torch.cuda.Stream(),torch.cuda.Stream()]
            pending = []
            for i in range(8):
                choose = (i + i//2) % 2
                with torch.cuda.stream(streams[i%2]):
                    pending.append((model((gpu,alt)[choose]), (ref,other_ref)[choose]))
            torch.cuda.synchronize()
            for output, expected in pending:
                torch.testing.assert_close(output.cpu(),expected,atol=0.001,rtol=0.0001)
            print("PASS alternate inputs on two streams")
            from time import perf_counter_ns
            from collections import defaultdict
            totals = defaultdict(int)
            starts = {}
            def start(layer, args):
                starts[layer] = perf_counter_ns()
            def stop(layer, args, result):
                totals[type(layer).__name__] += perf_counter_ns()-starts[layer]
            for layer in model.modules():
                if not list(layer.children()):
                    layer.register_forward_pre_hook(start)
                    layer.register_forward_hook(stop)
            for i in range(10):
                y = model(gpu).cpu()
            torch.testing.assert_close(y,ref,atol=0.001,rtol=0.0001)
            print("HOST_MS", {k:v/1e7 for k,v in totals.items()})
