# SPDX-License-Identifier: MPL-2.0
import os
import statistics as st
import sys
import time

import torch as t
import torch.nn.functional as F

print(t.__version__, t.cuda.get_device_name())
if sys.platform == "win32" and not t.version.hip:
    raise RuntimeError("The Windows baseline needs ROCm PyTorch")
adapter = t.version.cuda and os.getenv("DIRECT") != "1"
if adapter:
    import aot_flash
t.set_grad_enabled(False)
t.set_num_threads(4)


def bench(name, fn, loops=20):
    print("begin", name)
    for _ in range(3):
        y = fn()
    t.cuda.synchronize()
    times = []
    for _ in range(7 if direct else 9):
        start = time.perf_counter()
        for i in range(loops):
            y = fn()
        t.cuda.synchronize()
        times.append(round((time.perf_counter() - start) * 1e6 / loops, 2))
    if adapter:
        print("flash calls", aot_flash.calls)
    print(name, st.median(times), "us", times, y.cpu().float().abs().mean().item())
    return y.cpu().float()


def rand(*shape):
    return t.randn(*shape).half().cuda()


t.manual_seed(117)
direct = os.getenv("DIRECT") == "1"
if len(sys.argv) == 1:
    for s, q in [(128, 128), (512, 512), (2048, 1), (2048, 2048)]:
        if direct and s > 512:
            break
        a, b, c = [rand(1, 8, n, 64) for n in (q, s, s)]

        def eager(a=a, b=b, c=c):
            return ((a @ b.transpose(-2, -1)) * 0.125).softmax(-1) @ c

        ref = F.scaled_dot_product_attention(*[x.cpu().float() for x in (a, b, c)])
        for name, fn in [
            ("eager", eager),
            ("sdpa", lambda a=a, b=b, c=c: F.scaled_dot_product_attention(a, b, c)),
        ]:
            try:
                out = bench(f"{name}-{q}x{s}", fn, 30 if direct or q > 512 else 150)
                error = (out - ref).abs().max().item()
                print("error", error)
                if not error < 0.002:
                    raise ValueError(error)
            except Exception as e:
                raise RuntimeError(name) from e
    if direct:
        sys.exit(0)
    for n in [1024, 1048576]:
        x = rand(n)
        t.testing.assert_close(
            bench("silu" + str(n), lambda x=x: F.silu(x), 500),
            F.silu(x.cpu().float()),
            atol=0.004,
            rtol=0.002,
        )
        t.testing.assert_close(
            bench(
                "norm" + str(n),
                lambda x=x: F.layer_norm(x.view(-1, 1024), (1024,)),
                500,
            ),
            F.layer_norm(x.cpu().float().view(-1, 1024), (1024,)),
            atol=0.004,
            rtol=0.002,
        )

else:
    if adapter:
        t.backends.cuda.enable_cudnn_sdp(False)
    import transformers
    from transformers import AutoModelForCausalLM

    print(transformers.__version__)
    path = "/model" if t.version.cuda else os.environ["RCD_MODEL"]
    m = (
        AutoModelForCausalLM.from_pretrained(
            path,
            local_files_only=True,
            torch_dtype=t.float16,
            attn_implementation="sdpa",
        )
        .eval()
        .cuda()
    )
    ids = t.tensor(
        [
            [
                151644,
                872,
                198,
                3838,
                374,
                279,
                6722,
                315,
                9822,
                30,
                151645,
                198,
                151644,
                77091,
                198,
            ]
        ]
    ).cuda()

    def step():
        t.cuda.synchronize()
        return time.perf_counter()

    steps = 64
    for r in range(5):
        start = step()
        out = m(ids, use_cache=True)
        tok = out.logits[:, -1].argmax(-1, keepdim=True)
        pre = step()
        tokens = [tok]
        for j in range(steps):
            out = m(tok, past_key_values=out.past_key_values, use_cache=True)
            tok = out.logits[:, -1].argmax(-1, keepdim=True)
            tokens.append(tok)
        end = step()
        print(
            "qwen",
            r,
            round(1000 * (pre - start), 3),
            round(steps / (end - pre), 3),
            [x.item() for x in tokens],
        )
    if t.version.cuda:
        print("flash calls", aot_flash.calls)
