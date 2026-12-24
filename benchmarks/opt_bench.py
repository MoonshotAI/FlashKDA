# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Benchmark / correctness harness for FlashKDA forward on Hopper.

Timing uses triton.testing.do_bench_cudagraph (per the sm90-hardware skill).
Correctness checks multi-round bitwise reproducibility plus comparison against
the exact torch reference (tests/torch_ref.py) and optionally the fp64
token-by-token recurrence.

Usage (inside the container):
    python benchmarks/opt_bench.py --cases fast --state fp32
    python benchmarks/opt_bench.py --cases all --state bf16 --prof
    python benchmarks/opt_bench.py --cases fast --state fp32 --check
"""

import argparse
import math
import os
import sys
import time

import torch
import torch.nn.functional as F
import triton.testing as tt

import flash_kda

HEAD_DIM = 128
_LOG2E = 1.0 / math.log(2.0)

CASES = [
    (96, "fixed", [8192]),
    (96, "mixed_varlen", [1300, 547, 2048, 963, 271, 3063]),
    (96, "uniform_varlen", [1024] * 8),
    (64, "fixed", [8192]),
    (64, "mixed_varlen", [1300, 547, 2048, 963, 271, 3063]),
    (64, "uniform_varlen", [1024] * 8),
]
FAST_CASES = [0, 3]


def _gate_parameters(num_heads, device):
    A_log = torch.log(
        torch.empty(num_heads, dtype=torch.float32, device=device).uniform_(1.0, 16.0)
    )
    dt = torch.exp(
        torch.rand(num_heads * HEAD_DIM, dtype=torch.float32, device=device)
        * (math.log(0.1) - math.log(0.001))
        + math.log(0.001)
    ).clamp_(min=1e-4)
    dt_bias = dt + torch.log(-torch.expm1(-dt))
    return A_log, dt_bias.view(num_heads, HEAD_DIM)


def _randn(shape, dtype, device, scale=1.0):
    return (torch.randn(shape, dtype=torch.float32, device=device) * scale).to(dtype)


def make_inputs(num_heads, seq_lens, state_dtype, device, seed=0):
    torch.manual_seed(seed)
    total_tokens = sum(seq_lens)
    A_log, dt_bias = _gate_parameters(num_heads, device)
    q = _randn((1, total_tokens, num_heads, HEAD_DIM), torch.bfloat16, device, 0.5)
    k = _randn((1, total_tokens, num_heads, HEAD_DIM), torch.bfloat16, device, 0.5)
    v = _randn((1, total_tokens, num_heads, HEAD_DIM), torch.bfloat16, device, 0.5)
    g = _randn((1, total_tokens, num_heads, HEAD_DIM), torch.bfloat16, device, 0.5)
    beta = _randn((1, total_tokens, num_heads), torch.bfloat16, device, 0.5)
    scale = 1.0 / math.sqrt(HEAD_DIM)
    cu_seqlens = None
    if len(seq_lens) > 1:
        cu_seqlens = torch.tensor(
            [0] + list(torch.cumsum(torch.tensor(seq_lens), 0).tolist()),
            device=device, dtype=torch.long,
        )
    init = _randn((len(seq_lens), num_heads, HEAD_DIM, HEAD_DIM), torch.float32, device, 0.25)
    if state_dtype is not None:
        init = init.to(state_dtype)
    return [q, k, v, g, beta, A_log, dt_bias, scale, init, cu_seqlens]


def make_runner(q, k, v, g, beta, A_log, dt_bias, scale, init, cu_seqlens, state_dtype):
    out = torch.empty_like(q)
    final = None if state_dtype is None else torch.empty_like(init)
    kwargs = dict(cu_seqlens=cu_seqlens) if cu_seqlens is not None else {}
    if state_dtype is None:
        def run():
            flash_kda.fwd(q, k, v, g, beta, scale, out, A_log=A_log, dt_bias=dt_bias,
                          lower_bound=-5.0, **kwargs)
            return out, None
    else:
        def run():
            flash_kda.fwd(q, k, v, g, beta, scale, out, A_log=A_log, dt_bias=dt_bias,
                          lower_bound=-5.0, initial_state=init, final_state=final,
                          **kwargs)
            return out, final
    return run


def bench(run, rep=50, warmup=5):
    for _ in range(warmup):
        run()
    torch.cuda.synchronize()
    ms = tt.do_bench_cudagraph(run, rep=rep, return_mode="median")
    return ms


def profile_kernels(run, n=3):
    from torch.profiler import ProfilerActivity, profile

    for _ in range(2):
        run()
    torch.cuda.synchronize()
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
        for _ in range(n):
            run()
        torch.cuda.synchronize()
    rows = []
    for evt in prof.key_averages():
        if evt.device_time_total > 0 and "kda" in evt.key.lower() or "prepare" in evt.key.lower() or "recurrence" in evt.key.lower():
            rows.append((evt.key, evt.device_time_total / 1e3 / n, evt.count / n))
    rows.sort(key=lambda x: -x[1])
    for key, ms, cnt in rows:
        print(f"      kernel: {ms:8.4f} ms  x{cnt:.1f}  {key[:110]}")


def rel_l2(a, b):
    a = a.float(); b = b.float()
    return ((a - b).pow(2).mean().sqrt() / (b.pow(2).mean().sqrt() + 1e-12)).item()


def check(q, k, v, g, beta, A_log, dt_bias, scale, init, cu_seqlens, run, exact_ref):
    outs = []
    for _ in range(3):
        o, s = run()
        torch.cuda.synchronize()
        outs.append((o.clone(), None if s is None else s.clone()))
    bitwise = all(
        torch.equal(outs[0][0], o) and (outs[0][1] is None or torch.equal(outs[0][1], s))
        for o, s in outs[1:]
    )
    print(f"    bitwise_consistent(3 rounds): {bitwise}")
    if exact_ref:
        sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "tests"))
        from torch_ref import torch_ref
        o_ref = torch.zeros_like(q)
        s_ref = None if init is None else torch.zeros_like(init)
        torch_ref(q, k, v, g, beta, scale, o_ref, A_log=A_log, dt_bias=dt_bias,
                  lower_bound=-5.0, initial_state=None if init is None else init.clone(),
                  final_state=s_ref, cu_seqlens=cu_seqlens)
        torch.cuda.synchronize()
        print(f"    vs torch_ref exact: out_equal={torch.equal(outs[0][0], o_ref)}"
              + (f" out_rel_l2={rel_l2(outs[0][0], o_ref):.3e}" if not torch.equal(outs[0][0], o_ref) else "")
              + (f" state_equal={torch.equal(outs[0][1], s_ref)}" if s_ref is not None else ""))
    return outs[0]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--cases", choices=["fast", "all"], default="fast")
    p.add_argument("--state", choices=["fp32", "bf16", "none"], default="fp32")
    p.add_argument("--prof", action="store_true")
    p.add_argument("--exact", action="store_true")
    p.add_argument("--check", action="store_true")
    p.add_argument("--rep", type=int, default=50)
    args = p.parse_args()

    state_dtype = {"fp32": torch.float32, "bf16": torch.bfloat16, "none": None}[args.state]
    case_ids = FAST_CASES if args.cases == "fast" else list(range(len(CASES)))
    total = 0.0
    for cid in case_ids:
        H, name, seq_lens = CASES[cid]
        args_t = make_inputs(H, seq_lens, state_dtype, "cuda")
        run = make_runner(*args_t, state_dtype)
        ms = bench(run, rep=args.rep)
        total += ms
        print(f"  H={H:2d} {name:15s} state={args.state:4s}: {ms:.4f} ms")
        if args.prof:
            profile_kernels(run)
        if args.check:
            check(*args_t, run, args.exact)
    print(f"  total={total:.4f} ms")


if __name__ == "__main__":
    main()
