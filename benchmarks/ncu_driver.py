# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(__file__))
import torch
import flash_kda
from opt_bench import CASES, make_inputs, make_runner

p = argparse.ArgumentParser()
p.add_argument("--case", type=int, default=0)
p.add_argument("--state", choices=["fp32", "bf16", "none"], default="fp32")
p.add_argument("--calls", type=int, default=2)
args = p.parse_args()

H, name, seq_lens = CASES[args.case]
state_dtype = {"fp32": torch.float32, "bf16": torch.bfloat16, "none": None}[args.state]
t = make_inputs(H, seq_lens, state_dtype, "cuda")
run = make_runner(*t, state_dtype)
for _ in range(args.calls):
    run()
torch.cuda.synchronize()
