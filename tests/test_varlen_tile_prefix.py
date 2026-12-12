"""Regression test for varlen Kernel 2 tile_prefix lookup across many sequences."""

import math
import pytest
import torch
import torch.nn.functional as F

if not torch.cuda.is_available():
    pytest.skip("requires CUDA", allow_module_level=True)

import flash_kda
from torch_ref import torch_ref


@pytest.mark.parametrize("state_dtype", [None, torch.bfloat16, torch.float32])
def test_varlen_many_sequences_matches_ref(state_dtype):
    """Verify varlen recurrence indexing matches torch_ref across many packed sequences."""
    H, D = 4, 128
    lower_bound = -5.0
    # Mix full tiles and partial tail lengths across N=128 sequences.
    seq_lens = [3 + (i * 7) % 45 for i in range(128)]
    T_total = sum(seq_lens)
    N = len(seq_lens)
    cu_seqlens = torch.tensor(
        [0] + list(torch.cumsum(torch.tensor(seq_lens), dim=0).tolist()),
        dtype=torch.long,
        device="cuda",
    )

    torch.manual_seed(42)
    q = F.normalize(torch.randn((1, T_total, H, D), dtype=torch.float32, device="cuda"), p=2, dim=-1).to(torch.bfloat16)
    k = F.normalize(torch.randn((1, T_total, H, D), dtype=torch.float32, device="cuda"), p=2, dim=-1).to(torch.bfloat16)
    v = torch.randn((1, T_total, H, D), dtype=torch.bfloat16, device="cuda")
    g = torch.randn((1, T_total, H, D), dtype=torch.bfloat16, device="cuda")
    beta = torch.randn((1, T_total, H), dtype=torch.bfloat16, device="cuda")
    A_log = torch.rand(H, dtype=torch.float32, device="cuda")
    dt_bias = torch.rand(H, D, dtype=torch.float32, device="cuda")
    scale = 1.0 / math.sqrt(D)

    if state_dtype is None:
        init_k = init_r = final_k = final_r = None
    else:
        init_k = torch.randn((N, H, D, D), dtype=torch.float32, device="cuda").to(torch.bfloat16).to(state_dtype)
        init_r = init_k.clone()
        final_k = torch.zeros(N, H, D, D, dtype=state_dtype, device="cuda")
        final_r = torch.zeros(N, H, D, D, dtype=state_dtype, device="cuda")

    out_kernel = torch.zeros_like(q)
    flash_kda.fwd(
        q, k, v, g, beta, scale, out_kernel,
        A_log=A_log, dt_bias=dt_bias, lower_bound=lower_bound,
        initial_state=init_k, final_state=final_k, cu_seqlens=cu_seqlens,
    )
    torch.cuda.synchronize()

    out_ref = torch.zeros_like(q)
    torch_ref(
        q, k, v, g, beta, scale, out_ref,
        A_log=A_log, dt_bias=dt_bias, lower_bound=lower_bound,
        initial_state=init_r, final_state=final_r, cu_seqlens=cu_seqlens,
    )

    assert torch.equal(out_kernel, out_ref)
    if final_k is not None:
        assert torch.equal(final_k, final_r)
