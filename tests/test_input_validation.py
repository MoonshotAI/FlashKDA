"""Tests for cu_seqlens contiguity, workspace bounds, and zero-length inputs."""

import pytest
import torch

if not torch.cuda.is_available():
    pytest.skip("requires CUDA", allow_module_level=True)

import flash_kda
from flash_kda_C import fwd as fwd_raw, get_workspace_size

D = 128
CHUNK = 16
PER_TILE_BYTES = 3 * CHUNK * D * 2 + D * 4 + 2 * CHUNK * CHUNK * 2


def _make_tensors(B, T, H):
    q = torch.randn((B, T, H, D), dtype=torch.bfloat16, device="cuda")
    k = torch.randn((B, T, H, D), dtype=torch.bfloat16, device="cuda")
    v = torch.randn((B, T, H, D), dtype=torch.bfloat16, device="cuda")
    g = torch.randn((B, T, H, D), dtype=torch.bfloat16, device="cuda")
    beta = torch.randn((B, T, H), dtype=torch.bfloat16, device="cuda")
    out = torch.empty_like(q)
    A_log = torch.rand(H, dtype=torch.float32, device="cuda")
    dt_bias = torch.rand(H, D, dtype=torch.float32, device="cuda")
    return q, k, v, g, beta, out, A_log, dt_bias


def test_non_contiguous_cu_seqlens_rejected():
    q, k, v, g, beta, out, A_log, dt_bias = _make_tensors(1, 32, 4)
    strided = torch.tensor([0, 999, 16, 999, 32], dtype=torch.long, device="cuda")[::2]
    assert not strided.is_contiguous()

    with pytest.raises(RuntimeError, match="cu_seqlens must be contiguous"):
        flash_kda.fwd(
            q, k, v, g, beta, 1.0, out,
            A_log=A_log, dt_bias=dt_bias, lower_bound=-5.0,
            cu_seqlens=strided,
        )


@pytest.mark.parametrize("values, match", [
    ([0, 16, 1000], "must end at T_total"),
    ([0, 16, 24], "must end at T_total"),
    ([8, 16, 32], "must start at 0"),
    ([0, 48, 32], "must be non-decreasing"),
])
def test_invalid_cu_seqlens_values_rejected(values, match):
    q, k, v, g, beta, out, A_log, dt_bias = _make_tensors(1, 32, 4)
    cu = torch.tensor(values, dtype=torch.long, device="cuda")

    with pytest.raises(RuntimeError, match=match):
        flash_kda.fwd(
            q, k, v, g, beta, 1.0, out,
            A_log=A_log, dt_bias=dt_bias, lower_bound=-5.0,
            cu_seqlens=cu,
        )


def test_undersized_workspace_rejected_fixed_and_varlen():
    # Fixed-length exact boundary - 1
    B, T, H = 2, 32, 4
    q, k, v, g, beta, out, A_log, dt_bias = _make_tensors(B, T, H)
    total_tiles_fixed = B * ((T + CHUNK - 1) // CHUNK)
    exact_fixed = H * total_tiles_fixed * PER_TILE_BYTES

    with pytest.raises(RuntimeError, match="workspace is too small"):
        fwd_raw(
            q, k, v, g, beta, 1.0, out,
            torch.empty(exact_fixed - 1, dtype=torch.uint8, device="cuda"),
            A_log, dt_bias, -5.0,
        )

    # Varlen exact boundary - 1 (including trailing (N + 1) * 4 tile_prefix bytes)
    q, k, v, g, beta, out, A_log, dt_bias = _make_tensors(1, 32, H)
    cu = torch.tensor([0, 16, 32], dtype=torch.long, device="cuda")
    N = 2
    total_tiles_varlen = (32 + CHUNK - 1) // CHUNK + N
    exact_varlen = H * total_tiles_varlen * PER_TILE_BYTES + (N + 1) * 4

    with pytest.raises(RuntimeError, match="workspace is too small"):
        fwd_raw(
            q, k, v, g, beta, 1.0, out,
            torch.empty(exact_varlen - 1, dtype=torch.uint8, device="cuda"),
            A_log, dt_bias, -5.0, None, None, cu,
        )

    for bad_args in [(-1, 4, 1), (32, -1, 1), (32, 4, -1)]:
        with pytest.raises(RuntimeError, match="non-negative"):
            get_workspace_size(*bad_args)


@pytest.mark.skipif(
    torch.cuda.get_device_capability()[0] < 9,
    reason="requires SM90+ for TMA kernel launch",
)
def test_exact_workspace_boundary_runs_fixed_and_varlen():
    B, T, H = 2, 32, 4
    q, k, v, g, beta, out, A_log, dt_bias = _make_tensors(B, T, H)
    exact_fixed = H * (B * ((T + CHUNK - 1) // CHUNK)) * PER_TILE_BYTES
    fwd_raw(
        q, k, v, g, beta, 1.0, out,
        torch.empty(exact_fixed, dtype=torch.uint8, device="cuda"),
        A_log, dt_bias, -5.0,
    )
    torch.cuda.synchronize()

    q, k, v, g, beta, out, A_log, dt_bias = _make_tensors(1, 32, H)
    cu = torch.tensor([0, 16, 32], dtype=torch.long, device="cuda")
    N = 2
    exact_varlen = H * ((32 + CHUNK - 1) // CHUNK + N) * PER_TILE_BYTES + (N + 1) * 4
    fwd_raw(
        q, k, v, g, beta, 1.0, out,
        torch.empty(exact_varlen, dtype=torch.uint8, device="cuda"),
        A_log, dt_bias, -5.0, None, None, cu,
    )
    torch.cuda.synchronize()


def test_misaligned_workspace_rejected():
    q, k, v, g, beta, out, A_log, dt_bias = _make_tensors(1, 32, 4)
    buf = torch.empty(get_workspace_size(32, 4, 1) + 16, dtype=torch.uint8, device="cuda")
    misaligned = buf[1:]

    with pytest.raises(RuntimeError, match="16-byte aligned"):
        fwd_raw(q, k, v, g, beta, 1.0, out, misaligned, A_log, dt_bias, -5.0)


@pytest.mark.parametrize("state_dtype", [torch.bfloat16, torch.float32])
def test_zero_seq_len_preserves_or_zeros_state(state_dtype):
    B, H = 2, 4
    assert get_workspace_size(0, H, B) == 0
    q, k, v, g, beta, out, A_log, dt_bias = _make_tensors(B, 0, H)

    init_state = torch.randn((B, H, D, D), dtype=state_dtype, device="cuda")
    final_from_init = torch.zeros_like(init_state)
    flash_kda.fwd(
        q, k, v, g, beta, 1.0, out,
        A_log=A_log, dt_bias=dt_bias, lower_bound=-5.0,
        initial_state=init_state, final_state=final_from_init,
    )
    torch.cuda.synchronize()
    assert torch.equal(final_from_init, init_state)

    # In-place aliasing: initial_state is final_state
    aliased = init_state.clone()
    flash_kda.fwd(
        q, k, v, g, beta, 1.0, out,
        A_log=A_log, dt_bias=dt_bias, lower_bound=-5.0,
        initial_state=aliased, final_state=aliased,
    )
    torch.cuda.synchronize()
    assert torch.equal(aliased, init_state)

    # No initial_state -> final_state zeroed
    final_zeroed = torch.ones_like(init_state)
    flash_kda.fwd(
        q, k, v, g, beta, 1.0, out,
        A_log=A_log, dt_bias=dt_bias, lower_bound=-5.0,
        initial_state=None, final_state=final_zeroed,
    )
    torch.cuda.synchronize()
    assert torch.equal(final_zeroed, torch.zeros_like(init_state))

    # Leaf tensor with requires_grad=True and inference tensor outside inference_mode
    grad_state = torch.zeros((B, H, D, D), dtype=state_dtype, device="cuda", requires_grad=True)
    flash_kda.fwd(
        q, k, v, g, beta, 1.0, out,
        A_log=A_log, dt_bias=dt_bias, lower_bound=-5.0,
        initial_state=init_state, final_state=grad_state,
    )
    torch.cuda.synchronize()
    assert torch.equal(grad_state.detach(), init_state)

    with torch.inference_mode():
        inf_state = torch.ones((B, H, D, D), dtype=state_dtype, device="cuda")
    flash_kda.fwd(
        q, k, v, g, beta, 1.0, out,
        A_log=A_log, dt_bias=dt_bias, lower_bound=-5.0,
        initial_state=None, final_state=inf_state,
    )
    torch.cuda.synchronize()
    assert torch.equal(inf_state, torch.zeros_like(init_state))


def test_zero_seq_len_varlen_and_empty_dims():
    H = 4
    q, k, v, g, beta, out, A_log, dt_bias = _make_tensors(1, 0, H)
    cu = torch.tensor([0, 0, 0], dtype=torch.long, device="cuda")
    init_state = torch.randn((2, H, D, D), dtype=torch.float32, device="cuda")
    final_state = torch.zeros_like(init_state)
    flash_kda.fwd(
        q, k, v, g, beta, 1.0, out,
        A_log=A_log, dt_bias=dt_bias, lower_bound=-5.0,
        initial_state=init_state, final_state=final_state, cu_seqlens=cu,
    )
    torch.cuda.synchronize()
    assert torch.equal(final_state, init_state)

    for B, T, H in [(0, 16, 4), (2, 16, 0)]:
        q, k, v, g, beta, out, A_log, dt_bias = _make_tensors(B, T, H)
        init_s = torch.empty((B, H, D, D), dtype=torch.bfloat16, device="cuda")
        final_s = torch.empty((B, H, D, D), dtype=torch.bfloat16, device="cuda")
        flash_kda.fwd(
            q, k, v, g, beta, 1.0, out,
            A_log=A_log, dt_bias=dt_bias, lower_bound=-5.0,
            initial_state=init_s, final_state=final_s,
        )
        torch.cuda.synchronize()
