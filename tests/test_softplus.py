import itertools
import math

import pytest
import torch
import torch.nn.functional as F

import flash_kda


def _recurrent_reference(q, k, v, log_g, beta, scale, initial_state=None):
    q = q.double()
    k = k.double()
    q = q * torch.rsqrt(q.square().sum(dim=-1, keepdim=True) + 1e-6)
    k = k * torch.rsqrt(k.square().sum(dim=-1, keepdim=True) + 1e-6)
    v = v.double()
    log_g = log_g.double()
    beta = beta.double().sigmoid()
    b, t, h, d = q.shape
    if initial_state is None:
        state = torch.zeros(b, h, d, d, dtype=torch.float64, device=q.device)
    else:
        state = initial_state.double().transpose(-1, -2).contiguous()
    out = torch.empty(b, t, h, d, dtype=torch.float64, device=q.device)
    for i in range(t):
        decayed = state * log_g[:, i].exp().unsqueeze(-1)
        prediction = torch.einsum("bhk,bhkv->bhv", k[:, i], decayed)
        update = beta[:, i].unsqueeze(-1) * (v[:, i] - prediction)
        state = decayed + k[:, i].unsqueeze(-1) * update.unsqueeze(-2)
        out[:, i] = torch.einsum("bhk,bhkv->bhv", q[:, i], state) * scale
    return out.float(), state.transpose(-1, -2).float()


def _varlen_reference(q, k, v, log_g, beta, scale, initial_state, cu_seqlens):
    outputs, states = [], []
    for index, (start, end) in enumerate(itertools.pairwise(cu_seqlens)):
        out, state = _recurrent_reference(
            q[:, start:end],
            k[:, start:end],
            v[:, start:end],
            log_g[:, start:end],
            beta[:, start:end],
            scale,
            initial_state=initial_state[index : index + 1],
        )
        outputs.append(out)
        states.append(state)
    return torch.cat(outputs, dim=1), torch.cat(states, dim=0)


def _run(
    mode, q, k, v, g, beta, A_log, dt_bias, scale, initial_state=None, cu_seqlens=None
):
    if mode == "precomputed":
        A_log = None
        dt_bias = None
    if cu_seqlens is None:
        cu_seqlens = torch.tensor([0, q.shape[1]], dtype=torch.int64, device=q.device)
    out = torch.empty_like(v)
    if initial_state is None:
        final_state = torch.empty(
            cu_seqlens.numel() - 1,
            q.shape[2],
            q.shape[3],
            q.shape[3],
            dtype=torch.float32,
            device=q.device,
        )
    else:
        final_state = torch.empty_like(initial_state)
    flash_kda.fwd(
        q,
        k,
        v,
        g,
        beta,
        scale,
        out,
        A_log=A_log,
        dt_bias=dt_bias,
        lower_bound=None,
        initial_state=initial_state,
        final_state=final_state,
        gate_mode=mode,
        cu_seqlens=cu_seqlens,
    )
    return out, final_state


def _softplus_log_g(raw_g, A_log, dt_bias):
    scale = torch.exp(A_log).view(1, 1, -1, 1)
    return -scale * F.softplus(raw_g.float() + dt_bias.view(1, 1, *dt_bias.shape))


_torch_assert_close = torch.testing.assert_close


def _assert_numerics(
    actual,
    expected,
    *,
    atol,
    rtol,
    rms_limit=0.02,
    max_error_limit=0.05,
    require_nonzero=False,
):
    _torch_assert_close(actual, expected, atol=atol, rtol=rtol)
    actual = actual.float()
    expected = expected.float()
    difference = actual - expected
    rms_ratio = (
        difference.square().mean().sqrt() / (expected.square().mean().sqrt() + 1e-30)
    ).item()
    max_error_ratio = (difference.abs().max() / (expected.abs().max() + 1e-30)).item()
    assert rms_ratio <= rms_limit, f"relative RMS error {rms_ratio} exceeds {rms_limit}"
    assert max_error_ratio <= max_error_limit, (
        f"scale-normalized maximum error {max_error_ratio} exceeds {max_error_limit}"
    )
    if require_nonzero and expected.abs().max() > 1e-6:
        assert actual.abs().max() > 0, "actual output is entirely zero"


@pytest.mark.parametrize(
    "magnitude,length",
    [(5, 16), (16, 1), (16, 4), (16, 8), (16, 16), (16, 64), (91, 1)],
)
def test_softplus_and_precomputed_log_gate(magnitude, length):
    torch.manual_seed(20261205 + magnitude + length)
    b, h, d = 1, 2, 128
    q = torch.randn(b, length, h, d, dtype=torch.bfloat16, device="cuda")
    k = torch.randn(b, length, h, d, dtype=torch.bfloat16, device="cuda")
    v = torch.randn(b, length, h, d, dtype=torch.bfloat16, device="cuda")
    beta = torch.randn(b, length, h, dtype=torch.bfloat16, device="cuda")
    raw_g = torch.full_like(q, float(magnitude))
    A_log = torch.zeros(h, dtype=torch.float32, device="cuda")
    dt_bias = torch.zeros(h, d, dtype=torch.float32, device="cuda")
    log_g = _softplus_log_g(raw_g, A_log, dt_bias)
    scale = 1.0 / math.sqrt(d)

    expected_out, expected_state = _recurrent_reference(q, k, v, log_g, beta, scale)
    for mode, gate in (("softplus", raw_g), ("precomputed", log_g)):
        out, final_state = _run(mode, q, k, v, gate, beta, A_log, dt_bias, scale)
        assert torch.isfinite(out).all(), (mode, magnitude, length, "output")
        assert torch.isfinite(final_state).all(), (mode, magnitude, length, "state")
        _assert_numerics(out.float(), expected_out, atol=0.05, rtol=0.05)
        _assert_numerics(final_state, expected_state, atol=0.05, rtol=0.05)


def test_softplus_per_head_a_log_and_dt_bias():
    torch.manual_seed(20261206)
    b, t, h, d = 1, 16, 3, 128
    q = torch.randn(b, t, h, d, dtype=torch.bfloat16, device="cuda")
    k = torch.randn_like(q)
    v = torch.randn_like(q)
    beta = torch.randn(b, t, h, dtype=torch.bfloat16, device="cuda")
    raw_g = (0.2 * torch.randn_like(q)).contiguous()
    A_log = torch.tensor([-1.1, 0.35, 1.0], dtype=torch.float32, device="cuda")
    dt_bias = (
        0.25 * torch.randn(h, d, dtype=torch.float32, device="cuda")
    ).contiguous()
    log_g = _softplus_log_g(raw_g, A_log, dt_bias)
    wrong_log_g = -F.softplus(
        torch.exp(A_log).view(1, 1, h, 1) * (raw_g.float() + dt_bias.view(1, 1, h, d))
    )
    assert (log_g - wrong_log_g).abs().max().item() > 0.25
    expected_out, expected_state = _recurrent_reference(
        q, k, v, log_g, beta, 1.0 / math.sqrt(d)
    )
    for mode, gate in (("softplus", raw_g), ("precomputed", log_g)):
        out, final_state = _run(
            mode, q, k, v, gate, beta, A_log, dt_bias, 1.0 / math.sqrt(d)
        )
        assert torch.isfinite(out).all()
        assert torch.isfinite(final_state).all()
        _assert_numerics(out.float(), expected_out, atol=0.01, rtol=0.02)
        _assert_numerics(final_state, expected_state, atol=0.01, rtol=0.02)


def test_invalid_gate_mode():
    with pytest.raises(ValueError, match="gate_mode"):
        flash_kda.fwd(None, None, None, None, None, 1.0, None, gate_mode="invalid")


def test_softplus_varlen_and_initial_state():
    torch.manual_seed(20261207)
    lengths = (16, 8, 4)
    total = sum(lengths)
    b, h, d = 1, 2, 128
    q = torch.randn(b, total, h, d, dtype=torch.bfloat16, device="cuda")
    k = torch.randn_like(q)
    v = torch.randn_like(q)
    beta = torch.randn(b, total, h, dtype=torch.bfloat16, device="cuda")
    raw_g = torch.full_like(q, 16.0)
    A_log = torch.tensor([-0.4, 0.7], dtype=torch.float32, device="cuda")
    dt_bias = (0.1 * torch.randn(h, d, dtype=torch.float32, device="cuda")).contiguous()
    initial_state = 0.05 * torch.randn(
        len(lengths), h, d, d, dtype=torch.float32, device="cuda"
    )
    cu_seqlens = torch.tensor([0, 16, 24, 28], dtype=torch.int64, device="cuda")
    log_g = _softplus_log_g(raw_g, A_log, dt_bias)
    scale = 1.0 / math.sqrt(d)
    expected_out, expected_state = _varlen_reference(
        q, k, v, log_g, beta, scale, initial_state, cu_seqlens
    )
    for mode, gate in (("softplus", raw_g), ("precomputed", log_g)):
        out, final_state = _run(
            mode,
            q,
            k,
            v,
            gate,
            beta,
            A_log,
            dt_bias,
            scale,
            initial_state=initial_state,
            cu_seqlens=cu_seqlens,
        )
        assert torch.isfinite(out).all()
        assert torch.isfinite(final_state).all()
        _assert_numerics(out.float(), expected_out, atol=0.05, rtol=0.05)
        _assert_numerics(final_state, expected_state, atol=0.05, rtol=0.05)
        for end in cu_seqlens[1:]:
            for head in range(q.shape[2]):
                _assert_numerics(
                    out[:, end - 1 : end, head].float(),
                    expected_out[:, end - 1 : end, head],
                    atol=0.05,
                    rtol=0.05,
                    rms_limit=0.30,
                    max_error_limit=0.30,
                    require_nonzero=True,
                )


def test_direct_pairwise_prefix_cancellation():
    torch.manual_seed(20261208)
    b, t, h, d = 1, 16, 2, 128
    q = torch.randn(b, t, h, d, dtype=torch.bfloat16, device="cuda")
    k = torch.randn_like(q)
    v = torch.randn_like(q)
    beta = torch.randn(b, t, h, dtype=torch.bfloat16, device="cuda")
    raw_g = torch.zeros_like(q)
    raw_g[:, 0] = 1e8
    raw_g[:, 1] = -1
    A_log = torch.zeros(h, dtype=torch.float32, device="cuda")
    dt_bias = torch.zeros(h, d, dtype=torch.float32, device="cuda")
    log_g = _softplus_log_g(raw_g, A_log, dt_bias)
    scale = 1.0 / math.sqrt(d)
    expected_out, expected_state = _recurrent_reference(q, k, v, log_g, beta, scale)
    for mode, gate in (("softplus", raw_g), ("precomputed", log_g)):
        out, final_state = _run(mode, q, k, v, gate, beta, A_log, dt_bias, scale)
        repeat_out, repeat_state = _run(
            mode, q, k, v, gate, beta, A_log, dt_bias, scale
        )
        assert torch.equal(out, repeat_out)
        assert torch.equal(final_state, repeat_state)
        assert torch.isfinite(out).all()
        assert torch.isfinite(final_state).all()
        _assert_numerics(out.float(), expected_out, atol=0.05, rtol=0.05)
        _assert_numerics(final_state, expected_state, atol=0.05, rtol=0.05)
