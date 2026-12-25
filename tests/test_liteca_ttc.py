"""Unit and host-sync tests for fused single-pass LiteCaState._solve_ttc."""
from __future__ import annotations

import math
import sys
from pathlib import Path
from unittest.mock import patch

import pytest
import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from native_runtime.liteca import LiteCaConfig, LiteCaSchedule, LiteCaState


def _make_state(config: LiteCaConfig | None = None, *, rank: int = 2, num_steps: int = 12) -> LiteCaState:
    basis_b = torch.linspace(0.0, 1.0, num_steps * rank, dtype=torch.float32).reshape(num_steps, rank)
    w_weights = torch.zeros(6, rank, 8, dtype=torch.float32)
    schedule = LiteCaSchedule(
        c_start=4,
        c_end=6,
        rank=rank,
        num_steps=num_steps,
        model_channels=8,
        basis_b=basis_b,
        w_weights=w_weights,
    )
    return LiteCaState(schedule, config or LiteCaConfig.from_mode("balanced"))


def _reference_two_pass_solve_ttc(
    state_lambda: float,
    state_updates: int,
    state_rel_error: float | None,
    config: LiteCaConfig,
    true_delta: torch.Tensor,
    prev_c_res: torch.Tensor,
    u_pred: torch.Tensor,
    *,
    has_i2v_frame0: bool = False,
    eps: float = 1e-6,
) -> tuple[float, int, float | None]:
    """Reference implementation matching the original two-pass _solve_ttc algorithm."""
    t_start = 1 if (has_i2v_frame0 and true_delta.ndim >= 2 and true_delta.shape[1] > 1) else 0
    t_end = true_delta.shape[1] if true_delta.ndim >= 2 else 1

    num = 0.0
    den = 0.0
    true_sq = 0.0
    if true_delta.ndim >= 2:
        for ti in range(t_start, t_end):
            td_f = true_delta[:, ti].float()
            diff_f = td_f - prev_c_res[:, ti].float()
            u_f = u_pred[:, ti].float()
            num += float((diff_f * u_f).sum().item())
            den += float((u_f * u_f).sum().item())
            true_sq += float((td_f * td_f).sum().item())
    else:
        td_f = true_delta.float()
        diff_f = td_f - prev_c_res.float()
        u_f = u_pred.float()
        num = float((diff_f * u_f).sum().item())
        den = float((u_f * u_f).sum().item())
        true_sq = float((td_f * td_f).sum().item())

    if (not math.isfinite(num)) or (not math.isfinite(den)) or den <= eps:
        return state_lambda, state_updates, state_rel_error

    lam_raw = num / (den + eps)
    if not math.isfinite(lam_raw):
        return state_lambda, state_updates, state_rel_error

    lam_clipped = max(float(config.ttc_min), min(float(config.ttc_max), float(lam_raw)))
    if state_updates == 0:
        new_lambda = lam_clipped
    else:
        alpha = max(0.0, min(1.0, float(config.ttc_ema)))
        new_lambda = alpha * lam_clipped + (1.0 - alpha) * state_lambda
    new_updates = state_updates + 1

    new_rel_error = state_rel_error
    if true_sq > eps:
        err_sq = 0.0
        lam_use = new_lambda
        if true_delta.ndim >= 2:
            for ti in range(t_start, t_end):
                pred_f = prev_c_res[:, ti].float() + lam_use * u_pred[:, ti].float()
                e_f = true_delta[:, ti].float() - pred_f
                err_sq += float((e_f * e_f).sum().item())
        else:
            e_f = true_delta.float() - (prev_c_res.float() + lam_use * u_pred.float())
            err_sq = float((e_f * e_f).sum().item())
        new_rel_error = math.sqrt(max(0.0, err_sq) / max(true_sq, eps))
    return new_lambda, new_updates, new_rel_error


@pytest.mark.parametrize(
    "shape,dtype,has_i2v_frame0",
    [
        ((1, 1, 8, 8, 16), torch.bfloat16, False),
        ((1, 1, 8, 8, 16), torch.float16, False),
        ((1, 1, 8, 8, 16), torch.float32, False),
        ((1, 9, 6, 6, 16), torch.bfloat16, False),
        ((1, 21, 4, 4, 16), torch.bfloat16, False),
        ((1, 9, 6, 6, 16), torch.bfloat16, True),
        ((1, 21, 4, 4, 16), torch.float32, True),
        ((1, 1, 8, 8, 16), torch.bfloat16, True),  # T==1 with i2v keeps frame 0
        ((256,), torch.float32, False),  # ndim < 2
    ],
)
def test_solve_ttc_matches_two_pass_reference(
    shape: tuple[int, ...],
    dtype: torch.dtype,
    has_i2v_frame0: bool,
) -> None:
    g = torch.Generator().manual_seed(42)
    prev_c_res = torch.randn(shape, generator=g, dtype=torch.float32).to(dtype)
    u_pred = torch.randn(shape, generator=g, dtype=torch.float32).to(dtype)
    noise = (0.25 * torch.randn(shape, generator=g, dtype=torch.float32)).to(dtype)
    true_delta = (prev_c_res.float() + 0.85 * u_pred.float() + noise.float()).to(dtype)

    if has_i2v_frame0 and len(shape) >= 2 and shape[1] > 1:
        # Inject extreme values into frame 0 to verify it is excluded from both passes
        true_delta[:, 0] = 1e4
        prev_c_res[:, 0] = -1e4
        u_pred[:, 0] = 1e3

    cfg = LiteCaConfig.from_mode("balanced")
    state = _make_state(cfg)

    ref_lam, ref_upd, ref_err = _reference_two_pass_solve_ttc(
        state.ttc_lambda,
        state.ttc_updates,
        state.last_rel_error,
        cfg,
        true_delta,
        prev_c_res,
        u_pred,
        has_i2v_frame0=has_i2v_frame0,
    )
    got_lam = state._solve_ttc(true_delta, prev_c_res, u_pred, has_i2v_frame0=has_i2v_frame0)

    assert got_lam == pytest.approx(ref_lam, rel=1e-5, abs=1e-6)
    assert state.ttc_lambda == pytest.approx(ref_lam, rel=1e-5, abs=1e-6)
    assert state.ttc_updates == ref_upd
    assert state.last_rel_error is not None and ref_err is not None
    assert state.last_rel_error == pytest.approx(ref_err, rel=1e-4, abs=1e-5)


def test_solve_ttc_clipped_ema_updates_sequence() -> None:
    """Multiple sequential updates exercising clipping at ttc_min/ttc_max and EMA blending."""
    g = torch.Generator().manual_seed(123)
    cfg = LiteCaConfig(ttc_min=0.0, ttc_max=1.5, ttc_ema=0.7)
    state = _make_state(cfg)

    ref_lam = state.ttc_lambda
    ref_upd = state.ttc_updates
    ref_err = state.last_rel_error

    # Sequence: negative (clipped to 0.0), large positive (clipped to 1.5), normal interior (0.6)
    scales = [-3.0, 5.0, 0.6, 1.1]
    for scale in scales:
        prev_c_res = torch.randn((1, 5, 4, 4, 8), generator=g, dtype=torch.float32)
        u_pred = torch.randn((1, 5, 4, 4, 8), generator=g, dtype=torch.float32)
        noise = 0.2 * torch.randn((1, 5, 4, 4, 8), generator=g, dtype=torch.float32)
        true_delta = prev_c_res + scale * u_pred + noise

        ref_lam, ref_upd, ref_err = _reference_two_pass_solve_ttc(
            ref_lam, ref_upd, ref_err, cfg, true_delta, prev_c_res, u_pred
        )
        got_lam = state._solve_ttc(true_delta, prev_c_res, u_pred)

        assert got_lam == pytest.approx(ref_lam, rel=1e-5, abs=1e-6)
        assert state.ttc_updates == ref_upd
        assert state.last_rel_error is not None and ref_err is not None
        assert state.last_rel_error == pytest.approx(ref_err, rel=1e-4, abs=1e-5)


def test_solve_ttc_near_zero_cancellation() -> None:
    """Near-exact predictions can yield tiny negative err_sq from FP32 cancellation; must clamp cleanly."""
    g = torch.Generator().manual_seed(999)
    cfg = LiteCaConfig(ttc_min=0.0, ttc_max=1.5, ttc_ema=1.0)
    state = _make_state(cfg)

    prev_c_res = torch.randn((1, 9, 8, 8, 16), generator=g, dtype=torch.float32) * 100.0
    u_pred = torch.randn((1, 9, 8, 8, 16), generator=g, dtype=torch.float32) * 10.0
    true_delta = prev_c_res + 0.75 * u_pred

    lam = state._solve_ttc(true_delta, prev_c_res, u_pred)
    assert lam == pytest.approx(0.75, rel=1e-5, abs=1e-5)
    assert state.last_rel_error is not None
    assert math.isfinite(state.last_rel_error)
    assert state.last_rel_error >= 0.0
    assert state.last_rel_error < 1e-2


def test_solve_ttc_degenerate_inputs_preserve_guards() -> None:
    cfg = LiteCaConfig.from_mode("balanced")

    # 1. den <= eps (zero u_pred) -> returns existing ttc_lambda without updating state
    state = _make_state(cfg)
    state.ttc_lambda = 0.42
    state.last_rel_error = 0.123
    td = torch.ones((1, 3, 2, 2, 4))
    pr = torch.zeros_like(td)
    up = torch.zeros_like(td)
    assert state._solve_ttc(td, pr, up) == pytest.approx(0.42)
    assert state.ttc_updates == 0
    assert state.last_rel_error == pytest.approx(0.123)

    # 2. Empty frame range (T=0 -> t_start >= t_end) -> leaves state untouched
    state = _make_state(cfg)
    state.ttc_lambda = 0.77
    state.last_rel_error = 0.25
    empty = torch.empty((1, 0, 2, 2, 4), dtype=torch.float32)
    assert state._solve_ttc(empty, empty, empty) == pytest.approx(0.77)
    assert state.ttc_updates == 0
    assert state.last_rel_error == pytest.approx(0.25)

    # 3. true_sq <= eps (zero true_delta, non-zero prev_c_res and u_pred) -> updates lambda, leaves last_rel_error None
    state = _make_state(cfg)
    td_zero = torch.zeros((1, 2, 2, 2, 4))
    pr_ones = -torch.ones_like(td_zero)
    up_ones = torch.ones_like(td_zero)
    lam = state._solve_ttc(td_zero, pr_ones, up_ones)
    assert lam == pytest.approx(1.0, rel=1e-4)
    assert state.ttc_updates == 1
    assert state.last_rel_error is None

    # 4. Non-finite num/den (NaN / Inf) -> leaves state untouched
    for bad_val in (float("nan"), float("inf")):
        state = _make_state(cfg)
        state.ttc_lambda = 0.55
        state.last_rel_error = 0.19
        td_bad = torch.full((1, 2, 2, 2, 4), bad_val)
        pr_ok = torch.zeros_like(td_bad)
        up_ok = torch.ones_like(td_bad)
        assert state._solve_ttc(td_bad, pr_ok, up_ok) == pytest.approx(0.55)
        assert state.ttc_updates == 0
        assert state.last_rel_error == pytest.approx(0.19)

    # 5. Non-finite diff_sq (diff overflows FP32 square while num & den stay finite) -> matches two-pass reference
    state = _make_state(cfg)
    td_big = torch.ones((1, 2, 2, 2, 4), dtype=torch.float32)
    pr_big = torch.full((1, 2, 2, 2, 4), 1e20, dtype=torch.float32)
    up_unit = torch.ones((1, 2, 2, 2, 4), dtype=torch.float32)
    ref_lam, ref_upd, ref_err = _reference_two_pass_solve_ttc(
        state.ttc_lambda, state.ttc_updates, state.last_rel_error, cfg, td_big, pr_big, up_unit
    )
    got_lam = state._solve_ttc(td_big, pr_big, up_unit)
    assert got_lam == pytest.approx(ref_lam)
    assert state.ttc_updates == ref_upd
    assert state.last_rel_error == ref_err  # both +inf


@pytest.mark.parametrize(
    "shape,has_i2v_frame0",
    [
        ((1, 1, 8, 8, 16), False),
        ((1, 9, 4, 4, 16), False),
        ((1, 21, 4, 4, 16), False),
        ((1, 9, 4, 4, 16), True),
        ((128,), False),
    ],
)
def test_solve_ttc_zero_item_calls_and_single_cpu_transfer(
    shape: tuple[int, ...],
    has_i2v_frame0: bool,
) -> None:
    """Each _solve_ttc call must perform 0 .item() calls and exactly 1 .cpu() host transfer."""
    g = torch.Generator().manual_seed(7)
    td = torch.randn(shape, generator=g, dtype=torch.bfloat16)
    pr = torch.randn(shape, generator=g, dtype=torch.bfloat16)
    up = torch.randn(shape, generator=g, dtype=torch.bfloat16)

    state = _make_state()
    counts = {"item": 0, "cpu": 0}
    orig_item = torch.Tensor.item
    orig_cpu = torch.Tensor.cpu

    def _counting_item(self: torch.Tensor, *args, **kwargs):
        counts["item"] += 1
        return orig_item(self, *args, **kwargs)

    def _counting_cpu(self: torch.Tensor, *args, **kwargs):
        counts["cpu"] += 1
        return orig_cpu(self, *args, **kwargs)

    with patch.object(torch.Tensor, "item", _counting_item), patch.object(torch.Tensor, "cpu", _counting_cpu):
        state._solve_ttc(td, pr, up, has_i2v_frame0=has_i2v_frame0)

    assert counts["item"] == 0, f"Expected 0 .item() calls, got {counts['item']}"
    assert counts["cpu"] == 1, f"Expected 1 .cpu() transfer, got {counts['cpu']}"


def test_update_ttc_and_finish_anchor_integration() -> None:
    """Verify both public callers (update_ttc and finish_anchor) work end-to-end with fused _solve_ttc."""
    g = torch.Generator().manual_seed(31)
    state = _make_state()
    shape = (1, 3, 4, 4, 8)
    h_in = torch.randn(shape, generator=g, dtype=torch.float32)

    # First anchor at step 0
    state.begin_anchor(h_in, step_idx=0, defer_c_res=True)
    for k in range(len(state.c_basis)):
        state.c_basis[k].copy_(torch.randn(shape, generator=g, dtype=torch.float32))
    c_res_0 = torch.randn(shape, generator=g, dtype=torch.float32)
    lam0 = state.finish_anchor(true_delta=c_res_0)
    assert lam0 == pytest.approx(1.0)
    assert state.ttc_updates == 0

    # Public update_ttc at step 2
    u_pred = state._compute_basis_term(2, False)
    assert u_pred is not None
    true_delta_2 = c_res_0 + 0.65 * u_pred
    lam1 = state.update_ttc(true_delta_2, step_idx=2)
    assert lam1 == pytest.approx(0.65, rel=1e-4)
    assert state.ttc_updates == 1
    assert state.last_rel_error is not None and state.last_rel_error < 1e-3

    # Second anchor via begin_anchor + finish_anchor at step 4
    state.begin_anchor(h_in, step_idx=4, defer_c_res=True)
    assert state._prev_c_res is not None and state._prev_u_pred is not None
    true_delta_4 = state._prev_c_res + 1.1 * state._prev_u_pred
    lam2 = state.finish_anchor(true_delta=true_delta_4)
    expected_lam2 = 0.7 * 1.1 + 0.3 * lam1
    assert lam2 == pytest.approx(expected_lam2, rel=1e-4)
    assert state.ttc_updates == 2
