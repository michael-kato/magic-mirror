"""Unit tests for LiteCa low-rank AdaLN gate caching and online TTC."""
from __future__ import annotations

import sys
from pathlib import Path

import pytest
import torch
import torch.nn as nn

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from native_runtime.liteca import LiteCaConfig, LiteCaSchedule, LiteCaState


class _DummyEmbedStep0(nn.Module):
    def __init__(self, d_model: int) -> None:
        super().__init__()
        self.d_model = d_model

    def forward(self, t_in: torch.Tensor) -> torch.Tensor:
        # t_in: (1, S) -> (1, S, D) smooth nonlinear features
        freqs = torch.linspace(0.5, 3.0, self.d_model, device=t_in.device, dtype=t_in.dtype)
        angles = t_in.unsqueeze(-1) * freqs
        return torch.sin(angles) + 0.5 * torch.cos(2.0 * angles)


class _DummyEmbedStep1(nn.Module):
    def __init__(self, d_model: int, zero_output: bool = False) -> None:
        super().__init__()
        self.proj = nn.Linear(d_model, d_model)
        self.lora = nn.Linear(d_model, 3 * d_model)
        if zero_output:
            nn.init.zeros_(self.proj.weight)
            nn.init.zeros_(self.proj.bias)
            nn.init.zeros_(self.lora.weight)
            nn.init.zeros_(self.lora.bias)

    def forward(self, emb: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return self.proj(emb), self.lora(emb)


class _DummyBlock(nn.Module):
    def __init__(self, d_model: int, zero_weights: bool = False) -> None:
        super().__init__()
        self.adaln_modulation_self_attn = nn.Linear(d_model, 3 * d_model)
        self.adaln_modulation_cross_attn = nn.Linear(d_model, 3 * d_model)
        self.adaln_modulation_mlp = nn.Linear(d_model, 3 * d_model)
        if zero_weights:
            for mod in (
                self.adaln_modulation_self_attn,
                self.adaln_modulation_cross_attn,
                self.adaln_modulation_mlp,
            ):
                nn.init.zeros_(mod.weight)
                nn.init.constant_(mod.bias, 1.0)


class _DummyDiT(nn.Module):
    def __init__(self, num_blocks: int = 8, d_model: int = 16, zero_energy: bool = False) -> None:
        super().__init__()
        self.model_channels = d_model
        self.t_embedder = nn.ModuleList(
            [
                _DummyEmbedStep0(d_model),
                _DummyEmbedStep1(d_model, zero_output=zero_energy),
            ]
        )
        self.t_embedding_norm = nn.Identity()
        self.blocks = nn.ModuleList(
            [_DummyBlock(d_model, zero_weights=zero_energy) for _ in range(num_blocks)]
        )


def test_schedule_from_dit_normal_build() -> None:
    torch.manual_seed(0)
    dit = _DummyDiT(num_blocks=8, d_model=16)
    cfg = LiteCaConfig(rank=2, cache_range=(2, -2))
    t_schedule = [1.0, 0.8, 0.6, 0.4, 0.2, 0.05]

    sched = LiteCaSchedule.from_dit(dit, t_schedule, cfg, device=torch.device("cpu"), dtype=torch.float32)

    assert sched.c_start == 2
    assert sched.c_end == 6
    assert sched.num_blocks_cached == 4
    assert sched.num_modules == 12
    assert sched.rank == 2
    assert sched.num_steps == len(t_schedule)
    assert sched.model_channels == 16
    assert sched.basis_b.shape == (len(t_schedule), 2)
    assert sched.basis_b.device.type == "cpu"
    assert sched.basis_b.dtype == torch.float32
    assert sched.w_weights.shape == (12, 2, 16)
    assert sched.w_weights.dtype == torch.float32

    # Basis should have unit RMS along the schedule dimension
    rms = torch.sqrt((sched.basis_b ** 2).mean(dim=0))
    assert torch.allclose(rms, torch.ones(2), atol=1e-4)

    w_view = sched.get_w_view(torch.device("cpu"), torch.float32)
    assert w_view.shape == (12, 2, 1, 1, 1, 16)

    deltas = sched.get_delta_b_scalars(step_idx=3, anchor_step=1)
    assert len(deltas) == 2
    expected = (sched.basis_b[3] - sched.basis_b[1]).tolist()
    assert deltas == pytest.approx(expected, abs=1e-6)

    # Verify removed dead methods and write-only telemetry/diagnostic fields are absent
    for removed in (
        "get_frame_basis",
        "reconstruct_gates",
        "gate_mean",
        "basis_b_zero",
        "explained_variance",
        "singular_values",
        "build_ms",
    ):
        assert not hasattr(sched, removed)

    with pytest.raises(TypeError):
        LiteCaSchedule.from_dit(dit, t_schedule, cfg, include_zero_t=True)  # type: ignore[call-arg]
    with pytest.raises(TypeError):
        LiteCaSchedule.from_dit(dit, t_schedule, cfg, keep_gate_mean=True)  # type: ignore[call-arg]


def test_schedule_from_dit_rank_zero_and_short_schedule_fallbacks() -> None:
    torch.manual_seed(1)
    dit = _DummyDiT(num_blocks=6, d_model=8)
    t_schedule = [0.9, 0.5, 0.1]

    sched_r0 = LiteCaSchedule.from_dit(dit, t_schedule, LiteCaConfig(rank=0, cache_range=(1, -1)))
    assert sched_r0.rank == 0
    assert sched_r0.basis_b.shape == (3, 0)
    assert sched_r0.w_weights.shape == (12, 0, 8)
    assert sched_r0.get_delta_b_scalars(2, 0) == []

    sched_short = LiteCaSchedule.from_dit(dit, [0.5], LiteCaConfig(rank=2, cache_range=(1, -1)))
    assert sched_short.rank == 0
    assert sched_short.num_steps == 1
    assert sched_short.basis_b.shape == (1, 0)
    assert sched_short.w_weights.shape == (12, 0, 8)


def test_schedule_from_dit_zero_energy_fallback() -> None:
    dit = _DummyDiT(num_blocks=6, d_model=8, zero_energy=True)
    cfg = LiteCaConfig(rank=2, cache_range=(1, -1))
    t_schedule = [1.0, 0.7, 0.4, 0.1]

    sched = LiteCaSchedule.from_dit(dit, t_schedule, cfg, device=torch.device("cpu"), dtype=torch.float32)
    assert sched.rank == 2
    assert sched.basis_b.shape == (4, 2)
    assert sched.w_weights.shape == (12, 2, 8)
    assert torch.count_nonzero(sched.basis_b).item() == 0
    assert torch.count_nonzero(sched.w_weights).item() == 0


def test_state_anchor_ttc_updates_through_finish_anchor() -> None:
    # Construct a deterministic rank-1 schedule with known basis_b and w_weights
    basis_b = torch.tensor([[0.0], [1.0], [3.0], [5.0]], dtype=torch.float32)
    w_weights = torch.ones((3, 1, 4), dtype=torch.float32)
    sched = LiteCaSchedule(
        c_start=1,
        c_end=2,
        rank=1,
        num_steps=4,
        model_channels=4,
        basis_b=basis_b,
        w_weights=w_weights,
    )
    cfg = LiteCaConfig(rank=1, cache_range=(1, 2), ttc_enabled=True, ttc_min=0.0, ttc_max=1.5, ttc_ema=0.5)
    state = LiteCaState(sched, cfg)
    assert not hasattr(state, "update_ttc")

    shape = (1, 2, 2, 2, 4)
    h_in = torch.zeros(shape, dtype=torch.float32)
    feat = torch.ones(shape, dtype=torch.float32)
    gate = torch.full((1, 2, 1, 1, 4), 2.0, dtype=torch.float32)

    # Anchor 0 (step 0): defer_c_res=False accumulates c_res = 2.0 and c_basis[0] = 1.0
    state.begin_anchor(h_in, step_idx=0, has_i2v_frame0=False, defer_c_res=False)
    state.accumulate(0, gate, feat)
    lam0 = state.finish_anchor()
    assert lam0 == pytest.approx(1.0)
    assert state.ttc_updates == 0
    assert state.anchor_step == 0
    assert state.can_predict(shape)

    # Anchor 1 (step 1): delta_b = 1.0 - 0.0 = 1.0, so u_pred = 1.0 * c_basis[0] = 1.0
    # true_delta = prev_c_res + 0.8 * u_pred = 2.0 + 0.8 = 2.8 => lambda* = 0.8
    state.begin_anchor(h_in, step_idx=1, has_i2v_frame0=False, defer_c_res=True)
    state.accumulate(0, gate, feat)
    true_delta_1 = torch.full(shape, 2.8, dtype=torch.float32)
    lam1 = state.finish_anchor(true_delta=true_delta_1)
    assert lam1 == pytest.approx(0.8, abs=1e-5)
    assert state.ttc_updates == 1
    assert state.anchor_step == 1
    assert state.last_rel_error is not None
    assert state.last_rel_error == pytest.approx(0.0, abs=1e-5)

    # Anchor 2 (step 2): delta_b = 3.0 - 1.0 = 2.0, u_pred = 2.0
    # true_delta = 2.8 + 2.0 * 2.0 = 6.8 => raw lambda* = 2.0, clipped to ttc_max=1.5
    # EMA with alpha=0.5: 0.5 * 1.5 + 0.5 * 0.8 = 1.15
    state.begin_anchor(h_in, step_idx=2, has_i2v_frame0=False, defer_c_res=True)
    state.accumulate(0, gate, feat)
    true_delta_2 = torch.full(shape, 6.8, dtype=torch.float32)
    lam2 = state.finish_anchor(true_delta=true_delta_2)
    assert lam2 == pytest.approx(1.15, abs=1e-5)
    assert state.ttc_updates == 2
    assert state.anchor_step == 2
    assert state.last_rel_error is not None
    assert state.last_rel_error > 0.0


def test_predict_delta_preserves_i2v_frame0() -> None:
    basis_b = torch.tensor([[0.0, 0.0], [1.5, -0.5], [3.0, -1.0]], dtype=torch.float32)
    w_weights = torch.tensor(
        [
            [[1.0, 1.0, 1.0, 1.0], [2.0, 2.0, 2.0, 2.0]],
            [[0.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0]],
            [[0.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0]],
        ],
        dtype=torch.float32,
    )
    sched = LiteCaSchedule(
        c_start=1,
        c_end=2,
        rank=2,
        num_steps=3,
        model_channels=4,
        basis_b=basis_b,
        w_weights=w_weights,
    )
    cfg = LiteCaConfig(rank=2, cache_range=(1, 2), ttc_enabled=True)
    state = LiteCaState(sched, cfg)

    # Video latent shape (B=1, T=3, H=2, W=2, D=4)
    shape = (1, 3, 2, 2, 4)
    h_in = torch.zeros(shape, dtype=torch.float32)
    feat = torch.ones(shape, dtype=torch.float32)
    gate = torch.ones((1, 3, 1, 1, 4), dtype=torch.float32)

    state.begin_anchor(h_in, step_idx=0, has_i2v_frame0=True, defer_c_res=True)
    state.accumulate(0, gate, feat)
    true_delta = torch.arange(1, 4, dtype=torch.float32).view(1, 3, 1, 1, 1).expand(shape).clone()
    state.finish_anchor(true_delta=true_delta)

    # At step 1: delta_b = [1.5, -0.5], c_basis[0]=1, c_basis[1]=2, lam=1.0
    # basis update per generated frame = 1.5*1 + (-0.5)*2 = 0.5
    pred_i2v = state.predict_delta(step_idx=1, has_i2v_frame0=True)
    # Frame 0 must remain identical to c_res[:, 0] (zero drift)
    assert torch.allclose(pred_i2v[:, 0], true_delta[:, 0], atol=1e-6)
    # Frames 1..2 must receive the +0.5 forecast update
    assert torch.allclose(pred_i2v[:, 1:], true_delta[:, 1:] + 0.5, atol=1e-6)

    # With has_i2v_frame0=False, all frames including frame 0 receive the +0.5 update
    pred_t2v = state.predict_delta(step_idx=1, has_i2v_frame0=False)
    assert torch.allclose(pred_t2v, true_delta + 0.5, atol=1e-6)
