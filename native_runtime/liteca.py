"""
LiteCa: Low-Rank AdaLN Gate Feature Caching + Online Test-Time Correction (TTC)
for Cosmos Image DiT and Cosmos-Predict2 Video2World DiT.

Reference: "LiteCa: Memory-Efficient Feature Caching for Diffusion Acceleration"
(arXiv:2612.06318 / github.com/samynhn/LiteCa).

Core formulation:
  Across DiT blocks [c_start, c_end) and sub-modules m in {self_attn, cross_attn, mlp},
  each residual update has the form:
      x <- x + g_m(t) * f_m(h)
  Because AdaLN gates g_m(t) vary smoothly with timestep t, centering G in R^{S x (M*D)}
  and taking a rank-K SVD yields >99.7% variance explained at K=2:
      g_m(t) - g_m(a) ~= sum_{k=1}^K (b_k(t) - b_k(a)) * W_{m,k}
  where b_k(t) is a scalar temporal basis and W_{m,k} in R^D is a channel-wise weight.

  At an anchor step a, we accumulate on-the-fly into only (K + 1) hidden-sized tensors:
      C_res(a) = sum_m g_m(a) * f_m(a)
      C_k(a)   = sum_m W_{m,k} * f_m(a)   for k = 1..K
  At a subsequent skip step t, we forecast the block-range residual delta in O(K) ops:
      delta_h(t) = C_res(a) + lambda * sum_{k=1}^K (b_k(t) - b_k(a)) * C_k(a)
  At the next full anchor step a_new, online Test-Time Correction (TTC) solves closed-form
  1D least squares for lambda* with safe clipping and EMA smoothing (zero backprop).

  For I2V video where frame 0 is conditioned at t=0.0 across all steps, frame 0 has
  delta_b == 0.0 identically so conditioned frame 0 never drifts on skip steps.
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass
from typing import Any, Sequence

import torch


@dataclass
class LiteCaConfig:
    """Configuration for LiteCa low-rank AdaLN gate caching and TTC."""

    rank: int = 2
    cache_range: tuple[int, int] = (4, -4)
    ttc_enabled: bool = True
    ttc_min: float = 0.0
    ttc_max: float = 1.5
    ttc_ema: float = 0.7
    skip_interval: int = 2
    warmup_steps: int = 3
    polish_steps: int = 3
    adaptive_error_thresh: float = 0.35
    mode: str = "balanced"  # "off" | "balanced" | "fast"

    @classmethod
    def from_mode(
        cls,
        mode: str = "balanced",
        *,
        is_video: bool = False,
        rank: int | None = None,
    ) -> "LiteCaConfig":
        """Build a preset LiteCaConfig for 'balanced', 'fast', or 'off' caching modes."""
        m = str(mode or "balanced").strip().lower()
        if m in ("fast", "aggressive", "2x"):
            return cls(
                rank=int(rank if rank is not None else 2),
                cache_range=(3, -3),
                ttc_enabled=True,
                ttc_min=0.0,
                ttc_max=1.5,
                ttc_ema=0.7,
                skip_interval=3,
                warmup_steps=3,
                polish_steps=3,
                adaptive_error_thresh=0.45,
                mode="fast",
            )
        return cls(
            rank=int(rank if rank is not None else 2),
            cache_range=(4, -4),
            ttc_enabled=True,
            ttc_min=0.0,
            ttc_max=1.5,
            ttc_ema=0.7,
            skip_interval=2,
            warmup_steps=3,
            polish_steps=3,
            adaptive_error_thresh=0.35,
            mode="balanced" if m != "off" else "off",
        )


def should_skip_step(
    step_idx: int,
    total_steps: int,
    config: LiteCaConfig,
    anchor_step: int | None,
    *,
    local_step: int | None = None,
    last_rel_error: float | None = None,
) -> bool:
    """Decide whether step_idx should skip middle DiT blocks using LiteCa forecasting."""
    if config.mode == "off" or anchor_step is None:
        return False
    if total_steps < 16:
        return False
    if step_idx < config.warmup_steps:
        return False
    if local_step is not None and local_step == 0:
        return False
    if step_idx >= max(0, total_steps - config.polish_steps):
        return False
    interval = max(1, int(config.skip_interval))
    if (
        last_rel_error is not None
        and math.isfinite(last_rel_error)
        and last_rel_error > config.adaptive_error_thresh
    ):
        if interval >= 3:
            # Automatically fall back from 2-skip to 1-skip during rapid change
            interval = 2
        else:
            # In balanced mode, skip caching when residual drift exceeds threshold
            return False
    return (step_idx - anchor_step) < interval


class LiteCaSchedule:
    """
    Precomputed rank-K SVD decomposition of AdaLN gates across a denoising schedule.
    Computed once per run using only t_embedder + adaln_modulation_* linear layers (<15 ms).
    """

    def __init__(
        self,
        *,
        c_start: int,
        c_end: int,
        rank: int,
        num_steps: int,
        model_channels: int,
        basis_b: torch.Tensor,
        w_weights: torch.Tensor,
        gate_mean: torch.Tensor | None = None,
        basis_b_zero: torch.Tensor | None = None,
        explained_variance: float = 1.0,
        singular_values: list[float] | None = None,
        build_ms: float = 0.0,
    ) -> None:
        self.c_start = int(c_start)
        self.c_end = int(c_end)
        self.num_blocks_cached = max(0, self.c_end - self.c_start)
        self.num_modules = 3 * self.num_blocks_cached
        self.rank = int(rank)
        self.num_steps = int(num_steps)
        self.model_channels = int(model_channels)
        # basis_b: (S, K) FP32 on CPU
        self.basis_b = basis_b.detach().to(device="cpu", dtype=torch.float32).contiguous()
        # basis_b_zero: (K,) FP32 on CPU (constant coordinate for t=0.0 I2V frame 0)
        self.basis_b_zero = (
            basis_b_zero.detach().to(device="cpu", dtype=torch.float32).contiguous()
            if basis_b_zero is not None
            else None
        )
        # w_weights: (M, K, D) in target dtype/device
        self.w_weights = w_weights.detach().contiguous()
        # Optional gate_mean (M, D) kept on CPU only if requested for reconstruction diagnostics
        self.gate_mean = gate_mean.detach().cpu() if gate_mean is not None else None
        self.explained_variance = float(explained_variance)
        self.singular_values = list(singular_values or [])
        self.build_ms = float(build_ms)
        # Cached (device, dtype) -> reshaped (M, K, 1, 1, 1, D) weights for zero-overhead accumulate
        self._w_view_cache: dict[tuple[str, torch.dtype], torch.Tensor] = {}

    def get_w_view(self, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        """Return w_weights as (M, K, 1, 1, 1, D) on (device, dtype) for fast 5D broadcasting."""
        key = (str(device), dtype)
        cached = self._w_view_cache.get(key)
        if cached is not None:
            return cached
        w = self.w_weights.to(device=device, dtype=dtype).contiguous()
        view = w.view(self.num_modules, self.rank, 1, 1, 1, self.model_channels)
        if len(self._w_view_cache) >= 4:
            self._w_view_cache.clear()
        self._w_view_cache[key] = view
        return view

    def get_delta_b_scalars(self, step_idx: int, anchor_step: int) -> list[float]:
        """Return [b_k(step_idx) - b_k(anchor_step) for k in 0..K-1]."""
        if self.rank <= 0 or self.num_steps <= 0:
            return []
        s_t = max(0, min(self.num_steps - 1, int(step_idx)))
        s_a = max(0, min(self.num_steps - 1, int(anchor_step)))
        diff = self.basis_b[s_t] - self.basis_b[s_a]
        return [float(diff[k].item()) for k in range(self.rank)]

    def get_frame_basis(self, step_idx: int, t_lat: int = 1, has_i2v_frame0: bool = False) -> torch.Tensor:
        """
        Return per-frame basis coordinates of shape (T, K) in FP32 on CPU.
        For I2V (has_i2v_frame0=True), frame 0 uses basis_b_zero (t=0.0) while
        frames 1..T-1 use basis_b[step_idx].
        """
        s_t = max(0, min(self.num_steps - 1, int(step_idx)))
        out = self.basis_b[s_t].unsqueeze(0).expand(max(1, int(t_lat)), self.rank).clone()
        if has_i2v_frame0 and self.basis_b_zero is not None and out.shape[0] >= 1:
            out[0] = self.basis_b_zero
        return out

    def reconstruct_gates(self, step_idx: int) -> torch.Tensor:
        """Reconstruct approximate AdaLN gates (M, D) at step_idx (requires gate_mean)."""
        if self.gate_mean is None:
            raise RuntimeError("gate_mean was not retained; build with keep_gate_mean=True.")
        s_t = max(0, min(self.num_steps - 1, int(step_idx)))
        if self.rank <= 0:
            return self.gate_mean.clone()
        b_t = self.basis_b[s_t]  # (K,)
        w_cpu = self.w_weights.detach().to(device="cpu", dtype=torch.float32)  # (M, K, D)
        return self.gate_mean + torch.einsum("k,mkd->md", b_t, w_cpu)

    def clear(self) -> None:
        """Clear cached per-step basis weight views."""
        self._w_view_cache.clear()

    @classmethod
    def from_dit(
        cls,
        dit: Any,
        t_schedule: Sequence[float],
        config: LiteCaConfig | None = None,
        *,
        include_zero_t: bool = False,
        keep_gate_mean: bool = False,
        device: torch.device | None = None,
        dtype: torch.dtype | None = None,
    ) -> "LiteCaSchedule":
        """
        Precompute rank-K AdaLN gate SVD for a CosmosImageDiT or CosmosPredict2VideoDiT.
        Evaluates only t_embedder + adaln_modulation_* linear layers (zero attention/MLP FLOPs).
        """
        t0 = time.perf_counter()
        cfg = config or LiteCaConfig()
        n_b = len(dit.blocks)
        raw_start, raw_end = int(cfg.cache_range[0]), int(cfg.cache_range[1])
        if raw_start < 0:
            raw_start = n_b + raw_start
        if raw_end <= 0:
            raw_end = n_b + raw_end
        c_start = max(1, min(n_b - 2, raw_start))
        c_end = max(c_start + 1, min(n_b - 1, raw_end))
        n_mod = 3 * (c_end - c_start)
        s_len = len(t_schedule)
        d_model = int(getattr(dit, "model_channels", 2048))

        try:
            first_param = next(dit.parameters())
            model_dev = device or first_param.device
            model_dt = dtype or first_param.dtype
        except StopIteration:
            model_dev = device or torch.device("cpu")
            model_dt = dtype or torch.float32

        req_rank = max(0, int(cfg.rank))
        if s_len <= 1 or req_rank == 0 or n_mod == 0:
            return cls(
                c_start=c_start,
                c_end=c_end,
                rank=0,
                num_steps=s_len,
                model_channels=d_model,
                basis_b=torch.zeros((s_len, 0), dtype=torch.float32),
                w_weights=torch.zeros((n_mod, 0, d_model), device=model_dev, dtype=model_dt),
                basis_b_zero=torch.zeros((0,), dtype=torch.float32) if include_zero_t else None,
                explained_variance=1.0,
                singular_values=[],
                build_ms=(time.perf_counter() - t0) * 1000.0,
            )

        t_vals = [float(v) for v in t_schedule]
        if include_zero_t:
            t_vals.append(0.0)

        with torch.inference_mode():
            t_in = torch.tensor(t_vals, dtype=torch.float32, device=model_dev).unsqueeze(0)  # (1, S[+1])
            emb_raw = dit.t_embedder[0](t_in).to(dtype=model_dt)
            t_emb, adaln_lora = dit.t_embedder[1](emb_raw)
            t_emb = dit.t_embedding_norm(t_emb)

            gate_list: list[torch.Tensor] = []
            for bi in range(c_start, c_end):
                blk = dit.blocks[bi]
                for mod in (
                    blk.adaln_modulation_self_attn,
                    blk.adaln_modulation_cross_attn,
                    blk.adaln_modulation_mlp,
                ):
                    _, _, g = (mod(t_emb) + adaln_lora).chunk(3, dim=-1)
                    gate_list.append(g[0].float())  # (S[+1], D)

            # G_all: (M, S[+1], D) in FP32
            g_all = torch.stack(gate_list, dim=0)
            g_sched = g_all[:, :s_len, :]  # (M, S, D)
            g_zero = g_all[:, s_len, :] if include_zero_t else None  # (M, D)

            g_mean = g_sched.mean(dim=1, keepdim=True)  # (M, 1, D)
            g_centered = g_sched - g_mean  # (M, S, D)

            # Matrix A in R^{S x (M*D)} -> tiny S x S Gram matrix eigendecomposition (<5 ms!)
            a_mat = g_centered.permute(1, 0, 2).reshape(s_len, n_mod * d_model)
            gram = torch.matmul(a_mat, a_mat.transpose(0, 1))  # (S, S) FP32
            gram = 0.5 * (gram + gram.transpose(0, 1))
            eigvals, eigvecs = torch.linalg.eigh(gram.cpu())
            eigvals = torch.clamp(eigvals, min=0.0)

            # Sort descending
            order = torch.argsort(eigvals, descending=True)
            eigvals = eigvals[order]
            eigvecs = eigvecs[:, order]

            total_energy = float(eigvals.sum().item())
            k_eff = min(req_rank, s_len)
            if total_energy <= 1e-12:
                return cls(
                    c_start=c_start,
                    c_end=c_end,
                    rank=k_eff,
                    num_steps=s_len,
                    model_channels=d_model,
                    basis_b=torch.zeros((s_len, k_eff), dtype=torch.float32),
                    w_weights=torch.zeros((n_mod, k_eff, d_model), device=model_dev, dtype=model_dt),
                    gate_mean=g_mean.squeeze(1) if keep_gate_mean else None,
                    basis_b_zero=torch.zeros((k_eff,), dtype=torch.float32) if include_zero_t else None,
                    explained_variance=1.0,
                    singular_values=[0.0] * k_eff,
                    build_ms=(time.perf_counter() - t0) * 1000.0,
                )

            u_k = eigvecs[:, :k_eff].contiguous()  # (S, K) on CPU FP32
            top_eigs = eigvals[:k_eff]
            s_vals = torch.sqrt(top_eigs)
            explained = float(top_eigs.sum().item() / total_energy)

            # Scale basis_b to unit RMS (~1.0) so w_weights keeps exact gate magnitude in BF16
            rms_scale = math.sqrt(float(s_len))
            basis_b = u_k * rms_scale  # (S, K)

            # Project A onto u_k: w_flat = (u_k^T @ A) / rms_scale  -> shape (K, M*D)
            u_k_dev = u_k.to(device=model_dev, dtype=torch.float32)
            w_flat = torch.matmul(u_k_dev.transpose(0, 1), a_mat) / rms_scale  # (K, M*D)
            w_weights = w_flat.reshape(k_eff, n_mod, d_model).permute(1, 0, 2).contiguous()

            # Optional I2V frame-0 (t=0.0) coordinate projected onto w_weights
            basis_b_zero: torch.Tensor | None = None
            if include_zero_t and g_zero is not None:
                gz_c = (g_zero - g_mean.squeeze(1)).reshape(-1)  # (M*D,)
                # Since rows of w_flat are orthogonal with ||w_flat[k]||^2 = top_eigs[k] / s_len:
                w_norm_sq = (w_flat * w_flat).sum(dim=1).clamp_min(1e-12)
                b0 = torch.matmul(w_flat, gz_c) / w_norm_sq
                basis_b_zero = b0.detach().cpu().float()

            w_out = w_weights.to(dtype=model_dt).contiguous()
            gm_out = g_mean.squeeze(1).detach().cpu().float() if keep_gate_mean else None

        build_ms = (time.perf_counter() - t0) * 1000.0
        return cls(
            c_start=c_start,
            c_end=c_end,
            rank=k_eff,
            num_steps=s_len,
            model_channels=d_model,
            basis_b=basis_b,
            w_weights=w_out,
            gate_mean=gm_out,
            basis_b_zero=basis_b_zero,
            explained_variance=explained,
            singular_values=[float(v.item()) for v in s_vals],
            build_ms=build_ms,
        )


class LiteCaState:
    """
    Per-branch (pos / neg / cfg) LiteCa anchor cache + online Test-Time Correction (TTC).

    Memory footprint per branch: (K + 1) hidden tensors of shape (B, T, H, W, D).
    At 640x384x25f (BF16) with K=2: 3 * 26.2 MB ~= 79 MB per branch (~158 MB total).
    """

    def __init__(self, schedule: LiteCaSchedule, config: LiteCaConfig | None = None) -> None:
        self.schedule = schedule
        self.config = config or LiteCaConfig(rank=schedule.rank, cache_range=(schedule.c_start, schedule.c_end))
        self.c_res: torch.Tensor | None = None
        self.c_basis: list[torch.Tensor] = []
        self.anchor_step: int | None = None
        self.ttc_lambda: float = 1.0
        self.ttc_updates: int = 0
        self.last_rel_error: float | None = None
        self.has_i2v_frame0: bool = False

        # Transient per-anchor accumulation state (always cleared in finish_anchor / clear)
        self._pending_step: int | None = None
        self._active_w_view: torch.Tensor | None = None
        self._prev_c_res: torch.Tensor | None = None
        self._prev_u_pred: torch.Tensor | None = None
        self._defer_c_res: bool = False

    @property
    def cache_range(self) -> tuple[int, int]:
        """Return the inclusive-exclusive (start, end) block index range covered by this cache."""
        return (self.schedule.c_start, self.schedule.c_end)

    def can_predict(self, expected_shape: tuple[int, ...] | torch.Size) -> bool:
        """Return True if an anchor residual with matching shape is available for prediction."""
        return (
            self.c_res is not None
            and self.anchor_step is not None
            and tuple(self.c_res.shape) == tuple(expected_shape)
        )

    def _compute_basis_term(self, step_idx: int, has_i2v_frame0: bool) -> torch.Tensor | None:
        """Compute U = sum_k (b_k(step_idx) - b_k(anchor_step)) * C_k(anchor_step)."""
        if self.c_res is None or self.anchor_step is None or self.schedule.rank <= 0 or not self.c_basis:
            return None
        deltas = self.schedule.get_delta_b_scalars(step_idx, self.anchor_step)
        u = torch.zeros_like(self.c_res)
        use_i2v_slice = bool(has_i2v_frame0 and u.ndim >= 2 and u.shape[1] > 1)
        for k, db in enumerate(deltas):
            if abs(db) <= 1e-12 or k >= len(self.c_basis):
                continue
            if use_i2v_slice:
                u[:, 1:].add_(self.c_basis[k][:, 1:], alpha=db)
            else:
                u.add_(self.c_basis[k], alpha=db)
        return u

    def begin_anchor(
        self,
        h_mid_in: torch.Tensor,
        step_idx: int,
        *,
        has_i2v_frame0: bool = False,
        defer_c_res: bool = False,
    ) -> None:
        """
        Prepare compact accumulators for a full anchor pass over blocks [c_start, c_end).
        When defer_c_res=True, the caller will supply true_delta=(h_end - h_mid_in) to
        finish_anchor(), avoiding redundant per-module c_res additions and reusing c_res in-place.
        """
        self._prev_c_res = None
        self._prev_u_pred = None
        self._defer_c_res = bool(defer_c_res)

        want_ttc = (
            self.config.ttc_enabled
            and self.schedule.rank > 0
            and self.can_predict(h_mid_in.shape)
            and self.anchor_step is not None
            and int(self.anchor_step) != int(step_idx)
        )
        if want_ttc:
            # Snapshot previous residual and basis prediction U before reusing c_basis buffers
            self._prev_c_res = self.c_res
            self._prev_u_pred = self._compute_basis_term(step_idx, has_i2v_frame0)
            if not self._defer_c_res:
                self.c_res = torch.zeros_like(h_mid_in)
        elif not self._defer_c_res:
            if self.c_res is not None and self.c_res.shape == h_mid_in.shape and self.c_res.device == h_mid_in.device and self.c_res.dtype == h_mid_in.dtype:
                self.c_res.zero_()
            else:
                self.c_res = torch.zeros_like(h_mid_in)

        k_rank = self.schedule.rank
        if (
            len(self.c_basis) == k_rank
            and (
                k_rank == 0
                or (
                    self.c_basis[0].shape == h_mid_in.shape
                    and self.c_basis[0].device == h_mid_in.device
                    and self.c_basis[0].dtype == h_mid_in.dtype
                )
            )
        ):
            for buf in self.c_basis:
                buf.zero_()
        else:
            self.c_basis = [torch.zeros_like(h_mid_in) for _ in range(k_rank)]

        self._pending_step = int(step_idx)
        self.has_i2v_frame0 = bool(has_i2v_frame0)
        self._active_w_view = (
            self.schedule.get_w_view(h_mid_in.device, h_mid_in.dtype)
            if k_rank > 0
            else None
        )

    def accumulate(
        self,
        mod_idx: int,
        gate: torch.Tensor,
        feat: torch.Tensor,
        *,
        gated_out: torch.Tensor | None = None,
    ) -> None:
        """
        Accumulate one sub-module output into C_res (unless deferred) and C_basis[0..K-1] in-place.
        gate: broadcastable to feat, e.g. (B, T, 1, 1, D)
        feat: (B, T, H, W, D) un-gated module output f_m(h)
        gated_out: optional precomputed (gate * feat) in c_res.dtype to avoid double multiply
        """
        if not self._defer_c_res:
            if self.c_res is None:
                raise RuntimeError("LiteCaState.begin_anchor() must be called before accumulate().")
            target_dt = self.c_res.dtype
            if gated_out is not None:
                self.c_res.add_(gated_out if gated_out.dtype == target_dt else gated_out.to(target_dt))
            else:
                g_t = gate if gate.dtype == target_dt else gate.to(target_dt)
                f_t = feat if feat.dtype == target_dt else feat.to(target_dt)
                self.c_res.addcmul_(g_t, f_t)

        k_rank = len(self.c_basis)
        if k_rank <= 0:
            return
        target_dt = self.c_basis[0].dtype
        w_view = self._active_w_view
        if w_view is None:
            w_view = self.schedule.get_w_view(self.c_basis[0].device, target_dt)
            self._active_w_view = w_view
        f_b = feat if feat.dtype == target_dt else feat.to(target_dt)
        w_m = w_view[mod_idx]  # (K, 1, 1, 1, D)
        for k in range(k_rank):
            self.c_basis[k].addcmul_(w_m[k], f_b)

    def _solve_ttc(
        self,
        true_delta: torch.Tensor,
        prev_c_res: torch.Tensor,
        u_pred: torch.Tensor,
        *,
        has_i2v_frame0: bool = False,
        eps: float = 1e-6,
    ) -> float:
        """
        Closed-form 1D least-squares Test-Time Correction (TTC):
            lambda* = <true_delta - prev_c_res, u_pred> / (||u_pred||^2 + eps)
        Computed frame-by-frame in FP32 so peak extra VRAM stays <10 MB even on 3D video.
        """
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
            return self.ttc_lambda

        lam_raw = num / (den + eps)
        if not math.isfinite(lam_raw):
            return self.ttc_lambda

        lam_clipped = max(float(self.config.ttc_min), min(float(self.config.ttc_max), float(lam_raw)))
        if self.ttc_updates == 0:
            self.ttc_lambda = lam_clipped
        else:
            alpha = max(0.0, min(1.0, float(self.config.ttc_ema)))
            self.ttc_lambda = alpha * lam_clipped + (1.0 - alpha) * self.ttc_lambda
        self.ttc_updates += 1

        # Compute post-TTC relative prediction error for diagnostics & adaptive skip gating
        if true_sq > eps:
            err_sq = 0.0
            lam_use = self.ttc_lambda
            if true_delta.ndim >= 2:
                for ti in range(t_start, t_end):
                    pred_f = prev_c_res[:, ti].float() + lam_use * u_pred[:, ti].float()
                    e_f = true_delta[:, ti].float() - pred_f
                    err_sq += float((e_f * e_f).sum().item())
            else:
                e_f = true_delta.float() - (prev_c_res.float() + lam_use * u_pred.float())
                err_sq = float((e_f * e_f).sum().item())
            self.last_rel_error = math.sqrt(max(0.0, err_sq) / max(true_sq, eps))
        return self.ttc_lambda

    def update_ttc(
        self,
        true_delta: torch.Tensor,
        step_idx: int,
        *,
        has_i2v_frame0: bool | None = None,
    ) -> float:
        """
        Public online TTC update against the currently stored anchor state.
        Returns the updated clipped (and EMA-smoothed after first update) ttc_lambda.
        """
        if not self.config.ttc_enabled or self.c_res is None or self.anchor_step is None:
            return self.ttc_lambda
        i2v = self.has_i2v_frame0 if has_i2v_frame0 is None else bool(has_i2v_frame0)
        u_pred = self._compute_basis_term(step_idx, i2v)
        if u_pred is None:
            return self.ttc_lambda
        return self._solve_ttc(true_delta, self.c_res, u_pred, has_i2v_frame0=i2v)

    def finish_anchor(self, true_delta: torch.Tensor | None = None) -> float:
        """Finalize anchor step, run TTC against previous anchor if available, and free temporaries."""
        try:
            if self._prev_c_res is not None and self._prev_u_pred is not None:
                td = true_delta if true_delta is not None else self.c_res
                if td is not None:
                    self._solve_ttc(td, self._prev_c_res, self._prev_u_pred, has_i2v_frame0=self.has_i2v_frame0)
            self._prev_u_pred = None
            if true_delta is not None:
                if self.c_res is not None and self.c_res.shape == true_delta.shape and self.c_res.device == true_delta.device and self.c_res.dtype == true_delta.dtype:
                    self.c_res.copy_(true_delta)
                else:
                    self.c_res = true_delta.detach().clone()
        finally:
            self._prev_c_res = None
            self._prev_u_pred = None
            self._active_w_view = None
            self._defer_c_res = False
            if self._pending_step is not None:
                self.anchor_step = self._pending_step
                self._pending_step = None
        return self.ttc_lambda

    def predict_delta(
        self,
        step_idx: int,
        *,
        has_i2v_frame0: bool | None = None,
    ) -> torch.Tensor:
        """
        Forecast block-range hidden delta at skipped step_idx:
            delta_h(t) = C_res(a) + lambda * sum_{k=1}^K (b_k(t) - b_k(a)) * C_k(a)
        """
        if self.c_res is None or self.anchor_step is None:
            raise RuntimeError("LiteCaState has no cached anchor; cannot predict_delta().")
        out = self.c_res.clone()
        if self.schedule.rank <= 0 or not self.c_basis:
            return out

        lam = float(self.ttc_lambda) if self.config.ttc_enabled else 1.0
        deltas = self.schedule.get_delta_b_scalars(step_idx, self.anchor_step)
        i2v = self.has_i2v_frame0 if has_i2v_frame0 is None else bool(has_i2v_frame0)
        use_i2v_slice = bool(i2v and out.ndim >= 2 and out.shape[1] > 1)

        for k, db in enumerate(deltas):
            coeff = lam * db
            if abs(coeff) <= 1e-12 or k >= len(self.c_basis):
                continue
            if use_i2v_slice:
                out[:, 1:].add_(self.c_basis[k][:, 1:], alpha=coeff)
            else:
                out.add_(self.c_basis[k], alpha=coeff)
        return out

    def clear(self) -> None:
        """Immediately release all cached GPU tensors."""
        self.c_res = None
        self.c_basis.clear()
        self.anchor_step = None
        self._pending_step = None
        self._active_w_view = None
        self._prev_c_res = None
        self._prev_u_pred = None
        self.last_rel_error = None


__all__ = [
    "LiteCaConfig",
    "should_skip_step",
    "LiteCaSchedule",
    "LiteCaState",
]

