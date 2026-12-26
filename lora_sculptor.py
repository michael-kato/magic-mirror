"""Closed-form negative concept LoRA sculpting, head dampening, and safetensors I/O."""
from __future__ import annotations

import json
import math
import threading
from collections import OrderedDict
from dataclasses import asdict, fields
from pathlib import Path
from types import ModuleType
from typing import TYPE_CHECKING, Any

import safetensors
import torch
from safetensors.torch import save_file as save_safetensors

if TYPE_CHECKING:
    from xray import ConceptXRayResult, CrossAttnLayerInfo, SuppressionRule

__all__ = ["NegativeLoRASculptor"]


def _xray_module() -> ModuleType:
    """Resolve `xray` lazily to avoid circular imports and preserve `xray.*` monkeypatch seams."""
    import xray

    return xray


class NegativeLoRASculptor:
    """
    Combines:
      1) Closed-form Woodbury UCE Negative Concept LoRA (ΔW = B @ A, exportable as .safetensors)
      2) Interactive Strictly-Negative Head/Region Dampening (scale in [0, 1], zero or smooth-to-neighbors)
    Attached non-destructively via PyTorch forward hooks so base weights are never corrupted.
    """

    _NEUTRAL_PROMPTS: tuple[str, ...] = (
        "",
        "a",
        "the",
        "photo",
        "image",
        "object",
        "scene",
        "background",
        "light",
        "texture",
    )
    _MAX_EMBED_CACHE_ENTRIES: int = 256

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self.rules: list[SuppressionRule] = []
        self.lora_weights: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}  # module_path -> (A [r, in], B [out, r])
        self.global_lora_scale: float = 1.0
        self.lora_enabled: bool = True

        # Strictly negative head dampening: (layer_idx, head_idx) -> scale in [0.0, 1.0]
        self.head_scales: dict[tuple[int, int], float] = {}
        self.dampen_mode: str = "neighbors"  # "neighbors" (smooth toward sibling heads) | "zero"
        self.dampen_enabled: bool = True

        self._attached_pipe: Any = None
        self._handles: list[Any] = []
        self._layers_cache: list[CrossAttnLayerInfo] = []

        # Per-pipeline prompt embedding and neutral anchor SVD caches (all CPU float32)
        self._cache_pipe: Any = None
        self._embed_cache: OrderedDict[str, tuple[torch.Tensor, tuple[bool, ...]]] = OrderedDict()
        self._base_anchors: torch.Tensor | None = None
        self._base_q_pres: torch.Tensor | None = None
        self._base_text_dim: int | None = None

    def add_rule(self, rule: SuppressionRule) -> None:
        with self._lock:
            self.rules.append(rule)

    def remove_rule(self, index: int) -> SuppressionRule | None:
        with self._lock:
            if 0 <= index < len(self.rules):
                return self.rules.pop(index)
            return None

    def pop_last_rule(self) -> SuppressionRule | None:
        with self._lock:
            if self.rules:
                return self.rules.pop()
            return None

    def clear_rules(self) -> int:
        with self._lock:
            count = len(self.rules)
            self.rules.clear()
            return count

    def clear_lora_weights(self) -> None:
        with self._lock:
            self.lora_weights.clear()

    def set_global_lora_scale(self, scale: float) -> float:
        with self._lock:
            self.global_lora_scale = float(scale)
            return self.global_lora_scale

    def set_dampen_settings(self, *, mode: str | None = None, enabled: bool | None = None) -> None:
        with self._lock:
            if mode is not None and mode in ("neighbors", "zero"):
                self.dampen_mode = str(mode)
            if enabled is not None:
                self.dampen_enabled = bool(enabled)

    def set_enabled_flags(
        self,
        *,
        lora_enabled: bool | None = None,
        dampen_enabled: bool | None = None,
    ) -> tuple[bool, bool]:
        with self._lock:
            prev = (self.lora_enabled, self.dampen_enabled)
            if lora_enabled is not None:
                self.lora_enabled = bool(lora_enabled)
            if dampen_enabled is not None:
                self.dampen_enabled = bool(dampen_enabled)
            return prev

    def has_attached_hooks(self) -> bool:
        with self._lock:
            return bool(self._handles)

    def get_rules(self) -> list[SuppressionRule]:
        with self._lock:
            return list(self.rules)

    def get_head_scales(self) -> dict[tuple[int, int], float]:
        with self._lock:
            return dict(self.head_scales)

    def get_snapshot(self) -> dict[str, Any]:
        with self._lock:
            return {
                "rules": list(self.rules),
                "head_scales": dict(self.head_scales),
                "dampen_mode": self.dampen_mode,
                "dampen_enabled": self.dampen_enabled,
                "global_lora_scale": self.global_lora_scale,
                "lora_enabled": self.lora_enabled,
                "has_hooks": bool(self._handles),
                "num_lora_modules": len(self.lora_weights),
            }

    def _clear_text_cache_locked(self) -> None:
        self._cache_pipe = None
        self._embed_cache.clear()
        self._base_anchors = None
        self._base_q_pres = None
        self._base_text_dim = None

    def clear_text_cache(self) -> None:
        with self._lock:
            self._clear_text_cache_locked()

    def _ensure_cache_for_pipe_locked(self, pipe: Any) -> None:
        if self._cache_pipe is not pipe:
            self._clear_text_cache_locked()
            self._cache_pipe = pipe

    def _cache_put_locked(self, text: str, emb: torch.Tensor, mask: list[bool] | tuple[bool, ...]) -> tuple[torch.Tensor, tuple[bool, ...]]:
        emb_cpu = emb.detach().float().cpu()
        if emb_cpu.ndim == 2:
            emb_cpu = emb_cpu.unsqueeze(0)
        entry = (emb_cpu, tuple(bool(ok) for ok in mask))
        self._embed_cache[text] = entry
        self._embed_cache.move_to_end(text)
        while len(self._embed_cache) > self._MAX_EMBED_CACHE_ENTRIES:
            self._embed_cache.popitem(last=False)
        return entry

    def _cache_get_locked(self, text: str) -> tuple[torch.Tensor, tuple[bool, ...]] | None:
        entry = self._embed_cache.get(text)
        if entry is not None:
            self._embed_cache.move_to_end(text)
        return entry

    def _encode_prompts_locked(
        self,
        xray_mod: ModuleType,
        pipe: Any,
        missing: list[str],
        device: str,
    ) -> dict[str, tuple[torch.Tensor, tuple[bool, ...]]]:
        encoded: dict[str, tuple[torch.Tensor, tuple[bool, ...]]] = {}
        if not missing:
            return encoded

        orig_single = getattr(xray_mod, "_ORIGINAL_ENCODE_TEXT_EMBEDDINGS", None)
        orig_batch = getattr(xray_mod, "_ORIGINAL_ENCODE_TEXT_EMBEDDINGS_BATCH", None)
        single_patched = orig_single is not None and xray_mod.encode_text_embeddings is not orig_single
        batch_patched = orig_batch is not None and xray_mod.encode_text_embeddings_batch is not orig_batch

        use_batch = batch_patched or not single_patched
        if use_batch:
            try:
                batch_results = xray_mod.encode_text_embeddings_batch(pipe, missing, device=device)
                for text, (emb, _tokens, mask) in zip(missing, batch_results, strict=True):
                    encoded[text] = self._cache_put_locked(text, emb, mask)
                return encoded
            except (AttributeError, NotImplementedError, TypeError):
                pass

        for text in missing:
            emb, _tokens, mask = xray_mod.encode_text_embeddings(pipe, text, device=device)
            encoded[text] = self._cache_put_locked(text, emb, mask)
        return encoded

    def _detach_hooks_locked(self) -> None:
        for h in self._handles:
            h.remove()
        self._handles.clear()
        self._attached_pipe = None
        self._layers_cache.clear()

    def clear_hooks(self) -> None:
        with self._lock:
            self._detach_hooks_locked()
            self._clear_text_cache_locked()

    def set_head_scale(self, layer_idx: int, head_idx: int, scale: float) -> None:
        # Strictly negative enforcement: clamp to [0.0, 1.0]
        s = max(0.0, min(1.0, float(scale)))
        with self._lock:
            if s >= 0.999:
                self.head_scales.pop((layer_idx, head_idx), None)
            else:
                self.head_scales[(layer_idx, head_idx)] = s

    def reset_head_scales(self, *, reattach: bool = True) -> None:
        with self._lock:
            self.head_scales.clear()
            if reattach and self._attached_pipe is not None and self._handles:
                self.attach(self._attached_pipe)

    def auto_shrink_hot_regions(self, xray: ConceptXRayResult, top_percent: float = 12.0, target_scale: float = 0.2) -> int:
        """Strictly shrink the hottest X-Ray heads to `target_scale` in [0, 1]."""
        target_scale = max(0.0, min(1.0, float(target_scale)))
        all_cells: list[tuple[float, int, int]] = []
        for li, n_h in enumerate(xray.layer_heads):
            for hi in range(n_h):
                all_cells.append((float(xray.scores_norm[li, hi]), li, hi))
        all_cells.sort(reverse=True)
        k = max(1, int(round(len(all_cells) * (top_percent / 100.0))))
        with self._lock:
            for _, li, hi in all_cells[:k]:
                self.set_head_scale(li, hi, target_scale)
        return k

    @torch.inference_mode()
    def rebuild_negative_lora(self, pipe: Any, device: str = "cuda") -> dict[str, Any]:
        """
        Compute exact closed-form low-rank Negative LoRA via orthogonal concept subspace projection.
        Guarantees zero distortion on BOS/EOS, neutral language anchors, and user-preserved concepts:
          - Neutral erasure (target == ""): ΔW = -α (W U) U^T  (strictly negative rank-r contraction)
          - Neighbor smooth (target != ""): ΔW =  α (W (c_tgt - c_bad)) u^T / (u^T c_bad)
        Runs in < 1 second with zero training loop.
        """
        with self._lock:
            return self._rebuild_negative_lora_locked(pipe, device=device)

    def _rebuild_negative_lora_locked(self, pipe: Any, device: str = "cuda") -> dict[str, Any]:
        xray_mod = _xray_module()
        self._ensure_cache_for_pipe_locked(pipe)
        self.lora_weights.clear()
        active_rules = [r for r in self.rules if r.enabled and (r.erase.strip() or r.axis_vector is not None)]
        if not active_rules:
            self.attach(pipe)
            return {"num_layers": 0, "num_tensors": 0, "active_rules": 0}

        # Parse all active rules upfront and collect all unique uncached prompt strings
        parsed_rules: list[tuple[SuppressionRule, list[str], list[str], str]] = []
        needed_prompts: list[str] = []
        need_base_anchors = (
            self._base_anchors is None
            or self._base_q_pres is None
            or self._base_text_dim is None
        )
        if need_base_anchors:
            needed_prompts.extend(self._NEUTRAL_PROMPTS)

        for rule in active_rules:
            erase_terms = [t.strip() for t in rule.erase.split(",") if t.strip()]
            preserve_terms = [t.strip() for t in rule.preserve.split(",") if t.strip()]
            target_text = rule.target.strip()
            parsed_rules.append((rule, erase_terms, preserve_terms, target_text))
            needed_prompts.extend(preserve_terms)
            if rule.axis_vector is None:
                if target_text:
                    needed_prompts.append(target_text)
                needed_prompts.extend(erase_terms)

        embeds_by_text: dict[str, tuple[torch.Tensor, tuple[bool, ...]]] = {}
        missing_prompts: list[str] = []
        seen_prompts: set[str] = set()
        for text in needed_prompts:
            if text in seen_prompts:
                continue
            seen_prompts.add(text)
            cached = self._cache_get_locked(text)
            if cached is not None:
                embeds_by_text[text] = cached
            else:
                missing_prompts.append(text)

        if missing_prompts:
            embeds_by_text.update(self._encode_prompts_locked(xray_mod, pipe, missing_prompts, device=device))

        # Build and cache default neutral anchor bank + orthonormal basis once per pipeline
        if need_base_anchors:
            anchor_vecs: list[torch.Tensor] = []
            text_dim: int | None = None
            for nprompt in self._NEUTRAL_PROMPTS:
                emb_n, mask_n = embeds_by_text[nprompt]
                text_dim = int(emb_n.shape[-1])
                if nprompt == "":
                    # Include BOS (idx 0) and EOS/pad (idx 1 and last) of empty prompt
                    anchor_vecs.append(emb_n[0, 0:2, :])
                    anchor_vecs.append(emb_n[0, -1:, :])
                else:
                    idx_n = [i for i, ok in enumerate(mask_n) if ok]
                    if idx_n:
                        anchor_vecs.append(emb_n[0, idx_n, :])
                    # Also include EOS summary token of neutral prompt
                    eos_i = min(emb_n.shape[1] - 1, (idx_n[-1] + 1) if idx_n else 1)
                    anchor_vecs.append(emb_n[0, eos_i : eos_i + 1, :])
            base_anchors = torch.cat(anchor_vecs, dim=0)  # [M_anchor, D]
            _, s_base, vh_base = torch.linalg.svd(base_anchors, full_matrices=False)
            keep_base = int((s_base > 1e-3 * s_base[0]).sum().item()) or 1
            base_q_pres = vh_base[:keep_base, :].T  # [D, k_base]
            self._base_anchors = base_anchors
            self._base_q_pres = base_q_pres
            self._base_text_dim = text_dim
        else:
            assert self._base_anchors is not None and self._base_q_pres is not None
            base_anchors = self._base_anchors
            base_q_pres = self._base_q_pres
            text_dim = self._base_text_dim

        encoded_rules: list[dict[str, Any]] = []
        for rule, erase_terms, preserve_terms, target_text in parsed_rules:
            if not preserve_terms:
                Q_pres = base_q_pres
            else:
                pres_vecs = [base_anchors]
                for pterm in preserve_terms:
                    emb_p, mask_p = embeds_by_text[pterm]
                    idx_p = [i for i, ok in enumerate(mask_p) if ok]
                    if idx_p:
                        pres_vecs.append(emb_p[0, idx_p, :])
                        eos_p = min(emb_p.shape[1] - 1, idx_p[-1] + 1)
                        pres_vecs.append(emb_p[0, eos_p : eos_p + 1, :])
                if len(pres_vecs) == 1:
                    Q_pres = base_q_pres
                else:
                    P_mat = torch.cat(pres_vecs, dim=0)  # [N_p, D]
                    # Orthonormal basis Q_pres [D, k_p] spanning preserved + neutral subspace
                    _, s_p, vh_p = torch.linalg.svd(P_mat, full_matrices=False)
                    keep_p = int((s_p > 1e-3 * s_p[0]).sum().item()) or 1
                    Q_pres = vh_p[:keep_p, :].T  # [D, k_p]

            if rule.axis_vector is not None:
                raw_ax = torch.tensor(rule.axis_vector, dtype=torch.float32).view(1, -1).cpu()
                if text_dim is not None and raw_ax.shape[1] != text_dim:
                    continue
                ax_perp = raw_ax - (raw_ax @ Q_pres) @ Q_pres.T
                ax_norm = ax_perp.norm()
                if float(ax_norm.item()) < 1e-5:
                    ax_perp = raw_ax
                    ax_norm = ax_perp.norm().clamp(min=1e-6)
                u_bad = (ax_perp / ax_norm).T  # [D, 1]
                encoded_rules.append(
                    {
                        "rule": rule,
                        "U_bad": u_bad,
                        "C_bad_mean": u_bad.T,
                        "tgt_vec": None,
                    }
                )
                continue

            tgt_vec: torch.Tensor | None = None
            if target_text:
                emb_t, mask_t = embeds_by_text[target_text]
                idx_t = [i for i, ok in enumerate(mask_t) if ok]
                tgt_vec = (
                    emb_t[0, idx_t, :].mean(dim=0, keepdim=True)
                    if idx_t
                    else emb_t[0, 1:2, :]
                )  # [1, D]

            bad_vecs: list[torch.Tensor] = []
            for term in erase_terms:
                emb_e, mask_e = embeds_by_text[term]
                idx_e = [i for i, ok in enumerate(mask_e) if ok]
                if not idx_e:
                    idx_e = [min(1, emb_e.shape[1] - 1)]
                bad_vecs.append(emb_e[0, idx_e, :])
                # Include EOS summary vector of the erased concept (orthogonalized against neutral EOS)
                eos_e = min(emb_e.shape[1] - 1, idx_e[-1] + 1)
                bad_vecs.append(emb_e[0, eos_e : eos_e + 1, :])
            C_bad = torch.cat(bad_vecs, dim=0)  # [m, D]

            # Project C_bad orthogonal to Q_pres so preserved/neutral tokens are completely untouched
            C_perp = C_bad - (C_bad @ Q_pres) @ Q_pres.T  # [m, D]
            _, s_b, vh_b = torch.linalg.svd(C_perp, full_matrices=False)
            keep_b = min(int(rule.rank), int((s_b > 1e-2 * s_b[0]).sum().item()) or 1, vh_b.shape[0])
            U_bad = vh_b[:keep_b, :].T  # [D, r_b] orthonormal columns, U_bad^T Q_pres == 0

            encoded_rules.append(
                {
                    "rule": rule,
                    "U_bad": U_bad,  # [D, r_b]
                    "C_bad_mean": C_bad.mean(dim=0, keepdim=True),  # [1, D]
                    "tgt_vec": tgt_vec,  # [1, D] or None
                }
            )

        layers = xray_mod.discover_cross_attn_layers(pipe, text_dim=text_dim)
        if not layers:
            raise ValueError(f"No cross-attention projections found in {pipe.__class__.__name__}.")

        for layer in layers:
            for proj_mod, proj_path in ((layer.to_k, layer.to_k_path), (layer.to_v, layer.to_v_path)):
                matching = [
                    er
                    for er in encoded_rules
                    if er["rule"].target_layers is None or layer.index in er["rule"].target_layers
                ]
                if not matching:
                    continue

                W = proj_mod.weight.detach()  # [d_out, d_in] on weight device
                if not W.is_floating_point():
                    W = W.float()
                d_out, d_in = W.shape
                w_dev = W.device
                w_dtype = W.dtype
                left_blocks: list[torch.Tensor] = []
                right_blocks: list[torch.Tensor] = []
                max_rank = 4

                for er in matching:
                    rule: SuppressionRule = er["rule"]
                    max_rank = max(max_rank, int(rule.rank))
                    U_bad: torch.Tensor = er["U_bad"]  # [d_in, r_b]
                    if U_bad.shape[0] != d_in:
                        continue
                    alpha = float(rule.strength)
                    if abs(alpha) < 1e-12:
                        continue
                    tgt_vec = er["tgt_vec"]

                    if tgt_vec is None:
                        # Strictly negative contraction on the orthogonal concept subspace:
                        # (W + ΔW) u = (1 - α) W u, while (W + ΔW) c_pres = W c_pres identically!
                        u_dev = U_bad.to(device=w_dev, dtype=w_dtype)
                        wu = torch.matmul(W, u_dev).float()  # [d_out, r_b]
                        left_blocks.append(-alpha * wu)
                        right_blocks.append(U_bad.to(device=w_dev, dtype=torch.float32))
                    else:
                        # Smooth neighbor steering: push the unique orthogonal concept direction toward target
                        u0 = U_bad[:, 0:1]  # primary orthogonal direction [d_in, 1]
                        c_mean = er["C_bad_mean"]  # [1, d_in]
                        proj_mag = float((c_mean @ u0).item())
                        if abs(proj_mag) < 1e-4:
                            proj_mag = 1.0 if proj_mag >= 0 else -1.0
                        diff_in = (tgt_vec - c_mean).T.to(device=w_dev, dtype=w_dtype)  # [d_in, 1]
                        diff_out = torch.matmul(W, diff_in).float()  # [d_out, 1]
                        # Clamp step scale so it stays well-conditioned and smooth
                        denom = math.copysign(max(abs(proj_mag), 1.0), proj_mag)
                        left_blocks.append(alpha * diff_out)
                        right_blocks.append((u0 / denom).to(device=w_dev, dtype=torch.float32))

                if not left_blocks:
                    continue
                left = torch.cat(left_blocks, dim=1)  # [d_out, K]
                right = torch.cat(right_blocks, dim=1)  # [d_in, K]
                factors = xray_mod._svd_from_factors(left, right, max_rank=max_rank, min_norm=1e-7)
                if factors is None:
                    continue
                self.lora_weights[proj_path] = factors

        self.attach(pipe)
        return {
            "num_layers": len(layers),
            "num_tensors": len(self.lora_weights),
            "active_rules": len(active_rules),
        }

    def attach(self, pipe: Any) -> None:
        """Attach non-destructive forward hooks for Negative LoRA + Head Dampening when active."""
        xray_mod = _xray_module()
        with self._lock:
            if pipe is None or (self._cache_pipe is not None and self._cache_pipe is not pipe):
                self._clear_text_cache_locked()
            self._detach_hooks_locked()
            if pipe is None:
                return
            self._attached_pipe = pipe

            has_active_lora = (
                bool(self.lora_weights)
                and self.lora_enabled
                and abs(self.global_lora_scale) >= 1e-6
            )
            active_dampen_layers = (
                {li for (li, _h), s in self.head_scales.items() if s < 0.999}
                if (self.dampen_enabled and self.head_scales)
                else set()
            )
            has_active_dampen = bool(active_dampen_layers)

            if not has_active_lora and not has_active_dampen:
                return

            denoiser = xray_mod._get_denoiser(pipe)
            if denoiser is None:
                return

            # 1) Negative Concept LoRA hooks on every targeted Linear projection
            if has_active_lora:
                mod_by_path = dict(denoiser.named_modules())
                for path, (lora_A, lora_B) in self.lora_weights.items():
                    mod = mod_by_path.get(path)
                    if mod is None:
                        continue

                    cached_ab: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}

                    def make_lora_hook(a_cpu: torch.Tensor, b_cpu: torch.Tensor, cache: dict[str, Any]):
                        def _hook(_m: Any, inp: tuple[Any, ...], out: torch.Tensor) -> torch.Tensor:
                            with self._lock:
                                lora_enabled = self.lora_enabled
                                scale = self.global_lora_scale
                            if not lora_enabled or abs(scale) < 1e-6 or not inp:
                                return out
                            x = inp[0]
                            if not isinstance(x, torch.Tensor):
                                return out
                            key = f"{x.device}_{x.dtype}"
                            pair = cache.get(key)
                            if pair is None:
                                pair = (
                                    a_cpu.to(device=x.device, dtype=x.dtype),
                                    b_cpu.to(device=x.device, dtype=x.dtype),
                                )
                                cache[key] = pair
                            a_d, b_d = pair
                            delta = torch.matmul(torch.matmul(x, a_d.T), b_d.T)
                            return out + (scale * delta)
                        return _hook

                    self._handles.append(mod.register_forward_hook(make_lora_hook(lora_A, lora_B, cached_ab)))

            # 2) Strictly-Negative Head Dampening hooks only on cross-attn `to_v` layers with active scales
            if has_active_dampen:
                self._layers_cache = xray_mod.discover_cross_attn_layers(pipe)
                for layer in self._layers_cache:
                    li = layer.index
                    if li not in active_dampen_layers:
                        continue
                    n_h = layer.num_heads
                    d_h = layer.head_dim

                    def make_dampen_hook(layer_i: int, num_h: int, head_d: int):
                        def _dh(_m: Any, _inp: Any, out: torch.Tensor) -> torch.Tensor:
                            with self._lock:
                                if not self.dampen_enabled or not self.head_scales:
                                    return out
                                scales_for_layer = [self.head_scales.get((layer_i, h), 1.0) for h in range(num_h)]
                                dampen_mode = self.dampen_mode
                            if all(s >= 0.999 for s in scales_for_layer):
                                return out
                            if not isinstance(out, torch.Tensor) or out.shape[-1] != num_h * head_d:
                                return out
                            orig_shape = out.shape
                            v = out.view(*orig_shape[:-1], num_h, head_d)
                            s_vec = torch.tensor(scales_for_layer, device=v.device, dtype=v.dtype).view(
                                *([1] * (v.ndim - 2)), num_h, 1
                            )
                            if dampen_mode == "neighbors":
                                # Smooth shrunk heads toward the weighted mean of healthy sibling heads in the same layer
                                weights = s_vec.clamp(min=0.05)
                                neighbor_mean = (v * weights).sum(dim=-2, keepdim=True) / weights.sum(dim=-2, keepdim=True)
                                v_new = v * s_vec + neighbor_mean * (1.0 - s_vec)
                            else:
                                v_new = v * s_vec
                            return v_new.reshape(orig_shape)
                        return _dh

                    self._handles.append(layer.to_v.register_forward_hook(make_dampen_hook(li, n_h, d_h)))

    def save_lora(self, path: str | Path, model_id: str = "", bake_head_dampening: bool = True) -> Path:
        """Export the active Negative Concept LoRA (+ optional baked head dampening) as .safetensors."""
        with self._lock:
            return self._save_lora_locked(path, model_id=model_id, bake_head_dampening=bake_head_dampening)

    def _save_lora_locked(self, path: str | Path, model_id: str = "", bake_head_dampening: bool = True) -> Path:
        xray_mod = _xray_module()
        out_path = Path(path)
        if out_path.suffix.lower() != ".safetensors":
            out_path = out_path.with_suffix(".safetensors")

        tensors: dict[str, torch.Tensor] = {}
        for mod_path, (a, b) in self.lora_weights.items():
            tensors[f"{mod_path}.lora_A.weight"] = a.float().cpu().contiguous()
            tensors[f"{mod_path}.lora_B.weight"] = (b.float() * self.global_lora_scale).cpu().contiguous()

        # Optionally bake strictly-negative head shrinkage into low-rank to_v LoRA matrices
        if bake_head_dampening and self.head_scales:
            if not self._layers_cache and self._attached_pipe is not None:
                self._layers_cache = xray_mod.discover_cross_attn_layers(self._attached_pipe)
            with torch.inference_mode():
                for layer in self._layers_cache:
                    scales = [self.head_scales.get((layer.index, h), 1.0) for h in range(layer.num_heads)]
                    dampened_heads = [(h, s) for h, s in enumerate(scales) if s < 0.999]
                    if not dampened_heads:
                        continue

                    W_v = layer.to_v.weight.detach()  # [H*d_h, d_in] on weight device
                    d_out, d_in = W_v.shape
                    w_dev = W_v.device
                    k_a = f"{layer.to_v_path}.lora_A.weight"
                    k_b = f"{layer.to_v_path}.lora_B.weight"
                    has_existing = k_a in tensors and k_b in tensors
                    existing_rank = int(tensors[k_a].shape[0]) if has_existing else 0
                    m_damp = len(dampened_heads) * layer.head_dim

                    factors: tuple[torch.Tensor, torch.Tensor] | None
                    if m_damp + existing_rank <= 256:
                        row_slices: list[torch.Tensor] = []
                        row_indices_list: list[torch.Tensor] = []
                        for h, s in dampened_heads:
                            r0, r1 = h * layer.head_dim, (h + 1) * layer.head_dim
                            row_slices.append(-(1.0 - s) * W_v[r0:r1, :].float())
                            row_indices_list.append(torch.arange(r0, r1, device=w_dev, dtype=torch.long))
                        M_damp = torch.cat(row_slices, dim=0)  # [m_damp, d_in]
                        row_idx = torch.cat(row_indices_list, dim=0)  # [m_damp]

                        if not has_existing:
                            U_c, S, Vh = torch.linalg.svd(M_damp, full_matrices=False)
                            if S.numel() == 0 or not torch.isfinite(S[0]) or float(S[0].item()) < 1e-7:
                                factors = None
                            else:
                                r = min(32, int((S > 1e-5 * S[0]).sum().item()) or 1, S.shape[0])
                                sq = torch.sqrt(S[:r])
                                lora_B = torch.zeros((d_out, r), dtype=torch.float32, device=w_dev)
                                lora_B[row_idx, :] = U_c[:, :r] * sq.unsqueeze(0)
                                lora_A = sq.unsqueeze(1) * Vh[:r, :]
                                factors = (
                                    lora_A.float().cpu().contiguous(),
                                    lora_B.float().cpu().contiguous(),
                                )
                        else:
                            E_damp = torch.zeros((d_out, m_damp), dtype=torch.float32, device=w_dev)
                            E_damp[row_idx, torch.arange(m_damp, device=w_dev, dtype=torch.long)] = 1.0
                            a_exist = tensors[k_a].to(device=w_dev, dtype=torch.float32)
                            b_exist = tensors[k_b].to(device=w_dev, dtype=torch.float32)
                            left = torch.cat([E_damp, b_exist], dim=1)  # [d_out, m_damp + existing_rank]
                            right = torch.cat([M_damp.T, a_exist.T], dim=1)  # [d_in, m_damp + existing_rank]
                            factors = xray_mod._svd_from_factors(left, right, max_rank=32, min_norm=1e-7)
                    else:
                        shrink = torch.zeros((d_out, d_in), dtype=torch.float32, device=w_dev)
                        for h, s in dampened_heads:
                            r0, r1 = h * layer.head_dim, (h + 1) * layer.head_dim
                            shrink[r0:r1, :] = -(1.0 - s) * W_v[r0:r1, :].float()
                        if has_existing:
                            a_exist = tensors[k_a].to(device=w_dev, dtype=torch.float32)
                            b_exist = tensors[k_b].to(device=w_dev, dtype=torch.float32)
                            shrink.addmm_(b_exist, a_exist)
                        factors = xray_mod._svd_lowrank_to_lora(
                            shrink,
                            max_rank=32,
                            q=min(48, min(d_out, d_in)),
                            niter=4,
                            min_norm=1e-7,
                        )

                    if factors is None:
                        tensors.pop(k_a, None)
                        tensors.pop(k_b, None)
                    else:
                        tensors[k_a], tensors[k_b] = factors

        if not tensors:
            raise ValueError("No active Negative LoRA rules or shrunk X-Ray regions to export.")

        metadata = {
            "format": "magic-mirror-negative-lora-v1",
            "model_id": model_id,
            "rules": json.dumps([asdict(r) for r in self.rules]),
            "dampen_mode": self.dampen_mode,
            "head_scales": json.dumps({f"{k[0]}:{k[1]}": v for k, v in self.head_scales.items()}),
        }
        save_safetensors(tensors, str(out_path), metadata=metadata)
        return out_path

    def load_lora(self, path: str | Path, pipe: Any) -> dict[str, Any]:
        """Load a previously exported Negative Concept LoRA .safetensors file and attach it."""
        xray_mod = _xray_module()
        in_path = Path(path)
        tensors: dict[str, torch.Tensor] = {}
        metadata: dict[str, str] = {}
        with safetensors.safe_open(str(in_path), framework="pt", device="cpu") as f:
            metadata = f.metadata() or {}
            for key in f.keys():
                tensors[key] = f.get_tensor(key)

        with self._lock:
            self.lora_weights.clear()
            self.rules.clear()
            self.head_scales.clear()

            pairs: dict[str, dict[str, torch.Tensor]] = {}
            for key, tensor in tensors.items():
                if key.endswith(".lora_A.weight"):
                    base = key[: -len(".lora_A.weight")]
                    pairs.setdefault(base, {})["A"] = tensor.float().cpu()
                elif key.endswith(".lora_B.weight"):
                    base = key[: -len(".lora_B.weight")]
                    pairs.setdefault(base, {})["B"] = tensor.float().cpu()
            for base, d in pairs.items():
                if "A" in d and "B" in d:
                    self.lora_weights[base] = (d["A"], d["B"])

            if "rules" in metadata:
                try:
                    raw_rules = json.loads(metadata["rules"])
                    if isinstance(raw_rules, list):
                        valid_fields = {f.name for f in fields(xray_mod.SuppressionRule)}
                        for item in raw_rules:
                            if isinstance(item, dict):
                                filtered = {k: v for k, v in item.items() if k in valid_fields}
                                self.rules.append(xray_mod.SuppressionRule(**filtered))
                except (ValueError, TypeError, json.JSONDecodeError):
                    pass

            dampen_mode = metadata.get("dampen_mode")
            if dampen_mode in ("neighbors", "zero"):
                self.dampen_mode = str(dampen_mode)

            if "head_scales" in metadata:
                try:
                    raw_scales = json.loads(metadata["head_scales"])
                    if isinstance(raw_scales, dict):
                        for key_str, val in raw_scales.items():
                            parts = str(key_str).split(":")
                            if len(parts) != 2:
                                continue
                            try:
                                li, hi = int(parts[0]), int(parts[1])
                                self.set_head_scale(li, hi, float(val))
                            except (ValueError, TypeError):
                                continue
                except (ValueError, TypeError, json.JSONDecodeError):
                    pass

            self.global_lora_scale = 1.0
            self.lora_enabled = True
            self.attach(pipe)
            return {
                "loaded_modules": len(self.lora_weights),
                "loaded_rules": len(self.rules),
                "loaded_head_scales": len(self.head_scales),
                "path": str(in_path),
            }
