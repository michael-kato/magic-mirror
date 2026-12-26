"""Flow-matching sigma schedule and Micro-DiT AdaLN-Zero velocity network."""
from __future__ import annotations

import array
import math
import random

from PIL import Image

from .prompt import NanoPromptConditioning
from .tensor import (
    NanoTensor,
    _eval_image_math,
    _f_strip_to_tensor_data,
    _tensor_to_f_strip,
)


def _coeffs_to_f_strip(coeffs: list[float], lat_w: int, lat_h: int) -> Image.Image:
    """Expand per-channel scalar coefficients into a (lat_w, C * lat_h) Pillow 'F' strip."""
    channels = len(coeffs)
    col = Image.frombytes("F", (1, channels), array.array("f", coeffs).tobytes())
    return col.resize((lat_w, channels * lat_h), Image.Resampling.NEAREST)


def build_flow_sigmas_pure(
    steps: int,
    shift: float = 3.0,
    schedule: str = "simple",
    num_timesteps: int = 1000,
) -> list[float]:
    """Exact pure-Python equivalent of `native_runtime.sampler.build_flow_sigmas`."""
    steps = max(1, int(steps))
    sig_table: list[float] = []
    for idx in range(1, num_timesteps + 1):
        t_val = float(idx) / float(num_timesteps)
        if shift != 1.0:
            sig = (shift * t_val) / (1.0 + (shift - 1.0) * t_val)
        else:
            sig = t_val
        sig_table.append(sig)

    if schedule == "karras":
        s_max = sig_table[-1]
        s_min = sig_table[0]
        rho = 7.0
        inv_rho = 1.0 / rho
        max_r = s_max ** inv_rho
        min_r = s_min ** inv_rho
        sigs: list[float] = []
        denom = max(1, steps - 1)
        for step_idx in range(steps):
            ramp = float(step_idx) / float(denom)
            sigs.append((max_r + ramp * (min_r - max_r)) ** rho)
        sigs.append(0.0)
        return sigs

    stride = float(len(sig_table)) / float(steps)
    sigs = [sig_table[-(1 + int(step_idx * stride))] for step_idx in range(steps)]
    sigs.append(0.0)
    return sigs


class NanoFlowModel:
    """
    Ultra-compact pure-Python AdaLN-Zero Flow-Matching velocity model.

    Runs sinusoidal timestep modulation + separable 3x3 spatial-channel residual
    refinement in 16-channel Cosmos / Wan 2.1 latent space with < 16 KB resident
    parameters and zero NumPy / PyTorch dependencies.
    """

    def __init__(self, latent_channels: int = 16, embed_dim: int = 64) -> None:
        self.latent_channels = int(latent_channels)
        self.embed_dim = int(embed_dim)
        # Compact deterministic AdaLN projection weights (16 x 8 = 128 floats)
        rng = random.Random(2026)
        self._adaln_w = tuple(
            tuple(rng.gauss(0.0, 0.08) for _ in range(8))
            for _ in range(self.latent_channels)
        )

    @property
    def resident_bytes(self) -> int:
        # 16x3 pseudo-inverse + 16x8 AdaLN weights, float32
        return (16 * 3 + self.latent_channels * 8) * 4

    def _timestep_adaln(self, sigma: float, embedding: tuple[float, ...]) -> tuple[list[float], list[float]]:
        """Compute per-channel AdaLN scale and gate from sinusoidal timestep + prompt embedding."""
        t_feats = [
            math.sin(sigma * math.pi * (k + 1)) * 0.5 + math.cos(sigma * math.pi * (k + 1)) * 0.5
            for k in range(8)
        ]
        scales: list[float] = []
        gates: list[float] = []
        for ch in range(self.latent_channels):
            w_row = self._adaln_w[ch]
            acc = 0.0
            for k in range(8):
                acc += w_row[k] * (t_feats[k] + 0.35 * embedding[(ch * 4 + k) % len(embedding)])
            # SiLU activation
            silu = acc / (1.0 + math.exp(-acc))
            scales.append(1.0 + 0.06 * silu)
            gates.append(0.08 * sigma * math.tanh(silu))
        return scales, gates

    def _fused_cfg_coefficients(
        self,
        sigma: float,
        cond_pos: NanoPromptConditioning,
        cond_neg: NanoPromptConditioning | None = None,
        eff_cfg: float = 1.0,
    ) -> tuple[list[float], list[float], list[float], list[float] | None]:
        """
        Fold positive and optional negative AdaLN scales/gates into per-channel
        effective linear coefficients so CFG requires a single Laplacian pass.
        """
        inv_sigma = 1.0 / max(1e-4, float(sigma))
        scales_pos, gates_pos = self._timestep_adaln(sigma, cond_pos.embedding)

        if cond_neg is not None and eff_cfg > 1.001:
            scales_neg, gates_neg = self._timestep_adaln(sigma, cond_neg.embedding)
            w_pos = float(eff_cfg)
            w_neg = 1.0 - w_pos
            x_coeffs = [
                inv_sigma * (w_pos * s_pos + w_neg * s_neg)
                for s_pos, s_neg in zip(scales_pos, scales_neg, strict=True)
            ]
            gate_coeffs = [
                w_pos * g_pos + w_neg * g_neg
                for g_pos, g_neg in zip(gates_pos, gates_neg, strict=True)
            ]
            pos_prior_coeffs = [-inv_sigma * w_pos * s_pos for s_pos in scales_pos]
            neg_prior_coeffs: list[float] | None = [-inv_sigma * w_neg * s_neg for s_neg in scales_neg]
            return x_coeffs, gate_coeffs, pos_prior_coeffs, neg_prior_coeffs

        x_coeffs = [inv_sigma * s_pos for s_pos in scales_pos]
        pos_prior_coeffs = [-inv_sigma * s_pos for s_pos in scales_pos]
        return x_coeffs, gates_pos, pos_prior_coeffs, None

    def _spatial_laplacian_planes(
        self,
        x_planes: Image.Image | list[Image.Image],
        padded_scratch: Image.Image | tuple[Image.Image, Image.Image, Image.Image] | None = None,
        *,
        channels: int | None = None,
    ) -> Image.Image | list[Image.Image]:
        """
        Compute the replicate-border-padded 5-point spatial Laplacian
        `x - (left + right + up + down + 4*x) / 8 = 0.5*x - 0.125*(left + right + up + down)`
        using Pillow 'F'-mode C operations.

        Accepts either a single stacked `(lat_w, C * lat_h)` `'F'` channel strip
        (fast path: one `_eval_image_math` call with seam-replicated vertical borders)
        or a legacy list of `C` per-channel `'F'` plane images.
        """
        if isinstance(x_planes, Image.Image):
            x_strip = x_planes
            lat_w, strip_h = x_strip.size
            num_channels = self.latent_channels if channels is None else int(channels)
            lat_h = strip_h // num_channels

            h_padded: Image.Image | None = None
            up_scratch: Image.Image | None = None
            down_scratch: Image.Image | None = None
            if isinstance(padded_scratch, tuple) and len(padded_scratch) == 3:
                h_padded, up_scratch, down_scratch = padded_scratch
            elif isinstance(padded_scratch, Image.Image):
                h_padded = padded_scratch

            if h_padded is None or h_padded.size != (lat_w + 2, strip_h) or h_padded.mode != "F":
                h_padded = Image.new("F", (lat_w + 2, strip_h))

            # Horizontal replicate padding in bulk across all channels
            h_padded.paste(x_strip, (1, 0))
            h_padded.paste(x_strip.crop((0, 0, 1, strip_h)), (0, 0))
            h_padded.paste(x_strip.crop((lat_w - 1, 0, lat_w, strip_h)), (lat_w + 1, 0))
            left = h_padded.crop((0, 0, lat_w, strip_h))
            right = h_padded.crop((2, 0, lat_w + 2, strip_h))

            # Vertical replicate shifts with per-channel seam replication (zero cross-channel bleed)
            if lat_h <= 1:
                up = x_strip
                down = x_strip
            else:
                if up_scratch is None or up_scratch.size != (lat_w, strip_h) or up_scratch.mode != "F":
                    up = Image.new("F", (lat_w, strip_h))
                else:
                    up = up_scratch
                if down_scratch is None or down_scratch.size != (lat_w, strip_h) or down_scratch.mode != "F":
                    down = Image.new("F", (lat_w, strip_h))
                else:
                    down = down_scratch

                up.paste(x_strip.crop((0, 0, lat_w, strip_h - 1)), (0, 1))
                down.paste(x_strip.crop((0, 1, lat_w, strip_h)), (0, 0))
                for ch in range(num_channels):
                    y0 = ch * lat_h
                    y_last = y0 + lat_h - 1
                    up.paste(x_strip.crop((0, y0, lat_w, y0 + 1)), (0, y0))
                    down.paste(x_strip.crop((0, y_last, lat_w, y_last + 1)), (0, y_last))

            return _eval_image_math(
                lambda a: 0.5 * a["x"] - 0.125 * (a["l"] + a["r"] + a["u"] + a["d"]),
                "0.5 * x - 0.125 * (l + r + u + d)",
                x=x_strip,
                l=left,
                r=right,
                u=up,
                d=down,
            )

        if not x_planes:
            return []
        lat_w, lat_h = x_planes[0].size
        padded = padded_scratch if isinstance(padded_scratch, Image.Image) else None
        if padded is None or padded.size != (lat_w + 2, lat_h + 2) or padded.mode != "F":
            padded = Image.new("F", (lat_w + 2, lat_h + 2))

        lap_planes: list[Image.Image] = []
        for plane in x_planes:
            padded.paste(plane, (1, 1))
            padded.paste(plane.crop((0, 0, lat_w, 1)), (1, 0))
            padded.paste(plane.crop((0, lat_h - 1, lat_w, lat_h)), (1, lat_h + 1))
            padded.paste(plane.crop((0, 0, 1, lat_h)), (0, 1))
            padded.paste(plane.crop((lat_w - 1, 0, lat_w, lat_h)), (lat_w + 1, 1))

            left = padded.crop((0, 1, lat_w, lat_h + 1))
            right = padded.crop((2, 1, lat_w + 2, lat_h + 1))
            up = padded.crop((1, 0, lat_w + 1, lat_h))
            down = padded.crop((1, 2, lat_w + 1, lat_h + 2))

            lap_planes.append(
                _eval_image_math(
                    lambda a: 0.5 * a["x"] - 0.125 * (a["l"] + a["r"] + a["u"] + a["d"]),
                    "0.5 * x - 0.125 * (l + r + u + d)",
                    x=plane,
                    l=left,
                    r=right,
                    u=up,
                    d=down,
                )
            )
        return lap_planes

    def predict_velocity_planes(
        self,
        x_planes: Image.Image | list[Image.Image],
        sigma: float,
        prior_pos_planes: Image.Image | list[Image.Image],
        cond_pos: NanoPromptConditioning,
        *,
        prior_neg_planes: Image.Image | list[Image.Image] | None = None,
        cond_neg: NanoPromptConditioning | None = None,
        eff_cfg: float = 1.0,
        padded_scratch: Image.Image | tuple[Image.Image, Image.Image, Image.Image] | None = None,
        channels: int | None = None,
    ) -> Image.Image | list[Image.Image]:
        """
        Predict rectified-flow velocity directly on Pillow 'F'-mode channel strips
        or legacy plane lists, fusing positive and negative CFG passes into a
        single spatial Laplacian.
        """
        use_cfg = cond_neg is not None and prior_neg_planes is not None and eff_cfg > 1.001
        x_coeffs, gate_coeffs, pos_prior_coeffs, neg_prior_coeffs = self._fused_cfg_coefficients(
            sigma,
            cond_pos,
            cond_neg if use_cfg else None,
            eff_cfg if use_cfg else 1.0,
        )

        if isinstance(x_planes, Image.Image):
            num_channels = self.latent_channels if channels is None else int(channels)
            lat_w, strip_h = x_planes.size
            lat_h = strip_h // num_channels
            lap_strip = self._spatial_laplacian_planes(
                x_planes,
                padded_scratch=padded_scratch,
                channels=num_channels,
            )
            cx_strip = _coeffs_to_f_strip(x_coeffs[:num_channels], lat_w, lat_h)
            cg_strip = _coeffs_to_f_strip(gate_coeffs[:num_channels], lat_w, lat_h)
            cp_strip = _coeffs_to_f_strip(pos_prior_coeffs[:num_channels], lat_w, lat_h)
            if use_cfg and prior_neg_planes is not None and neg_prior_coeffs is not None:
                cm_strip = _coeffs_to_f_strip(neg_prior_coeffs[:num_channels], lat_w, lat_h)
                return _eval_image_math(
                    lambda a: (
                        a["cx"] * a["x"]
                        + a["cg"] * a["lap"]
                        + a["cp"] * a["pp"]
                        + a["cm"] * a["pn"]
                    ),
                    "cx * x + cg * lap + cp * pp + cm * pn",
                    x=x_planes,
                    lap=lap_strip,
                    pp=prior_pos_planes,
                    pn=prior_neg_planes,
                    cx=cx_strip,
                    cg=cg_strip,
                    cp=cp_strip,
                    cm=cm_strip,
                )
            return _eval_image_math(
                lambda a: a["cx"] * a["x"] + a["cg"] * a["lap"] + a["cp"] * a["pp"],
                "cx * x + cg * lap + cp * pp",
                x=x_planes,
                lap=lap_strip,
                pp=prior_pos_planes,
                cx=cx_strip,
                cg=cg_strip,
                cp=cp_strip,
            )

        lap_planes = self._spatial_laplacian_planes(x_planes, padded_scratch=padded_scratch)
        assert isinstance(lap_planes, list)
        assert isinstance(prior_pos_planes, list)

        vel_planes: list[Image.Image] = []
        if use_cfg and isinstance(prior_neg_planes, list) and neg_prior_coeffs is not None:
            for ch in range(len(x_planes)):
                vel_planes.append(
                    _eval_image_math(
                        lambda a: (
                            a["cx"] * a["x"]
                            + a["cg"] * a["lap"]
                            + a["cp"] * a["pp"]
                            + a["cm"] * a["pn"]
                        ),
                        "cx * x + cg * lap + cp * pp + cm * pn",
                        x=x_planes[ch],
                        lap=lap_planes[ch],
                        pp=prior_pos_planes[ch],
                        pn=prior_neg_planes[ch],
                        cx=x_coeffs[ch],
                        cg=gate_coeffs[ch],
                        cp=pos_prior_coeffs[ch],
                        cm=neg_prior_coeffs[ch],
                    )
                )
        else:
            for ch in range(len(x_planes)):
                vel_planes.append(
                    _eval_image_math(
                        lambda a: a["cx"] * a["x"] + a["cg"] * a["lap"] + a["cp"] * a["pp"],
                        "cx * x + cg * lap + cp * pp",
                        x=x_planes[ch],
                        lap=lap_planes[ch],
                        pp=prior_pos_planes[ch],
                        cx=x_coeffs[ch],
                        cg=gate_coeffs[ch],
                        cp=pos_prior_coeffs[ch],
                    )
                )
        return vel_planes

    def predict_velocity(
        self,
        latent_x: NanoTensor,
        sigma: float,
        prior_x0: NanoTensor,
        cond: NanoPromptConditioning,
    ) -> NanoTensor:
        """
        Predict rectified-flow velocity v = dx/dsigma at noise level `sigma`.
        Combines exact flow direction (x_t - x0) / sigma with an AdaLN-gated
        spatial-channel smoothing residual so each step genuinely denoises.
        """
        x_strip = _tensor_to_f_strip(latent_x)
        prior_strip = _tensor_to_f_strip(prior_x0)
        vel_strip = self.predict_velocity_planes(
            x_strip,
            sigma,
            prior_strip,
            cond,
            channels=latent_x.shape[1],
        )
        assert isinstance(vel_strip, Image.Image)
        return NanoTensor(latent_x.shape, _f_strip_to_tensor_data(vel_strip))


# ---------------------------------------------------------------------------
# End-to-End Pipeline & Fidelity Post-Processing
# ---------------------------------------------------------------------------


