"""Tier 1: Sub-MB zero-weight pure-NumPy/pure-Python + Pillow CPU latent decoder."""
from __future__ import annotations

import array
import math
from typing import Any

try:
    import numpy as np
except ImportError:  # pragma: no cover - numpy-free sandbox fallback
    np = None  # type: ignore[assignment]

from PIL import Image, ImageFilter, ImageMath

from .buffers import (
    _compute_target_size,
    _normalize_family_name,
    _to_numpy_f32,
    _to_pure_f32,
)
from .specs import _FAMILY_SPECS


def _imagemath_available() -> bool:
    """Return True if Pillow ImageMath supports lambda_eval (10.3+) or eval (10.0-10.2)."""
    return hasattr(ImageMath, "lambda_eval") or hasattr(ImageMath, "eval")


def _im_sum4(
    s0: Image.Image,
    s1: Image.Image,
    s2: Image.Image,
    s3: Image.Image,
) -> Image.Image:
    lambda_eval = getattr(ImageMath, "lambda_eval", None)
    if lambda_eval is not None:
        return lambda_eval(
            lambda a: a["s0"] + a["s1"] + a["s2"] + a["s3"],
            s0=s0,
            s1=s1,
            s2=s2,
            s3=s3,
        )
    return ImageMath.eval(  # type: ignore[attr-defined]
        "s0 + s1 + s2 + s3",
        s0=s0,
        s1=s1,
        s2=s2,
        s3=s3,
    )


def _im_lincomb4_bias(
    p0: Image.Image,
    p1: Image.Image,
    p2: Image.Image,
    p3: Image.Image,
    w0: float,
    w1: float,
    w2: float,
    w3: float,
    bias: float,
) -> Image.Image:
    s0 = p0.point(lambda x: x * w0 + bias)
    s1 = p1.point(lambda x: x * w1)
    s2 = p2.point(lambda x: x * w2)
    s3 = p3.point(lambda x: x * w3)
    return _im_sum4(s0, s1, s2, s3)


def _im_lincomb4_acc(
    acc: Image.Image,
    p0: Image.Image,
    p1: Image.Image,
    p2: Image.Image,
    p3: Image.Image,
    w0: float,
    w1: float,
    w2: float,
    w3: float,
) -> Image.Image:
    s0 = p0.point(lambda x: x * w0)
    s1 = p1.point(lambda x: x * w1)
    s2 = p2.point(lambda x: x * w2)
    s3 = p3.point(lambda x: x * w3)
    lambda_eval = getattr(ImageMath, "lambda_eval", None)
    if lambda_eval is not None:
        return lambda_eval(
            lambda a: a["acc"] + a["s0"] + a["s1"] + a["s2"] + a["s3"],
            acc=acc,
            s0=s0,
            s1=s1,
            s2=s2,
            s3=s3,
        )
    return ImageMath.eval(  # type: ignore[attr-defined]
        "acc + s0 + s1 + s2 + s3",
        acc=acc,
        s0=s0,
        s1=s1,
        s2=s2,
        s3=s3,
    )


def _im_lincomb1_acc(acc: Image.Image, p0: Image.Image, w0: float) -> Image.Image:
    s0 = p0.point(lambda x: x * w0)
    lambda_eval = getattr(ImageMath, "lambda_eval", None)
    if lambda_eval is not None:
        return lambda_eval(lambda a: a["acc"] + a["s0"], acc=acc, s0=s0)
    return ImageMath.eval("acc + s0", acc=acc, s0=s0)  # type: ignore[attr-defined]


def _im_blend2(
    p1: Image.Image,
    p2: Image.Image,
    w1: float,
    w2: float,
) -> Image.Image:
    s1 = p1.point(lambda x: x * w1)
    s2 = p2.point(lambda x: x * w2)
    lambda_eval = getattr(ImageMath, "lambda_eval", None)
    if lambda_eval is not None:
        return lambda_eval(lambda a: a["s1"] + a["s2"], s1=s1, s2=s2)
    return ImageMath.eval("s1 + s2", s1=s1, s2=s2)  # type: ignore[attr-defined]


def _im_blend4(
    p0: Image.Image,
    p1: Image.Image,
    p2: Image.Image,
    p3: Image.Image,
    w0: float,
    w1: float,
    w2: float,
    w3: float,
) -> Image.Image:
    s0 = p0.point(lambda x: x * w0)
    s1 = p1.point(lambda x: x * w1)
    s2 = p2.point(lambda x: x * w2)
    s3 = p3.point(lambda x: x * w3)
    return _im_sum4(s0, s1, s2, s3)


class MicroCPUColorDecoder:
    """
    Extremely small, zero-weight, pure-NumPy + Pillow CPU decoder for native
    Cosmos/Wan 2.1 (16-ch) and Wan 2.2 (48-ch) latents.

    Memory footprint: < 4 KB static calibrated projection parameters.
    Zero PyTorch dependency; runs in milliseconds on any CPU.
    """

    def __init__(
        self,
        family: str = "auto",
        *,
        enhance: bool = True,
        sharpen_percent: int = 60,
        soft_knee: float = 0.85,
    ) -> None:
        self.family = _normalize_family_name(family)
        self.enhance = bool(enhance)
        self.sharpen_percent = max(0, int(sharpen_percent))
        self.soft_knee = float(max(0.5, min(0.99, soft_knee)))

    @staticmethod
    def resident_bytes() -> int:
        total = 0
        for spec in _FAMILY_SPECS.values():
            total += int(spec["resident_bytes"])
        return total

    def _resolve_spec(self, channels: int) -> tuple[str, dict[str, Any]]:
        if self.family != "auto":
            spec = _FAMILY_SPECS[self.family]
            if channels != spec["channels"]:
                raise ValueError(
                    f"MicroCPUColorDecoder(family={self.family!r}) expects {spec['channels']} channels, got {channels}"
                )
            return self.family, spec
        if channels == 16:
            return "wan21", _FAMILY_SPECS["wan21"]
        if channels == 48:
            return "wan22", _FAMILY_SPECS["wan22"]
        raise ValueError(
            f"Unsupported native latent channel count: {channels} (expected 16 for Cosmos/Wan 2.1 or 48 for Wan 2.2)"
        )

    def _project_hwc(
        self,
        arr_hwc: np.ndarray,
        spec: dict[str, Any],
        *,
        normalized: bool,
        enhance: bool,
    ) -> np.ndarray:
        """Project (..., C) latent float32 to (..., 3) RGB float32 in [-1, 1]."""
        x = arr_hwc
        if not normalized:
            x = (x - spec["mean"]) / spec["std"]
        rgb = np.matmul(x, spec["mat"]) + spec["bias"]
        if enhance:
            # Smooth shoulder compression above soft_knee preserves exact midtone calibration
            # while avoiding harsh hard-clipped highlights/shadows without a nonlinear VAE.
            knee = self.soft_knee
            headroom = 1.0 - knee
            mag = np.abs(rgb)
            over = mag > knee
            if np.any(over):
                rgb = np.where(
                    over,
                    np.sign(rgb) * (knee + headroom * np.tanh((mag - knee) / headroom)),
                    rgb,
                )
        return rgb

    @staticmethod
    def _rgb_float_to_u8(rgb: np.ndarray) -> np.ndarray:
        return np.clip(np.rint((rgb + 1.0) * 127.5), 0.0, 255.0).astype(np.uint8)

    def _upscale_pil_image(
        self,
        im: Image.Image,
        target_w: int,
        target_h: int,
        *,
        enhance: bool,
        post_sharpen: bool = True,
    ) -> Image.Image:
        w0, h0 = im.size
        if w0 != target_w or h0 != target_h:
            resample = Image.Resampling.BICUBIC if enhance else Image.Resampling.BILINEAR
            im = im.resize((target_w, target_h), resample)
            if enhance and post_sharpen and self.sharpen_percent > 0 and (target_w > w0 or target_h > h0):
                im = im.filter(
                    ImageFilter.UnsharpMask(radius=1.2, percent=self.sharpen_percent, threshold=3)
                )
        return im

    def _upscale_pil(
        self,
        u8_hwc: Any,
        target_w: int,
        target_h: int,
        *,
        enhance: bool,
        post_sharpen: bool = True,
    ) -> Image.Image:
        im = Image.fromarray(np.ascontiguousarray(u8_hwc))
        return self._upscale_pil_image(im, target_w, target_h, enhance=enhance, post_sharpen=post_sharpen)

    def _project_chw_slice_pure(
        self,
        flat_data: array.array,
        base_offset: int,
        channels: int,
        plane_size: int,
        spec: dict[str, Any],
        *,
        normalized: bool,
        enhance: bool,
    ) -> list[float]:
        """Project one (C, H*W) float32 slice to flat RGB floats in [-1, 1] without NumPy."""
        mat_r = spec["mat_r"]
        mat_g = spec["mat_g"]
        mat_b = spec["mat_b"]
        bias_r, bias_g, bias_b = spec["bias_py"]
        mean_vals = spec["mean_py"]
        inv_std_vals = spec["inv_std_py"]

        rgb_r = [bias_r] * plane_size
        rgb_g = [bias_g] * plane_size
        rgb_b = [bias_b] * plane_size

        for ch in range(channels):
            mr = mat_r[ch]
            mg = mat_g[ch]
            mb = mat_b[ch]
            ch_start = base_offset + ch * plane_size
            plane = flat_data[ch_start : ch_start + plane_size]
            if normalized:
                for idx, val in enumerate(plane):
                    rgb_r[idx] += val * mr
                    rgb_g[idx] += val * mg
                    rgb_b[idx] += val * mb
            else:
                mu = mean_vals[ch]
                inv_s = inv_std_vals[ch]
                for idx, raw_val in enumerate(plane):
                    val = (raw_val - mu) * inv_s
                    rgb_r[idx] += val * mr
                    rgb_g[idx] += val * mg
                    rgb_b[idx] += val * mb

        out_rgb = [0.0] * (plane_size * 3)
        knee = self.soft_knee
        headroom = 1.0 - knee
        inv_headroom = 1.0 / headroom
        tanh_fn = math.tanh

        for idx in range(plane_size):
            r_val = rgb_r[idx]
            g_val = rgb_g[idx]
            b_val = rgb_b[idx]
            if enhance:
                if r_val > knee:
                    r_val = knee + headroom * tanh_fn((r_val - knee) * inv_headroom)
                elif r_val < -knee:
                    r_val = -(knee + headroom * tanh_fn((-r_val - knee) * inv_headroom))
                if g_val > knee:
                    g_val = knee + headroom * tanh_fn((g_val - knee) * inv_headroom)
                elif g_val < -knee:
                    g_val = -(knee + headroom * tanh_fn((-g_val - knee) * inv_headroom))
                if b_val > knee:
                    b_val = knee + headroom * tanh_fn((b_val - knee) * inv_headroom)
                elif b_val < -knee:
                    b_val = -(knee + headroom * tanh_fn((-b_val - knee) * inv_headroom))
            out_idx = idx * 3
            out_rgb[out_idx] = r_val
            out_rgb[out_idx + 1] = g_val
            out_rgb[out_idx + 2] = b_val
        return out_rgb

    @staticmethod
    def _rgb_flat_to_bytes(rgb_flat: list[float]) -> bytes:
        buf = bytearray(len(rgb_flat))
        for idx, val in enumerate(rgb_flat):
            scaled = round((val + 1.0) * 127.5)
            if scaled < 0:
                buf[idx] = 0
            elif scaled > 255:
                buf[idx] = 255
            else:
                buf[idx] = scaled
        return bytes(buf)

    @staticmethod
    def _prepare_pure_projection_weights(
        spec: dict[str, Any],
        channels: int,
        *,
        normalized: bool,
    ) -> tuple[tuple[float, ...], tuple[float, ...], tuple[float, ...], float, float, float]:
        """Compute effective per-channel weights and biases, folding mean/inv_std when normalized=False."""
        mat_r = spec["mat_r"]
        mat_g = spec["mat_g"]
        mat_b = spec["mat_b"]
        bias_r, bias_g, bias_b = spec["bias_py"]
        if normalized:
            return mat_r, mat_g, mat_b, bias_r, bias_g, bias_b

        mean_vals = spec["mean_py"]
        inv_std_vals = spec["inv_std_py"]
        eff_r = tuple(inv_std_vals[ch] * mat_r[ch] for ch in range(channels))
        eff_g = tuple(inv_std_vals[ch] * mat_g[ch] for ch in range(channels))
        eff_b = tuple(inv_std_vals[ch] * mat_b[ch] for ch in range(channels))
        adj_bias_r = bias_r - sum(mean_vals[ch] * eff_r[ch] for ch in range(channels))
        adj_bias_g = bias_g - sum(mean_vals[ch] * eff_g[ch] for ch in range(channels))
        adj_bias_b = bias_b - sum(mean_vals[ch] * eff_b[ch] for ch in range(channels))
        return eff_r, eff_g, eff_b, adj_bias_r, adj_bias_g, adj_bias_b

    def _apply_soft_knee_plane(self, plane: Image.Image) -> Image.Image:
        """Apply smooth tanh shoulder compression only when a float32 plane exceeds [-soft_knee, soft_knee]."""
        lo, hi = plane.getextrema()
        knee = self.soft_knee
        if lo >= -knee and hi <= knee:
            return plane
        headroom = 1.0 - knee
        inv_headroom = 1.0 / headroom
        tanh_fn = math.tanh
        buf = array.array("f")
        buf.frombytes(plane.tobytes())
        for idx, val in enumerate(buf):
            if val > knee:
                buf[idx] = knee + headroom * tanh_fn((val - knee) * inv_headroom)
            elif val < -knee:
                buf[idx] = -(knee + headroom * tanh_fn((-val - knee) * inv_headroom))
        return Image.frombytes("F", plane.size, buf.tobytes())

    def _project_chw_planes_f32(
        self,
        byte_view: memoryview,
        base_offset: int,
        ch_stride: int,
        channels: int,
        w: int,
        h: int,
        eff_r: tuple[float, ...],
        eff_g: tuple[float, ...],
        eff_b: tuple[float, ...],
        bias_r: float,
        bias_g: float,
        bias_b: float,
        *,
        enhance: bool,
    ) -> tuple[Image.Image, Image.Image, Image.Image]:
        """Project one (C, H, W) float32 slice directly to three Pillow 'F' RGB planes via ImageMath."""
        size = (w, h)
        plane_bytes = w * h * 4
        frombuffer = Image.frombuffer

        r_im: Image.Image | None = None
        g_im: Image.Image | None = None
        b_im: Image.Image | None = None

        ch = 0
        while ch + 4 <= channels:
            o0 = (base_offset + ch * ch_stride) * 4
            o1 = (base_offset + (ch + 1) * ch_stride) * 4
            o2 = (base_offset + (ch + 2) * ch_stride) * 4
            o3 = (base_offset + (ch + 3) * ch_stride) * 4
            p0 = frombuffer("F", size, byte_view[o0 : o0 + plane_bytes], "raw", "F", 0, 1)
            p1 = frombuffer("F", size, byte_view[o1 : o1 + plane_bytes], "raw", "F", 0, 1)
            p2 = frombuffer("F", size, byte_view[o2 : o2 + plane_bytes], "raw", "F", 0, 1)
            p3 = frombuffer("F", size, byte_view[o3 : o3 + plane_bytes], "raw", "F", 0, 1)
            if r_im is None:
                r_im = _im_lincomb4_bias(p0, p1, p2, p3, eff_r[ch], eff_r[ch + 1], eff_r[ch + 2], eff_r[ch + 3], bias_r)
                g_im = _im_lincomb4_bias(p0, p1, p2, p3, eff_g[ch], eff_g[ch + 1], eff_g[ch + 2], eff_g[ch + 3], bias_g)
                b_im = _im_lincomb4_bias(p0, p1, p2, p3, eff_b[ch], eff_b[ch + 1], eff_b[ch + 2], eff_b[ch + 3], bias_b)
            else:
                assert g_im is not None and b_im is not None
                r_im = _im_lincomb4_acc(r_im, p0, p1, p2, p3, eff_r[ch], eff_r[ch + 1], eff_r[ch + 2], eff_r[ch + 3])
                g_im = _im_lincomb4_acc(g_im, p0, p1, p2, p3, eff_g[ch], eff_g[ch + 1], eff_g[ch + 2], eff_g[ch + 3])
                b_im = _im_lincomb4_acc(b_im, p0, p1, p2, p3, eff_b[ch], eff_b[ch + 1], eff_b[ch + 2], eff_b[ch + 3])
            ch += 4

        if r_im is None:
            r_im = Image.new("F", size, bias_r)
            g_im = Image.new("F", size, bias_g)
            b_im = Image.new("F", size, bias_b)

        assert g_im is not None and b_im is not None
        while ch < channels:
            o0 = (base_offset + ch * ch_stride) * 4
            p0 = frombuffer("F", size, byte_view[o0 : o0 + plane_bytes], "raw", "F", 0, 1)
            r_im = _im_lincomb1_acc(r_im, p0, eff_r[ch])
            g_im = _im_lincomb1_acc(g_im, p0, eff_g[ch])
            b_im = _im_lincomb1_acc(b_im, p0, eff_b[ch])
            ch += 1

        if enhance:
            r_im = self._apply_soft_knee_plane(r_im)
            g_im = self._apply_soft_knee_plane(g_im)
            b_im = self._apply_soft_knee_plane(b_im)
        return r_im, g_im, b_im

    @staticmethod
    def _rgb_planes_to_pil(
        r_im: Image.Image,
        g_im: Image.Image,
        b_im: Image.Image,
    ) -> Image.Image:
        """Quantize three [-1, 1] Pillow 'F' planes to an RGB uint8 PIL.Image in C."""
        r_l = r_im.point(lambda x: x * 127.5 + 128.0).convert("L")
        g_l = g_im.point(lambda x: x * 127.5 + 128.0).convert("L")
        b_l = b_im.point(lambda x: x * 127.5 + 128.0).convert("L")
        return Image.merge("RGB", (r_l, g_l, b_l))

    def _decode_image_pils_pure(
        self,
        latents: Any,
        width: int | None,
        height: int | None,
        *,
        normalized: bool,
        enhance: bool | None,
        max_side: int | None,
    ) -> list[Image.Image]:
        shape, flat_data = _to_pure_f32(latents)
        ndim = len(shape)
        if ndim == 3:
            b, c, h, w = 1, shape[0], shape[1], shape[2]
            t_dim = 1
        elif ndim == 4:
            b, c, h, w = shape
            t_dim = 1
        elif ndim == 5:
            b, c, t_dim, h, w = shape
        else:
            raise ValueError(f"Expected 3D/4D/5D latent tensor, got shape {shape}")

        _, spec = self._resolve_spec(c)
        use_enh = self.enhance if enhance is None else bool(enhance)
        tw, th = _compute_target_size(h, w, spec["spatial_scale"], width, height, max_side)
        plane_size = h * w
        ch_stride = t_dim * plane_size
        batch_stride = c * ch_stride
        pils: list[Image.Image] = []

        if _imagemath_available():
            eff_r, eff_g, eff_b, bias_r, bias_g, bias_b = self._prepare_pure_projection_weights(
                spec, c, normalized=normalized
            )
            byte_view = memoryview(flat_data).cast("B")
            for bi in range(b):
                r_im, g_im, b_im = self._project_chw_planes_f32(
                    byte_view,
                    bi * batch_stride,
                    ch_stride,
                    c,
                    w,
                    h,
                    eff_r,
                    eff_g,
                    eff_b,
                    bias_r,
                    bias_g,
                    bias_b,
                    enhance=use_enh,
                )
                im = self._rgb_planes_to_pil(r_im, g_im, b_im)
                pils.append(self._upscale_pil_image(im, tw, th, enhance=use_enh))
            return pils

        for bi in range(b):
            if t_dim == 1:
                base_offset = bi * c * plane_size
                rgb_flat = self._project_chw_slice_pure(
                    flat_data, base_offset, c, plane_size, spec, normalized=normalized, enhance=use_enh
                )
            else:
                # Extract t=0 slice from (B, C, T, H, W)
                t0_buf = array.array("f")
                for ch in range(c):
                    start = bi * batch_stride + ch * ch_stride
                    t0_buf.extend(flat_data[start : start + plane_size])
                rgb_flat = self._project_chw_slice_pure(
                    t0_buf, 0, c, plane_size, spec, normalized=normalized, enhance=use_enh
                )
            rgb_bytes = self._rgb_flat_to_bytes(rgb_flat)
            im = Image.frombytes("RGB", (w, h), rgb_bytes)
            pils.append(self._upscale_pil_image(im, tw, th, enhance=use_enh))
        return pils

    @staticmethod
    def _sharpen_latent_rgb_3d(rgb_thwc: np.ndarray, amount: float = 0.25) -> np.ndarray:
        """Ultra-fast 3x3 spatial unsharp mask in tiny (T, H_lat, W_lat, 3) space (< 1 ms for 25 frames)."""
        if amount <= 0.0 or rgb_thwc.shape[1] < 3 or rgb_thwc.shape[2] < 3:
            return rgb_thwc
        p = np.pad(rgb_thwc, ((0, 0), (1, 1), (1, 1), (0, 0)), mode="edge")
        blur = (
            p[:, :-2, 1:-1] + p[:, 2:, 1:-1] + p[:, 1:-1, :-2] + p[:, 1:-1, 2:] + 4.0 * rgb_thwc
        ) * 0.125
        return rgb_thwc + amount * (rgb_thwc - blur)

    @staticmethod
    def _temporal_interpolate_rgb(
        rgb_thwc: np.ndarray,
        target_frames: int,
        *,
        cubic: bool = True,
    ) -> np.ndarray:
        """
        Temporally expand (T_lat, H, W, 3) float32 -> (target_frames, H, W, 3) float32
        in tiny latent-RGB space before spatial upsampling.
        """
        t_in = rgb_thwc.shape[0]
        if t_in <= 1 or target_frames <= 1 or target_frames == t_in:
            return rgb_thwc

        pos = np.linspace(0.0, float(t_in - 1), int(target_frames), dtype=np.float32)
        i1 = np.floor(pos).astype(np.int32)
        i1 = np.clip(i1, 0, t_in - 1)
        frac = (pos - i1)[:, None, None, None]

        if not cubic or t_in < 4:
            i2 = np.minimum(i1 + 1, t_in - 1)
            return rgb_thwc[i1] * (1.0 - frac) + rgb_thwc[i2] * frac

        # Catmull-Rom cubic spline (C1 continuous, zero ringing overshoot after clamp)
        i0 = np.maximum(i1 - 1, 0)
        i2 = np.minimum(i1 + 1, t_in - 1)
        i3 = np.minimum(i1 + 2, t_in - 1)
        t = frac
        t2 = t * t
        t3 = t2 * t
        p0, p1, p2, p3 = rgb_thwc[i0], rgb_thwc[i1], rgb_thwc[i2], rgb_thwc[i3]
        out = 0.5 * (
            (2.0 * p1)
            + (-p0 + p2) * t
            + (2.0 * p0 - 5.0 * p1 + 4.0 * p2 - p3) * t2
            + (-p0 + 3.0 * p1 - 3.0 * p2 + p3) * t3
        )
        return out

    def decode_image_pils(
        self,
        latents: Any,
        width: int | None = None,
        height: int | None = None,
        *,
        normalized: bool = True,
        enhance: bool | None = None,
        max_side: int | None = None,
    ) -> list[Image.Image]:
        """Decode (C,H,W), (B,C,H,W), or (B,C,T,H,W) latent -> list[PIL.Image]."""
        if np is None:
            return self._decode_image_pils_pure(
                latents,
                width,
                height,
                normalized=normalized,
                enhance=enhance,
                max_side=max_side,
            )
        arr = _to_numpy_f32(latents)
        if arr.ndim == 3:
            arr = arr[None, ...]
        elif arr.ndim == 5:
            arr = arr[:, :, 0]
        elif arr.ndim != 4:
            raise ValueError(f"Expected 3D/4D/5D latent tensor, got shape {tuple(arr.shape)}")

        b, c, h, w = arr.shape
        _, spec = self._resolve_spec(c)
        use_enh = self.enhance if enhance is None else bool(enhance)
        tw, th = _compute_target_size(h, w, spec["spatial_scale"], width, height, max_side)

        pils: list[Image.Image] = []
        for bi in range(b):
            hwc = np.transpose(arr[bi], (1, 2, 0))
            rgb = self._project_hwc(hwc, spec, normalized=normalized, enhance=use_enh)
            u8 = self._rgb_float_to_u8(rgb)
            pils.append(self._upscale_pil(u8, tw, th, enhance=use_enh))
        return pils

    def decode_image_u8(
        self,
        latents: Any,
        width: int | None = None,
        height: int | None = None,
        *,
        normalized: bool = True,
        enhance: bool | None = None,
        max_side: int | None = None,
    ) -> Any:
        """Decode image latent -> contiguous (B, H, W, 3) uint8 numpy array."""
        if np is None:
            raise ImportError("decode_image_u8 requires numpy; use decode_image_pils() in numpy-free environments.")
        pils = self.decode_image_pils(
            latents,
            width=width,
            height=height,
            normalized=normalized,
            enhance=enhance,
            max_side=max_side,
        )
        return np.stack([np.asarray(im, dtype=np.uint8) for im in pils], axis=0)

    def _decode_video_pils_pure(
        self,
        latents_5d: Any,
        width: int | None,
        height: int | None,
        *,
        target_frames: int | None,
        temporal_expand: bool,
        normalized: bool,
        enhance: bool | None,
        max_side: int | None,
    ) -> list[list[Image.Image]]:
        shape, flat_data = _to_pure_f32(latents_5d)
        if len(shape) == 4:
            b, c, h, w = shape
            t_lat = 1
        elif len(shape) == 5:
            b, c, t_lat, h, w = shape
        else:
            raise ValueError(f"Expected 4D or 5D video latent, got shape {shape}")

        _, spec = self._resolve_spec(c)
        use_enh = self.enhance if enhance is None else bool(enhance)
        tw, th = _compute_target_size(h, w, spec["spatial_scale"], width, height, max_side)
        if temporal_expand and t_lat > 1:
            out_t = (
                int(target_frames)
                if target_frames is not None and target_frames > 0
                else (spec["temporal_scale"] * (t_lat - 1) + 1)
            )
        else:
            out_t = t_lat

        plane_size = h * w
        ch_stride = t_lat * plane_size
        batch_stride = c * ch_stride
        videos: list[list[Image.Image]] = []

        if _imagemath_available():
            eff_r, eff_g, eff_b, bias_r, bias_g, bias_b = self._prepare_pure_projection_weights(
                spec, c, normalized=normalized
            )
            byte_view = memoryview(flat_data).cast("B")
            for bi in range(b):
                frame_planes: list[tuple[Image.Image, Image.Image, Image.Image]] = [
                    self._project_chw_planes_f32(
                        byte_view,
                        bi * batch_stride + ti * plane_size,
                        ch_stride,
                        c,
                        w,
                        h,
                        eff_r,
                        eff_g,
                        eff_b,
                        bias_r,
                        bias_g,
                        bias_b,
                        enhance=use_enh,
                    )
                    for ti in range(t_lat)
                ]

                if out_t != t_lat and t_lat > 1 and out_t > 1:
                    expanded_planes: list[tuple[Image.Image, Image.Image, Image.Image]] = []
                    step = float(t_lat - 1) / float(out_t - 1)
                    for oi in range(out_t):
                        pos = oi * step
                        i1 = min(t_lat - 1, int(math.floor(pos)))
                        frac = pos - i1
                        i2 = min(t_lat - 1, i1 + 1)
                        if frac == 0.0 or i1 == i2:
                            expanded_planes.append(frame_planes[i1])
                        elif not use_enh or t_lat < 4:
                            w1 = 1.0 - frac
                            f1 = frame_planes[i1]
                            f2 = frame_planes[i2]
                            expanded_planes.append(
                                (
                                    _im_blend2(f1[0], f2[0], w1, frac),
                                    _im_blend2(f1[1], f2[1], w1, frac),
                                    _im_blend2(f1[2], f2[2], w1, frac),
                                )
                            )
                        else:
                            i0 = max(0, i1 - 1)
                            i3 = min(t_lat - 1, i1 + 2)
                            t2 = frac * frac
                            t3 = t2 * frac
                            w0 = 0.5 * (-frac + 2.0 * t2 - t3)
                            w1 = 0.5 * (2.0 - 5.0 * t2 + 3.0 * t3)
                            w2 = 0.5 * (frac + 4.0 * t2 - 3.0 * t3)
                            w3 = 0.5 * (-t2 + t3)
                            p0, p1, p2, p3 = (
                                frame_planes[i0],
                                frame_planes[i1],
                                frame_planes[i2],
                                frame_planes[i3],
                            )
                            expanded_planes.append(
                                (
                                    _im_blend4(p0[0], p1[0], p2[0], p3[0], w0, w1, w2, w3),
                                    _im_blend4(p0[1], p1[1], p2[1], p3[1], w0, w1, w2, w3),
                                    _im_blend4(p0[2], p1[2], p2[2], p3[2], w0, w1, w2, w3),
                                )
                            )
                    frame_planes = expanded_planes

                frames: list[Image.Image] = []
                for r_im, g_im, b_im in frame_planes:
                    im = self._rgb_planes_to_pil(r_im, g_im, b_im)
                    frames.append(self._upscale_pil_image(im, tw, th, enhance=use_enh, post_sharpen=False))
                videos.append(frames)
            return videos

        for bi in range(b):
            frame_rgbs: list[list[float]] = []
            for ti in range(t_lat):
                frame_buf = array.array("f")
                for ch in range(c):
                    start = bi * batch_stride + ch * ch_stride + ti * plane_size
                    frame_buf.extend(flat_data[start : start + plane_size])
                frame_rgbs.append(
                    self._project_chw_slice_pure(
                        frame_buf, 0, c, plane_size, spec, normalized=normalized, enhance=use_enh
                    )
                )

            if out_t != t_lat and t_lat > 1 and out_t > 1:
                expanded: list[list[float]] = []
                num_vals = plane_size * 3
                step = float(t_lat - 1) / float(out_t - 1)
                for oi in range(out_t):
                    pos = oi * step
                    i1 = min(t_lat - 1, int(math.floor(pos)))
                    frac = pos - i1
                    i2 = min(t_lat - 1, i1 + 1)
                    if frac == 0.0 or i1 == i2:
                        expanded.append(frame_rgbs[i1])
                    elif not use_enh or t_lat < 4:
                        w1 = 1.0 - frac
                        f1 = frame_rgbs[i1]
                        f2 = frame_rgbs[i2]
                        expanded.append([f1[k] * w1 + f2[k] * frac for k in range(num_vals)])
                    else:
                        i0 = max(0, i1 - 1)
                        i3 = min(t_lat - 1, i1 + 2)
                        t2 = frac * frac
                        t3 = t2 * frac
                        w0 = 0.5 * (-frac + 2.0 * t2 - t3)
                        w1 = 0.5 * (2.0 - 5.0 * t2 + 3.0 * t3)
                        w2 = 0.5 * (frac + 4.0 * t2 - 3.0 * t3)
                        w3 = 0.5 * (-t2 + t3)
                        p0, p1, p2, p3 = frame_rgbs[i0], frame_rgbs[i1], frame_rgbs[i2], frame_rgbs[i3]
                        interp = [
                            p0[k] * w0 + p1[k] * w1 + p2[k] * w2 + p3[k] * w3
                            for k in range(num_vals)
                        ]
                        expanded.append(interp)
                frame_rgbs = expanded

            frames: list[Image.Image] = []
            for rgb_flat in frame_rgbs:
                rgb_bytes = self._rgb_flat_to_bytes(rgb_flat)
                im = Image.frombytes("RGB", (w, h), rgb_bytes)
                frames.append(self._upscale_pil_image(im, tw, th, enhance=use_enh, post_sharpen=False))
            videos.append(frames)
        return videos

    def decode_video_pils(
        self,
        latents_5d: Any,
        width: int | None = None,
        height: int | None = None,
        *,
        target_frames: int | None = None,
        temporal_expand: bool = True,
        normalized: bool = True,
        enhance: bool | None = None,
        max_side: int | None = None,
    ) -> list[list[Image.Image]]:
        """
        Decode (B, C, T_lat, H, W) video latent -> list[batch][frame] of PIL.Image.
        When `temporal_expand=True`, smoothly interpolates T_lat -> 4*(T_lat-1)+1
        (or `target_frames`) in tiny latent RGB space before per-frame upsampling.
        """
        if np is None:
            return self._decode_video_pils_pure(
                latents_5d,
                width,
                height,
                target_frames=target_frames,
                temporal_expand=temporal_expand,
                normalized=normalized,
                enhance=enhance,
                max_side=max_side,
            )
        arr = _to_numpy_f32(latents_5d)
        if arr.ndim == 4:
            # Treat (B, C, H, W) as T=1 video
            arr = arr[:, :, None, :, :]
        elif arr.ndim != 5:
            raise ValueError(f"Expected 4D or 5D video latent, got shape {tuple(arr.shape)}")

        b, c, t_lat, h, w = arr.shape
        _, spec = self._resolve_spec(c)
        use_enh = self.enhance if enhance is None else bool(enhance)
        tw, th = _compute_target_size(h, w, spec["spatial_scale"], width, height, max_side)

        if temporal_expand and t_lat > 1:
            out_t = int(target_frames) if target_frames is not None and target_frames > 0 else (
                spec["temporal_scale"] * (t_lat - 1) + 1
            )
        else:
            out_t = t_lat

        videos: list[list[Image.Image]] = []
        for bi in range(b):
            thwc = np.transpose(arr[bi], (1, 2, 3, 0))  # (T_lat, H, W, C)
            rgb_lat = self._project_hwc(thwc, spec, normalized=normalized, enhance=use_enh)
            if out_t != t_lat:
                rgb_lat = self._temporal_interpolate_rgb(rgb_lat, out_t, cubic=use_enh)
            if use_enh and self.sharpen_percent > 0:
                rgb_lat = self._sharpen_latent_rgb_3d(rgb_lat, amount=min(0.45, self.sharpen_percent / 240.0))
            u8_vid = self._rgb_float_to_u8(rgb_lat)
            frames = [
                self._upscale_pil(u8_vid[fi], tw, th, enhance=use_enh, post_sharpen=False)
                for fi in range(u8_vid.shape[0])
            ]
            videos.append(frames)
        return videos

    def decode_video_u8(
        self,
        latents_5d: Any,
        width: int | None = None,
        height: int | None = None,
        *,
        target_frames: int | None = None,
        temporal_expand: bool = True,
        normalized: bool = True,
        enhance: bool | None = None,
        max_side: int | None = None,
    ) -> np.ndarray:
        """Decode video latent -> contiguous (B, T_out, H, W, 3) uint8 numpy array."""
        vids = self.decode_video_pils(
            latents_5d,
            width=width,
            height=height,
            target_frames=target_frames,
            temporal_expand=temporal_expand,
            normalized=normalized,
            enhance=enhance,
            max_side=max_side,
        )
        return np.stack(
            [np.stack([np.asarray(im, dtype=np.uint8) for im in frames], axis=0) for frames in vids],
            axis=0,
        )
