"""Deterministic 2D value noise, cached fBm grids, and structured scene latent synthesis."""
from __future__ import annotations

import math
import sys

from .prompt import NanoPromptConditioning, _lerp_rgb
from .tensor import NanoTensor, encode_rgb_field_to_wan21_latent


def _hash_grid_2d(ix: int, iy: int, seed: int) -> float:
    n = (ix * 374761393 + iy * 668265263 + seed * 1442695041) & 0xFFFFFFFF
    n = ((n ^ (n >> 13)) * 1274126177) & 0xFFFFFFFF
    n = n ^ (n >> 16)
    return (n & 0xFFFF) / 65535.0


def _value_noise_2d(x: float, y: float, seed: int) -> float:
    ix = math.floor(x)
    iy = math.floor(y)
    fx = x - ix
    fy = y - iy

    # Quintic smoothstep for C2 continuity
    ux = fx * fx * fx * (fx * (fx * 6.0 - 15.0) + 10.0)
    uy = fy * fy * fy * (fy * (fy * 6.0 - 15.0) + 10.0)

    v00 = _hash_grid_2d(ix, iy, seed)
    v10 = _hash_grid_2d(ix + 1, iy, seed)
    v01 = _hash_grid_2d(ix, iy + 1, seed)
    v11 = _hash_grid_2d(ix + 1, iy + 1, seed)

    top = v00 + (v10 - v00) * ux
    bot = v01 + (v11 - v01) * ux
    return top + (bot - top) * uy


def _fbm_2d(x: float, y: float, seed: int, octaves: int = 4) -> float:
    total = 0.0
    amp = 0.5
    freq = 1.0
    norm = 0.0
    for oct_idx in range(octaves):
        total += amp * _value_noise_2d(x * freq, y * freq, seed + oct_idx * 97)
        norm += amp
        amp *= 0.5
        freq *= 2.03
    return total / norm


def _fbm_grid_2d(
    lat_h: int,
    lat_w: int,
    sx: float,
    sy: float,
    seed: int,
    octaves: int = 4,
    ox: float = 0.0,
    oy: float = 0.0,
    y_start: int = 0,
    y_end: int | None = None,
) -> list[float]:
    """
    Evaluate multi-octave 2D fBm over a regular `(u, v)` latent grid, caching
    1D smoothstep curves and per-octave `_hash_grid_2d` lattice vertices.

    Only rows in `[y_start, y_end)` are computed so banded scene layers avoid
    evaluating inactive rows. Returned flat list is indexed by `y * lat_w + x`.
    """
    out = [0.0] * (lat_h * lat_w)
    y0 = max(0, y_start)
    y1 = min(lat_h, lat_h if y_end is None else y_end)
    if lat_w <= 0 or lat_h <= 0 or y0 >= y1 or octaves <= 0:
        return out

    inv_w = 1.0 / max(1, lat_w - 1)
    inv_h = 1.0 / max(1, lat_h - 1)
    n_rows = y1 - y0
    base_xs = [(x_idx * inv_w) * sx + ox for x_idx in range(lat_w)]
    base_ys = [(y_idx * inv_h) * sy + oy for y_idx in range(y0, y1)]

    floor = math.floor
    hash_fn = _hash_grid_2d

    amp = 0.5
    freq = 1.0
    norm = 0.0
    for oct_idx in range(octaves):
        oct_seed = seed + oct_idx * 97

        ixs = [0] * lat_w
        uxs = [0.0] * lat_w
        for x_idx in range(lat_w):
            xf = base_xs[x_idx] * freq
            ix = floor(xf)
            fx = xf - ix
            ixs[x_idx] = ix
            uxs[x_idx] = fx * fx * fx * (fx * (fx * 6.0 - 15.0) + 10.0)

        iys = [0] * n_rows
        uys = [0.0] * n_rows
        for row_i in range(n_rows):
            yf = base_ys[row_i] * freq
            iy = floor(yf)
            fy = yf - iy
            iys[row_i] = iy
            uys[row_i] = fy * fy * fy * (fy * (fy * 6.0 - 15.0) + 10.0)

        min_ix = min(ixs)
        max_ix = max(ixs)
        min_iy = min(iys)
        max_iy = max(iys)

        grid_w = max_ix - min_ix + 2
        grid_h = max_iy - min_iy + 2
        lattice = [
            [hash_fn(min_ix + gx, min_iy + gy, oct_seed) for gx in range(grid_w)]
            for gy in range(grid_h)
        ]
        lxs = [ix - min_ix for ix in ixs]

        for row_i in range(n_rows):
            ly = iys[row_i] - min_iy
            uy = uys[row_i]
            row0 = lattice[ly]
            row1 = lattice[ly + 1]
            row_off = (y0 + row_i) * lat_w
            for x_idx in range(lat_w):
                lx = lxs[x_idx]
                ux = uxs[x_idx]
                v00 = row0[lx]
                v10 = row0[lx + 1]
                v01 = row1[lx]
                v11 = row1[lx + 1]
                top = v00 + (v10 - v00) * ux
                bot = v01 + (v11 - v01) * ux
                out[row_off + x_idx] += amp * (top + (bot - top) * uy)

        norm += amp
        amp *= 0.5
        freq *= 2.03

    inv_norm = 1.0 / norm
    start_px = y0 * lat_w
    end_px = y1 * lat_w
    for px in range(start_px, end_px):
        out[px] *= inv_norm
    return out


# ---------------------------------------------------------------------------
# Calibrated Latent Scene Prior Synthesizer (in 16-ch Wan 2.1 Manifold)
# ---------------------------------------------------------------------------


def _synthesize_prior_latent(
    cond: NanoPromptConditioning,
    lat_h: int,
    lat_w: int,
    seed: int,
) -> NanoTensor:
    """
    Synthesize a rich, smooth, prompt-guided HDR RGB field at latent resolution
    and project it into the exact 16-channel Cosmos / Wan 2.1 latent manifold.
    """
    _pkg = sys.modules.get("native_runtime.nano_flow")
    _fbm_grid = getattr(_pkg, "_fbm_grid_2d", _fbm_grid_2d) if _pkg is not None else _fbm_grid_2d
    plane_size = lat_h * lat_w
    rgb_r = [0.0] * plane_size
    rgb_g = [0.0] * plane_size
    rgb_b = [0.0] * plane_size

    combined_seed = (seed ^ (cond.prompt_hash & 0x7FFFFFFF)) & 0x7FFFFFFF
    horizon_y = float(getattr(cond, "horizon_y", 0.62 if cond.has_water else 0.66))
    cloud_density = float(getattr(cond, "cloud_density", 1.0))
    lx, ly = cond.light_pos
    inv_w = 1.0 / max(1, lat_w - 1)
    inv_h = 1.0 / max(1, lat_h - 1)

    if cond.archetype == "neutral":
        for y_idx in range(lat_h):
            v = y_idx * inv_h
            row_offset = y_idx * lat_w
            vy = (v - 0.5) * 2.0
            vy2 = vy * vy
            if v < horizon_y:
                sky_t = min(1.0, max(0.0, v / max(0.05, horizon_y)))
                nr, ng, nb = _lerp_rgb(cond.sky_top, cond.sky_horizon, sky_t ** 1.35)
            else:
                ground_t = (v - horizon_y) / max(0.05, 1.0 - horizon_y)
                nr, ng, nb = _lerp_rgb(
                    cond.ground_color, cond.sky_horizon, (1.0 - ground_t) * 0.18
                )
            for x_idx in range(lat_w):
                u = x_idx * inv_w
                vx = (u - 0.5) * 2.0
                vig = max(0.76, 1.0 - 0.18 * (vx * vx + vy2))
                px = row_offset + x_idx
                rgb_r[px] = min(1.0, max(0.0, nr * vig)) * 2.0 - 1.0
                rgb_g[px] = min(1.0, max(0.0, ng * vig)) * 2.0 - 1.0
                rgb_b[px] = min(1.0, max(0.0, nb * vig)) * 2.0 - 1.0
        return encode_rgb_field_to_wan21_latent(rgb_r, rgb_g, rgb_b, lat_h, lat_w)

    # Precompute 1D terrain / skyline ridge profiles for fast per-pixel shading
    far_ridge = [0.0] * lat_w
    near_ridge = [0.0] * lat_w
    skyline_h = [0.0] * lat_w
    if cond.archetype not in ("orb", "space", "abstract"):
        for x_idx in range(lat_w):
            u = x_idx * inv_w
            if cond.archetype == "city":
                col_bucket = int(u * 14.0)
                b_rand = _hash_grid_2d(col_bucket, 11, combined_seed)
                skyline_h[x_idx] = horizon_y - (0.08 + 0.30 * b_rand)
            elif cond.archetype == "desert":
                far_ridge[x_idx] = horizon_y - 0.12 * (0.5 + 0.5 * math.sin(u * 6.2 + 0.8)) * _fbm_2d(u * 2.5, 1.0, combined_seed, 2)
                near_ridge[x_idx] = horizon_y + 0.04 - 0.09 * (0.5 + 0.5 * math.sin(u * 9.5 + 2.1))
            elif cond.archetype == "forest":
                far_ridge[x_idx] = horizon_y - 0.18 * _fbm_2d(u * 4.0, 2.0, combined_seed, 3)
                tree_spike = _value_noise_2d(u * 28.0, 5.0, combined_seed + 31)
                near_ridge[x_idx] = horizon_y - 0.04 - 0.14 * tree_spike
            else:
                # Mountain silhouette (landscape / seascape)
                m1 = _fbm_2d(u * 3.4, 0.7, combined_seed, 4)
                m2 = _fbm_2d(u * 5.8, 3.1, combined_seed + 17, 3)
                far_ridge[x_idx] = horizon_y - 0.30 * (m1 * m1)
                near_ridge[x_idx] = horizon_y - 0.16 * (m2 * m2)

    # Precompute grid-cached 2D fBm layers for regular (u, v) queries
    orb_neb_grid: list[float] | None = None
    space_neb1_grid: list[float] | None = None
    space_neb2_grid: list[float] | None = None
    abs_warp_grid: list[float] | None = None
    abs_flow_grid: list[float] | None = None
    cloud_grid: list[float] | None = None
    ridge_grid: list[float] | None = None
    near_grid: list[float] | None = None
    ripple_grid: list[float] | None = None
    ground_grid: list[float] | None = None

    if cond.archetype == "orb":
        orb_neb_grid = _fbm_grid(lat_h, lat_w, 3.5, 3.5, combined_seed, 3)
    elif cond.archetype == "abstract":
        abs_warp_grid = _fbm_grid(lat_h, lat_w, 3.0, 3.0, combined_seed + 3, 4)
        abs_flow_grid = _fbm_grid(lat_h, lat_w, 5.2, 5.2, combined_seed + 37, 4, ox=2.3, oy=-1.7)
    elif cond.archetype == "space":
        space_neb1_grid = _fbm_grid(lat_h, lat_w, 3.2, 3.2, combined_seed, 4)
        space_neb2_grid = _fbm_grid(
            lat_h, lat_w, 6.0, 6.0, combined_seed + 23, 3, ox=4.1, oy=-1.3
        )
    else:
        horizon_row = lat_h
        for y_idx in range(lat_h):
            if y_idx * inv_h >= horizon_y:
                horizon_row = y_idx
                break

        if cond.has_clouds and horizon_row > 0:
            cloud_grid = _fbm_grid(
                lat_h, lat_w, 4.5, 7.5, combined_seed + 13, 4, y_start=0, y_end=horizon_row
            )

        if cond.archetype != "city" and horizon_row > 0 and lat_w > 0:
            far_min_v = min(far_ridge)
            far_y0 = horizon_row
            for y_idx in range(horizon_row):
                if y_idx * inv_h >= far_min_v:
                    far_y0 = y_idx
                    break
            if far_y0 < horizon_row:
                ridge_grid = _fbm_grid(
                    lat_h, lat_w, 10.0, 10.0, combined_seed + 29, 2, y_start=far_y0, y_end=horizon_row
                )

            near_min_v = min(near_ridge)
            near_y0 = horizon_row
            for y_idx in range(horizon_row):
                if y_idx * inv_h >= near_min_v:
                    near_y0 = y_idx
                    break
            if near_y0 < horizon_row:
                near_grid = _fbm_grid(
                    lat_h, lat_w, 14.0, 14.0, combined_seed + 53, 3, y_start=near_y0, y_end=horizon_row
                )

        if horizon_row < lat_h:
            if cond.has_water:
                ripple_grid = _fbm_grid(
                    lat_h, lat_w, 8.0, 16.0, combined_seed, 2, y_start=horizon_row, y_end=lat_h
                )
            else:
                ground_grid = _fbm_grid(
                    lat_h, lat_w, 12.0, 18.0, combined_seed + 61, 3, y_start=horizon_row, y_end=lat_h
                )

    for y_idx in range(lat_h):
        v = y_idx * inv_h
        row_offset = y_idx * lat_w

        for x_idx in range(lat_w):
            u = x_idx * inv_w
            px = row_offset + x_idx

            if cond.archetype == "orb":
                # Centered glowing crystal / studio sphere with Fresnel rim & bokeh backdrop
                dx = (u - lx) * (lat_w / max(1.0, float(lat_h)))
                dy = v - ly
                dist = math.sqrt(dx * dx + dy * dy)
                bg_t = min(1.0, max(0.0, v))
                r_c, g_c, b_c = _lerp_rgb(cond.sky_top, cond.sky_horizon, bg_t)
                neb = orb_neb_grid[px] if orb_neb_grid is not None else 0.0
                r_c, g_c, b_c = _lerp_rgb((r_c, g_c, b_c), cond.accent_color, neb * 0.32)

                # Radial atmospheric bloom
                bloom = math.exp(-dist * dist * 6.5)
                r_c += cond.light_color[0] * bloom * 0.55
                g_c += cond.light_color[1] * bloom * 0.55
                b_c += cond.light_color[2] * bloom * 0.55

                radius = 0.27
                if dist < radius:
                    nx = dx / radius
                    ny = dy / radius
                    nz = math.sqrt(max(0.0, 1.0 - nx * nx - ny * ny))
                    # Key light from upper-left
                    ndotl = max(0.0, -0.45 * nx - 0.55 * ny + 0.70 * nz)
                    fresnel = (1.0 - nz) ** 2.4
                    spec = max(0.0, -0.35 * nx - 0.45 * ny + 0.82 * nz) ** 18.0
                    swirl = _fbm_2d(nx * 2.4 + 3.0, ny * 2.4 + 3.0, combined_seed + 5, 3)
                    base_col = _lerp_rgb(cond.ground_color, cond.accent_color, 0.35 + 0.65 * swirl)
                    r_c = base_col[0] * (0.28 + 0.85 * ndotl) + cond.light_color[0] * (0.55 * fresnel + 0.90 * spec)
                    g_c = base_col[1] * (0.28 + 0.85 * ndotl) + cond.light_color[1] * (0.55 * fresnel + 0.90 * spec)
                    b_c = base_col[2] * (0.28 + 0.85 * ndotl) + cond.light_color[2] * (0.55 * fresnel + 0.90 * spec)

            elif cond.archetype == "abstract":
                w_n = abs_warp_grid[px] if abs_warp_grid is not None else 0.5
                f_n = abs_flow_grid[px] if abs_flow_grid is not None else 0.5
                swirl_t = 0.5 + 0.5 * math.sin((u * 4.5 + w_n * 3.8) + (v * 3.5 - f_n * 3.2))
                band_t = 0.5 + 0.5 * math.cos((v * 5.0 + f_n * 4.2) - (u * 2.5 + w_n * 2.8))
                r_c, g_c, b_c = _lerp_rgb(cond.sky_top, cond.sky_horizon, swirl_t)
                r_c, g_c, b_c = _lerp_rgb((r_c, g_c, b_c), cond.accent_color, band_t * 0.72)
                r_c, g_c, b_c = _lerp_rgb((r_c, g_c, b_c), cond.ground_color, max(0.0, 0.45 - w_n) * 0.9)
                dx = (u - lx) * (lat_w / max(1.0, float(lat_h)))
                dy = v - ly
                glow = math.exp(-(dx * dx + dy * dy) * 7.0) * 0.55
                r_c += cond.light_color[0] * glow
                g_c += cond.light_color[1] * glow
                b_c += cond.light_color[2] * glow

            elif cond.archetype == "space":
                # Deep-space nebula + shaded planet with atmospheric rim
                neb1 = space_neb1_grid[px] if space_neb1_grid is not None else 0.0
                neb2 = space_neb2_grid[px] if space_neb2_grid is not None else 0.0
                r_c, g_c, b_c = _lerp_rgb(cond.sky_top, cond.sky_horizon, neb1 * 0.85)
                r_c, g_c, b_c = _lerp_rgb((r_c, g_c, b_c), cond.accent_color, max(0.0, neb2 - 0.42) * 1.1)

                # Sparse crisp stars
                star_val = _hash_grid_2d(x_idx, y_idx, combined_seed + 91)
                if star_val > 0.986:
                    spark = (star_val - 0.986) / 0.014
                    r_c += spark * 0.95
                    g_c += spark * 0.95
                    b_c += spark * 1.00

                dx = (u - 0.52) * (lat_w / max(1.0, float(lat_h)))
                dy = v - 0.48
                dist = math.sqrt(dx * dx + dy * dy)
                p_rad = 0.25
                if dist < p_rad:
                    nx = dx / p_rad
                    ny = dy / p_rad
                    nz = math.sqrt(max(0.0, 1.0 - nx * nx - ny * ny))
                    ndotl = max(0.0, 0.65 * nx - 0.35 * ny + 0.67 * nz)
                    bands = _fbm_2d(nx * 2.2, ny * 6.0, combined_seed + 7, 3)
                    surf = _lerp_rgb(cond.accent_color, cond.light_color, bands)
                    rim = ((1.0 - nz) ** 2.6) * max(0.15, ndotl + 0.2)
                    r_c = surf[0] * (0.08 + 0.95 * ndotl) + cond.light_color[0] * rim * 0.6
                    g_c = surf[1] * (0.08 + 0.95 * ndotl) + cond.light_color[1] * rim * 0.6
                    b_c = surf[2] * (0.08 + 0.95 * ndotl) + cond.light_color[2] * rim * 0.6
                else:
                    halo = math.exp(-((dist - p_rad) * 9.0) ** 2) * 0.35
                    r_c += cond.light_color[0] * halo
                    g_c += cond.light_color[1] * halo
                    b_c += cond.light_color[2] * halo

            else:
                # Atmospheric landscape / seascape / forest / desert / city
                sky_t = min(1.0, max(0.0, v / max(0.05, horizon_y)))
                sky_curve = sky_t ** 1.35
                r_c, g_c, b_c = _lerp_rgb(cond.sky_top, cond.sky_horizon, sky_curve)

                # Sun / moon glow
                if cond.has_sun_or_moon:
                    dx = u - lx
                    dy = v - ly
                    d2 = dx * dx + dy * dy
                    glow = math.exp(-d2 * 14.0) * 0.55 + math.exp(-d2 * 180.0) * 0.85
                    r_c += cond.light_color[0] * glow
                    g_c += cond.light_color[1] * glow
                    b_c += cond.light_color[2] * glow

                # Volumetric clouds in upper sky
                if cond.has_clouds and v < horizon_y and cloud_grid is not None:
                    cloud_n = cloud_grid[px]
                    cloud_mask = max(0.0, (cloud_n - 0.50) * 2.2 * cloud_density) * (1.0 - sky_t * 0.55)
                    cloud_col = _lerp_rgb(cond.sky_horizon, cond.light_color, 0.55)
                    r_c, g_c, b_c = _lerp_rgb((r_c, g_c, b_c), cloud_col, min(0.85, cloud_mask))

                # Night stars
                if cond.has_stars and v < horizon_y * 0.72:
                    star_val = _hash_grid_2d(x_idx, y_idx, combined_seed + 73)
                    if star_val > 0.988:
                        spark = (star_val - 0.988) / 0.012
                        r_c += spark * 0.85
                        g_c += spark * 0.88
                        b_c += spark * 0.95

                # Midground / foreground geometry
                if cond.archetype == "city":
                    if v >= skyline_h[x_idx] and v < horizon_y:
                        r_c, g_c, b_c = cond.ground_color
                        win_x = (x_idx % 3) == 1
                        win_y = (y_idx % 3) == 1
                        if win_x and win_y and _hash_grid_2d(x_idx, y_idx, combined_seed + 41) > 0.48:
                            win_col = cond.accent_color if (x_idx % 2 == 0) else cond.light_color
                            r_c, g_c, b_c = _lerp_rgb((r_c, g_c, b_c), win_col, 0.92)
                else:
                    if v >= far_ridge[x_idx] and v < horizon_y and ridge_grid is not None:
                        depth_haze = _lerp_rgb(cond.ground_color, cond.sky_horizon, 0.42)
                        ridge_tex = ridge_grid[px]
                        r_c, g_c, b_c = _lerp_rgb(depth_haze, cond.accent_color, ridge_tex * 0.35)
                    if v >= near_ridge[x_idx] and v < horizon_y and near_grid is not None:
                        near_tex = near_grid[px]
                        r_c, g_c, b_c = _lerp_rgb(cond.ground_color, cond.accent_color, near_tex * 0.28)

                # Lower plane: reflective water or textured ground
                if v >= horizon_y:
                    water_t = (v - horizon_y) / max(0.05, 1.0 - horizon_y)
                    if cond.has_water:
                        ripple_n = ripple_grid[px] if ripple_grid is not None else 0.0
                        ripple = math.sin(v * 70.0 + ripple_n * 4.0) * 0.03
                        ref_sky = _lerp_rgb(cond.sky_horizon, cond.sky_top, min(1.0, water_t * 0.85))
                        water_base = _lerp_rgb(ref_sky, cond.ground_color, 0.30 + 0.25 * water_t)
                        glint = math.exp(-((u - lx + ripple) ** 2) * (45.0 / (0.15 + water_t))) * (1.0 - 0.4 * water_t)
                        r_c = water_base[0] + cond.light_color[0] * glint * 0.72
                        g_c = water_base[1] + cond.light_color[1] * glint * 0.72
                        b_c = water_base[2] + cond.light_color[2] * glint * 0.72
                    else:
                        g_tex = ground_grid[px] if ground_grid is not None else 0.0
                        base_g = _lerp_rgb(cond.ground_color, cond.accent_color, g_tex * 0.45)
                        r_c, g_c, b_c = _lerp_rgb(base_g, cond.sky_horizon, (1.0 - water_t) * 0.18)

            # Subtle cinematic vignette and map [0, 1] -> [-1, 1]
            vx = (u - 0.5) * 2.0
            vy = (v - 0.5) * 2.0
            vig = max(0.76, 1.0 - 0.18 * (vx * vx + vy * vy))
            r_clamped = min(1.0, max(0.0, r_c * vig))
            g_clamped = min(1.0, max(0.0, g_c * vig))
            b_clamped = min(1.0, max(0.0, b_c * vig))

            rgb_r[px] = r_clamped * 2.0 - 1.0
            rgb_g[px] = g_clamped * 2.0 - 1.0
            rgb_b[px] = b_clamped * 2.0 - 1.0

    return encode_rgb_field_to_wan21_latent(rgb_r, rgb_g, rgb_b, lat_h, lat_w)


# ---------------------------------------------------------------------------
# Pure-Python Flow-Matching Schedule & AdaLN Micro-DiT Velocity Model
# ---------------------------------------------------------------------------


