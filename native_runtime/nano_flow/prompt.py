"""Pure-Python semantic prompt encoder and palette/style conditioning."""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import math
import re

@dataclass
class NanoPromptConditioning:
    """Structured prompt conditioning vector and parsed scene semantics."""

    text: str
    embedding: tuple[float, ...]
    archetype: str
    sky_top: tuple[float, float, float]
    sky_horizon: tuple[float, float, float]
    ground_color: tuple[float, float, float]
    accent_color: tuple[float, float, float]
    light_color: tuple[float, float, float]
    light_pos: tuple[float, float]
    is_night: bool = False
    has_water: bool = False
    has_clouds: bool = True
    has_stars: bool = False
    has_sun_or_moon: bool = True
    contrast: float = 1.08
    saturation: float = 1.05
    detail_strength: float = 0.35
    prompt_hash: int = 0


_COLOR_WORDS: dict[str, tuple[float, float, float]] = {
    "red": (0.88, 0.22, 0.20),
    "crimson": (0.78, 0.12, 0.18),
    "orange": (0.95, 0.50, 0.16),
    "amber": (0.94, 0.66, 0.20),
    "gold": (0.96, 0.78, 0.28),
    "golden": (0.96, 0.76, 0.30),
    "yellow": (0.95, 0.88, 0.26),
    "green": (0.20, 0.68, 0.34),
    "emerald": (0.12, 0.62, 0.42),
    "teal": (0.14, 0.64, 0.66),
    "cyan": (0.18, 0.82, 0.92),
    "blue": (0.20, 0.46, 0.88),
    "indigo": (0.22, 0.20, 0.62),
    "purple": (0.58, 0.26, 0.82),
    "violet": (0.52, 0.24, 0.78),
    "magenta": (0.88, 0.22, 0.68),
    "pink": (0.94, 0.48, 0.68),
    "white": (0.94, 0.95, 0.97),
    "silver": (0.76, 0.80, 0.86),
    "black": (0.08, 0.09, 0.12),
}


def _lerp_rgb(
    col_a: tuple[float, float, float],
    col_b: tuple[float, float, float],
    weight: float,
) -> tuple[float, float, float]:
    inv_w = 1.0 - weight
    return (
        col_a[0] * inv_w + col_b[0] * weight,
        col_a[1] * inv_w + col_b[1] * weight,
        col_a[2] * inv_w + col_b[2] * weight,
    )


class NanoPromptEncoder:
    """Zero-dependency semantic + hashed-vector prompt encoder."""

    embed_dim: int = 64

    def encode(self, prompt: str, *, is_negative: bool = False) -> NanoPromptConditioning:
        clean_text = (prompt or "").strip()
        tokens = re.findall(r"[a-z0-9]+", clean_text.lower())
        token_set = set(tokens)

        digest = hashlib.sha256(clean_text.encode("utf-8")).digest()
        prompt_hash = int.from_bytes(digest[:8], "little")

        # Build unit-normalized 64-dim continuous semantic embedding
        vec = [0.0] * self.embed_dim
        if not tokens:
            vec[0] = 1.0
        else:
            for tok in tokens:
                tok_digest = hashlib.sha256(tok.encode("utf-8")).digest()
                for idx in range(self.embed_dim):
                    byte_val = tok_digest[idx % len(tok_digest)]
                    signed = (byte_val / 127.5) - 1.0
                    vec[idx] += signed
            norm = math.sqrt(sum(v * v for v in vec)) or 1.0
            vec = [v / norm for v in vec]

        # Classify scene archetype
        archetype = "landscape"
        if token_set & {"space", "galaxy", "nebula", "planet", "cosmos", "universe", "starfield"}:
            archetype = "space"
        elif token_set & {"city", "cyberpunk", "skyline", "neon", "street", "skyscraper", "metropolis"}:
            archetype = "city"
        elif token_set & {"orb", "crystal", "sphere", "gem", "portal", "portrait", "face", "ball"}:
            archetype = "orb"
        elif token_set & {"forest", "trees", "woods", "jungle", "pine", "cabin"}:
            archetype = "forest"
        elif token_set & {"desert", "dune", "dunes", "sand", "canyon", "mars"}:
            archetype = "desert"
        elif token_set & {"ocean", "sea", "beach", "wave", "waves", "coast", "island"}:
            archetype = "seascape"
        elif token_set & {"mountain", "mountains", "alpine", "peak", "valley", "hill", "hills", "lake"}:
            archetype = "landscape"
        elif not tokens:
            archetype = "orb" if not is_negative else "neutral"

        is_night = bool(token_set & {"night", "midnight", "moon", "moonlit", "dark", "stars", "space", "cyberpunk", "neon"})
        is_sunset = bool(token_set & {"sunset", "dusk", "golden", "twilight", "dawn", "sunrise"})
        is_snow = bool(token_set & {"snow", "winter", "ice", "glacier", "frost", "arctic"})
        is_noir = bool(token_set & {"monochrome", "noir", "grayscale", "bw"})

        # Default daylight palette
        sky_top = (0.14, 0.34, 0.68)
        sky_horizon = (0.68, 0.80, 0.92)
        ground_color = (0.16, 0.28, 0.20)
        accent_color = (0.28, 0.44, 0.34)
        light_color = (1.00, 0.94, 0.78)

        if is_sunset:
            sky_top = (0.16, 0.14, 0.38)
            sky_horizon = (0.96, 0.48, 0.24)
            ground_color = (0.14, 0.12, 0.18)
            accent_color = (0.58, 0.24, 0.30)
            light_color = (1.00, 0.82, 0.42)
        elif is_night:
            sky_top = (0.04, 0.06, 0.16)
            sky_horizon = (0.12, 0.18, 0.34)
            ground_color = (0.05, 0.07, 0.12)
            accent_color = (0.18, 0.56, 0.78)
            light_color = (0.82, 0.90, 1.00)

        if archetype == "city" and (is_night or "neon" in token_set or "cyberpunk" in token_set):
            sky_top = (0.05, 0.04, 0.16)
            sky_horizon = (0.34, 0.10, 0.44)
            ground_color = (0.05, 0.05, 0.10)
            accent_color = (0.12, 0.88, 0.92)
            light_color = (0.98, 0.28, 0.72)
        elif archetype == "space":
            sky_top = (0.03, 0.03, 0.09)
            sky_horizon = (0.16, 0.08, 0.28)
            ground_color = (0.04, 0.05, 0.12)
            accent_color = (0.76, 0.34, 0.24)
            light_color = (0.96, 0.84, 0.62)
        elif archetype == "desert":
            sky_top = (0.16, 0.36, 0.66) if not is_sunset else (0.24, 0.12, 0.30)
            sky_horizon = (0.94, 0.74, 0.46) if not is_sunset else (0.98, 0.48, 0.22)
            ground_color = (0.72, 0.46, 0.24)
            accent_color = (0.48, 0.26, 0.14)
            light_color = (1.00, 0.90, 0.64)
        elif is_snow:
            ground_color = (0.76, 0.82, 0.90)
            accent_color = (0.46, 0.58, 0.74)

        # Blend explicit prompt color keywords into palette
        matched_colors = [_COLOR_WORDS[tok] for tok in tokens if tok in _COLOR_WORDS]
        if matched_colors:
            primary_color = matched_colors[0]
            accent_color = _lerp_rgb(accent_color, primary_color, 0.65)
            light_color = _lerp_rgb(light_color, primary_color, 0.35)
            if len(matched_colors) >= 2:
                sky_horizon = _lerp_rgb(sky_horizon, matched_colors[1], 0.45)

        if is_noir:
            def _to_luma(c: tuple[float, float, float]) -> tuple[float, float, float]:
                y = 0.299 * c[0] + 0.587 * c[1] + 0.114 * c[2]
                return (y, y, y)

            sky_top = _to_luma(sky_top)
            sky_horizon = _to_luma(sky_horizon)
            ground_color = _to_luma(ground_color)
            accent_color = _to_luma(accent_color)
            light_color = _to_luma(light_color)

        # For empty negative prompt, return neutral flat gray prior so CFG boosts structure
        if is_negative and not tokens:
            sky_top = (0.48, 0.48, 0.50)
            sky_horizon = (0.50, 0.50, 0.50)
            ground_color = (0.46, 0.46, 0.46)
            accent_color = (0.50, 0.50, 0.50)
            light_color = (0.52, 0.52, 0.52)

        has_water = bool(
            archetype == "seascape"
            or (token_set & {"lake", "water", "river", "ocean", "sea", "reflection", "pond", "calm"})
        )
        has_stars = bool(is_night or archetype == "space" or ("stars" in token_set))
        has_clouds = not bool(token_set & {"clear", "cloudless"}) and archetype not in ("space", "neutral")

        light_x = 0.28 + ((prompt_hash & 0xFF) / 255.0) * 0.44
        light_y = 0.24 + (((prompt_hash >> 8) & 0xFF) / 255.0) * 0.18
        if archetype in ("orb", "space"):
            light_x = 0.50
            light_y = 0.46

        return NanoPromptConditioning(
            text=clean_text,
            embedding=tuple(vec),
            archetype=archetype,
            sky_top=sky_top,
            sky_horizon=sky_horizon,
            ground_color=ground_color,
            accent_color=accent_color,
            light_color=light_color,
            light_pos=(light_x, light_y),
            is_night=is_night,
            has_water=has_water,
            has_clouds=has_clouds,
            has_stars=has_stars,
            has_sun_or_moon=not is_negative,
            contrast=1.10 if not is_noir else 1.22,
            saturation=0.0 if is_noir else 1.08,
            detail_strength=0.40 if not is_negative else 0.05,
            prompt_hash=prompt_hash,
        )


# ---------------------------------------------------------------------------
# Fast Pure-Python 2D Value Noise & Multi-Octave fBm
# ---------------------------------------------------------------------------


