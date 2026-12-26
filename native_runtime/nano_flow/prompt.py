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
    horizon_y: float = 0.64
    cloud_density: float = 1.0
    prompt_strength: float = 1.0
    palette_shift: float = 0.0


_COLOR_WORDS: dict[str, tuple[float, float, float]] = {
    "red": (0.88, 0.22, 0.20),
    "crimson": (0.78, 0.12, 0.18),
    "scarlet": (0.92, 0.16, 0.14),
    "ruby": (0.76, 0.08, 0.22),
    "maroon": (0.48, 0.10, 0.14),
    "burgundy": (0.50, 0.08, 0.20),
    "orange": (0.95, 0.50, 0.16),
    "coral": (0.95, 0.44, 0.36),
    "peach": (0.96, 0.66, 0.48),
    "salmon": (0.94, 0.52, 0.44),
    "amber": (0.94, 0.66, 0.20),
    "rust": (0.68, 0.26, 0.14),
    "terracotta": (0.78, 0.36, 0.24),
    "bronze": (0.68, 0.48, 0.22),
    "copper": (0.78, 0.42, 0.22),
    "gold": (0.96, 0.78, 0.28),
    "golden": (0.96, 0.76, 0.30),
    "yellow": (0.95, 0.88, 0.26),
    "brown": (0.48, 0.30, 0.16),
    "tan": (0.78, 0.64, 0.46),
    "beige": (0.86, 0.78, 0.64),
    "cream": (0.96, 0.92, 0.80),
    "ivory": (0.97, 0.95, 0.88),
    "chartreuse": (0.60, 0.88, 0.18),
    "lime": (0.44, 0.90, 0.22),
    "green": (0.20, 0.68, 0.34),
    "mint": (0.48, 0.88, 0.68),
    "emerald": (0.12, 0.62, 0.42),
    "jade": (0.16, 0.66, 0.46),
    "olive": (0.44, 0.52, 0.20),
    "moss": (0.30, 0.48, 0.24),
    "teal": (0.14, 0.64, 0.66),
    "turquoise": (0.20, 0.82, 0.78),
    "aqua": (0.22, 0.86, 0.88),
    "cyan": (0.18, 0.82, 0.92),
    "azure": (0.16, 0.56, 0.94),
    "blue": (0.20, 0.46, 0.88),
    "cobalt": (0.14, 0.34, 0.82),
    "navy": (0.08, 0.16, 0.42),
    "indigo": (0.22, 0.20, 0.62),
    "purple": (0.58, 0.26, 0.82),
    "violet": (0.52, 0.24, 0.78),
    "lavender": (0.72, 0.60, 0.92),
    "lilac": (0.78, 0.62, 0.88),
    "orchid": (0.76, 0.38, 0.78),
    "plum": (0.46, 0.18, 0.44),
    "magenta": (0.88, 0.22, 0.68),
    "fuchsia": (0.94, 0.18, 0.66),
    "pink": (0.94, 0.48, 0.68),
    "rose": (0.90, 0.36, 0.48),
    "white": (0.94, 0.95, 0.97),
    "silver": (0.76, 0.80, 0.86),
    "gray": (0.48, 0.50, 0.54),
    "grey": (0.48, 0.50, 0.54),
    "slate": (0.34, 0.40, 0.48),
    "charcoal": (0.18, 0.20, 0.24),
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


def _rotate_hue_rgb(
    rgb: tuple[float, float, float],
    angle_rad: float,
) -> tuple[float, float, float]:
    """Rotate an RGB color around the luma diagonal by `angle_rad` radians."""
    if abs(angle_rad) < 1e-4:
        return rgb
    cos_a = math.cos(angle_rad)
    sin_a = math.sin(angle_rad)
    k = (1.0 - cos_a) / 3.0
    s = sin_a / math.sqrt(3.0)
    r, g, b = rgb
    nr = r * (cos_a + k) + g * (k - s) + b * (k + s)
    ng = r * (k + s) + g * (cos_a + k) + b * (k - s)
    nb = r * (k - s) + g * (k + s) + b * (cos_a + k)
    return (min(1.0, max(0.0, nr)), min(1.0, max(0.0, ng)), min(1.0, max(0.0, nb)))


class NanoPromptEncoder:
    """Zero-dependency semantic + hashed-vector prompt encoder."""

    embed_dim: int = 64

    def encode(
        self,
        prompt: str,
        *,
        is_negative: bool = False,
        archetype_override: str | None = None,
        mood_override: str | None = None,
        prompt_strength: float = 1.0,
        detail_strength: float | None = None,
    ) -> NanoPromptConditioning:
        clean_text = (prompt or "").strip()
        tokens = re.findall(r"[a-z0-9]+", clean_text.lower())
        token_set = set(tokens)
        p_strength = max(0.0, min(2.0, float(prompt_strength)))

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

        # Classify scene archetype (explicit override takes precedence)
        arch_ov = str(archetype_override or "").strip().lower()
        valid_archetypes = {"landscape", "seascape", "forest", "desert", "city", "space", "orb", "abstract"}
        if arch_ov in valid_archetypes:
            archetype = arch_ov
        elif not tokens:
            archetype = "orb" if not is_negative else "neutral"
        elif token_set & {"space", "galaxy", "nebula", "planet", "cosmos", "universe", "starfield", "astronaut", "alien", "void"}:
            archetype = "space"
        elif token_set & {"abstract", "fractal", "vortex", "swirl", "pattern", "watercolor", "marble", "aura", "painting", "art", "psychedelic", "geometric", "surreal", "plasma", "energy", "kaleidoscope", "dreamscape"}:
            archetype = "abstract"
        elif token_set & {"city", "cyberpunk", "skyline", "neon", "street", "skyscraper", "metropolis", "building", "buildings", "town", "village", "castle", "tower", "bridge", "temple", "ruins", "room", "interior", "hall", "arcade", "cafe", "shop"}:
            archetype = "city"
        elif token_set & {"orb", "crystal", "sphere", "gem", "portal", "portrait", "face", "ball", "cat", "dog", "bird", "fox", "wolf", "dragon", "knight", "robot", "character", "person", "woman", "man", "hero", "prism", "jewel", "eye", "skull", "mask", "crown", "statue"}:
            archetype = "orb"
        elif token_set & {"forest", "trees", "tree", "woods", "jungle", "pine", "cabin", "garden", "meadow", "park", "swamp", "bamboo", "fern", "grove", "glade"}:
            archetype = "forest"
        elif token_set & {"desert", "dune", "dunes", "sand", "canyon", "mars", "volcano", "lava", "pyramid", "oasis", "mesa", "wasteland", "arid"}:
            archetype = "desert"
        elif token_set & {"ocean", "sea", "beach", "wave", "waves", "coast", "island", "river", "waterfall", "fjord", "harbor", "ship", "boat", "reef", "storm"}:
            archetype = "seascape"
        elif token_set & {"mountain", "mountains", "alpine", "peak", "valley", "hill", "hills", "lake", "cliff", "glacier"}:
            archetype = "landscape"
        else:
            # Deterministically diversify archetype for arbitrary descriptive prompts
            _auto_pool = ("landscape", "abstract", "orb", "forest", "seascape", "desert", "city", "space")
            archetype = _auto_pool[prompt_hash % len(_auto_pool)]

        mood_ov = str(mood_override or "").strip().lower()
        is_night = mood_ov == "night" or (
            mood_ov in ("", "auto")
            and bool(token_set & {"night", "midnight", "moon", "moonlit", "dark", "stars", "space", "cyberpunk", "neon", "spooky", "shadow", "eerie", "horror"})
        )
        is_sunset = mood_ov == "sunset" or (
            mood_ov in ("", "auto")
            and bool(token_set & {"sunset", "dusk", "golden", "twilight", "dawn", "sunrise", "evening", "autumn", "fall"})
        )
        is_snow = mood_ov == "snow" or (
            mood_ov in ("", "auto")
            and bool(token_set & {"snow", "winter", "ice", "icy", "glacier", "frost", "arctic", "frozen", "blizzard"})
        )
        is_noir = mood_ov == "noir" or (
            mood_ov in ("", "auto")
            and bool(token_set & {"monochrome", "noir", "grayscale", "bw", "ink", "sketch", "charcoal"})
        )
        is_warm = bool(token_set & {"warm", "fire", "fiery", "flame", "lava", "hot", "solar", "summer", "cozy", "hearth", "magma"})
        is_cool = bool(token_set & {"cool", "cold", "chill", "mist", "misty", "fog", "foggy", "rain", "rainy", "lunar", "oceanic"})
        is_pastel = bool(token_set & {"pastel", "soft", "gentle", "dreamy", "cotton", "candy", "ethereal", "fairy"})
        is_vibrant = bool(token_set & {"vibrant", "vivid", "bright", "saturated", "glowing", "luminous", "electric", "psychedelic", "neon", "radiant"})
        is_muted = bool(token_set & {"muted", "faded", "vintage", "retro", "sepia", "dusty", "moody", "cinematic"})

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
        elif archetype == "abstract" and not is_night and not is_sunset:
            sky_top = (0.18, 0.24, 0.56)
            sky_horizon = (0.78, 0.42, 0.62)
            ground_color = (0.16, 0.12, 0.30)
            accent_color = (0.22, 0.80, 0.74)
            light_color = (1.00, 0.86, 0.52)
        elif is_snow:
            ground_color = (0.76, 0.82, 0.90)
            accent_color = (0.46, 0.58, 0.74)

        # Temperature modifiers
        if is_warm:
            sky_horizon = _lerp_rgb(sky_horizon, (0.98, 0.56, 0.22), 0.38)
            accent_color = _lerp_rgb(accent_color, (0.92, 0.30, 0.16), 0.42)
            light_color = _lerp_rgb(light_color, (1.00, 0.78, 0.36), 0.40)
        elif is_cool:
            sky_top = _lerp_rgb(sky_top, (0.10, 0.28, 0.56), 0.35)
            sky_horizon = _lerp_rgb(sky_horizon, (0.58, 0.78, 0.92), 0.35)
            accent_color = _lerp_rgb(accent_color, (0.18, 0.64, 0.84), 0.38)

        # Hash-derived continuous palette shift so ANY prompt produces distinct hues
        palette_shift = 0.0
        if tokens and not is_noir and not (is_negative and not tokens):
            # Signed byte in [-1, 1] scaled by prompt_strength
            raw_shift = (((prompt_hash >> 16) & 0xFF) / 127.5) - 1.0
            # Keep hue rotation noticeable even for arbitrary prompts, gentler if explicit colors match
            matched_colors = [_COLOR_WORDS[tok] for tok in tokens if tok in _COLOR_WORDS]
            shift_scale = 0.55 if matched_colors else 1.65
            palette_shift = raw_shift * shift_scale * min(1.5, p_strength)
            if abs(palette_shift) > 0.02:
                sky_top = _rotate_hue_rgb(sky_top, palette_shift * 0.65)
                sky_horizon = _rotate_hue_rgb(sky_horizon, palette_shift * 0.85)
                ground_color = _rotate_hue_rgb(ground_color, palette_shift * 0.55)
                accent_color = _rotate_hue_rgb(accent_color, palette_shift)
                light_color = _rotate_hue_rgb(light_color, palette_shift * 0.35)
        else:
            matched_colors = [_COLOR_WORDS[tok] for tok in tokens if tok in _COLOR_WORDS]

        # Blend explicit prompt color keywords strongly into palette
        if matched_colors:
            primary_color = matched_colors[0]
            blend_accent = min(0.90, 0.68 * max(0.3, p_strength))
            blend_light = min(0.75, 0.42 * max(0.3, p_strength))
            accent_color = _lerp_rgb(accent_color, primary_color, blend_accent)
            light_color = _lerp_rgb(light_color, primary_color, blend_light)
            if len(matched_colors) >= 2:
                sky_horizon = _lerp_rgb(sky_horizon, matched_colors[1], min(0.85, 0.55 * max(0.3, p_strength)))
            if len(matched_colors) >= 3:
                sky_top = _lerp_rgb(sky_top, matched_colors[2], min(0.80, 0.50 * max(0.3, p_strength)))
            if len(matched_colors) >= 4:
                ground_color = _lerp_rgb(ground_color, matched_colors[3], min(0.75, 0.45 * max(0.3, p_strength)))

        if is_pastel:
            white = (0.94, 0.92, 0.96)
            sky_top = _lerp_rgb(sky_top, white, 0.40)
            sky_horizon = _lerp_rgb(sky_horizon, white, 0.35)
            ground_color = _lerp_rgb(ground_color, white, 0.35)
            accent_color = _lerp_rgb(accent_color, white, 0.25)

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
            or (token_set & {"lake", "water", "river", "ocean", "sea", "reflection", "pond", "calm", "rain", "waterfall"})
        )
        has_stars = bool(is_night or archetype == "space" or ("stars" in token_set))
        has_clouds = not bool(token_set & {"clear", "cloudless"}) and archetype not in ("space", "neutral", "abstract")

        light_x = 0.18 + ((prompt_hash & 0xFF) / 255.0) * 0.64
        light_y = 0.18 + (((prompt_hash >> 8) & 0xFF) / 255.0) * 0.30
        if archetype in ("orb", "space"):
            light_x = 0.42 + ((prompt_hash & 0xFF) / 255.0) * 0.16
            light_y = 0.40 + (((prompt_hash >> 8) & 0xFF) / 255.0) * 0.16

        # Prompt-driven composition parameters
        horizon_y = 0.62 if has_water else 0.66
        if tokens and not (is_negative and not tokens):
            h_jitter = ((((prompt_hash >> 24) & 0xFF) / 127.5) - 1.0) * 0.10 * min(1.2, p_strength)
            horizon_y = max(0.42, min(0.78, horizon_y + h_jitter))
        cloud_density = 0.55 + (((prompt_hash >> 32) & 0xFF) / 255.0) * 0.90 if tokens else 1.0

        # Contrast, saturation, and detail defaults shaped by mood/style
        contrast_val = 1.10
        if is_noir:
            contrast_val = 1.24
        elif is_vibrant:
            contrast_val = 1.18
        elif is_pastel or is_muted:
            contrast_val = 1.02

        sat_val = 1.08
        if is_noir:
            sat_val = 0.0
        elif is_vibrant:
            sat_val = 1.32
        elif is_muted:
            sat_val = 0.72
        elif is_pastel:
            sat_val = 0.88

        if detail_strength is not None:
            detail_val = max(0.0, min(1.5, float(detail_strength)))
        else:
            detail_val = 0.40 if not is_negative else 0.05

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
            contrast=contrast_val,
            saturation=sat_val,
            detail_strength=detail_val,
            prompt_hash=prompt_hash,
            horizon_y=horizon_y,
            cloud_density=cloud_density,
            prompt_strength=p_strength,
            palette_shift=palette_shift,
        )


# ---------------------------------------------------------------------------
# Fast Pure-Python 2D Value Noise & Multi-Octave fBm
# ---------------------------------------------------------------------------


