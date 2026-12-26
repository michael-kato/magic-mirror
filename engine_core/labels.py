"""Class-label search and resolution helpers for class-conditional DiT pipelines."""

from __future__ import annotations

from typing import Any


def search_class_labels(pipe: Any, query: str, limit: int = 24) -> list[dict[str, Any]]:
    labels_map = getattr(pipe, "labels", None)
    if not isinstance(labels_map, dict):
        return []
    q = query.strip().lower()
    results: list[tuple[int, str, int]] = []
    for name, idx in labels_map.items():
        nl = name.lower()
        if not q or nl == q or str(idx) == q:
            results.append((0, name, int(idx)))
        elif nl.startswith(q):
            results.append((1, name, int(idx)))
        elif q in nl:
            results.append((2, name, int(idx)))
    results.sort(key=lambda t: (t[0], len(t[1]), t[2]))
    return [{"name": n, "id": i} for _, n, i in results[:limit]]


def _match_label_exact(labels_map: dict[str, Any], target_lower: str) -> tuple[int, str] | None:
    for name, idx in labels_map.items():
        if name.lower() == target_lower:
            return int(idx), name
    return None


def _match_label_substring(labels_map: dict[str, Any], target_lower: str) -> tuple[int, str] | None:
    matches = [(len(name), int(idx), name) for name, idx in labels_map.items() if target_lower in name.lower()]
    if not matches:
        return None
    matches.sort()
    _, idx, name = matches[0]
    return idx, name


def _match_label_word_overlap(labels_map: dict[str, Any], target_lower: str) -> tuple[int, str] | None:
    words = [w for w in target_lower.split() if len(w) > 2]
    if not words:
        return None
    scored = []
    for name, idx in labels_map.items():
        nl = name.lower()
        score = sum(1 for w in words if w in nl)
        if score > 0:
            scored.append((-score, len(name), int(idx), name))
    if not scored:
        return None
    scored.sort()
    _, _, idx, name = scored[0]
    return idx, name


def _resolve_single_class_label(
    token: str,
    labels_map: dict[str, Any] | None,
    id_to_name: dict[int, str],
) -> tuple[int, str]:
    t = token.strip()
    if not t:
        return 980, id_to_name.get(980, "Class 980")
    if t.isdigit():
        cid = int(t)
        return cid, id_to_name.get(cid, f"Class {cid}")
    if isinstance(labels_map, dict):
        tl = t.lower()
        for matcher in (_match_label_exact, _match_label_substring, _match_label_word_overlap):
            matched = matcher(labels_map, tl)
            if matched is not None:
                return matched
    raise ValueError(
        f"Class label '{t}' not found in model labels. Try an integer ID (0–999) or an ImageNet class name like 'volcano', 'coral reef', or 'jellyfish'."
    )


def _find_related_lens_labels(
    labels_map: dict[str, Any],
    query: str,
    batch_size: int,
) -> tuple[list[int], list[str]] | None:
    q = query.lower()
    related = [(len(n), int(i), n) for n, i in labels_map.items() if q in n.lower()]
    related.sort()
    if len(related) < 2:
        return None
    picked = related[:batch_size]
    cids = [picked[i % len(picked)][1] for i in range(batch_size)]
    names = [f"{picked[i % len(picked)][2]} (#{cids[i]})" for i in range(batch_size)]
    return cids, names


def resolve_class_labels(
    pipe: Any,
    raw_text: str,
    batch_size: int,
    variation_mode: str,
) -> tuple[list[int], list[str]]:
    labels_map = getattr(pipe, "labels", None)
    id_to_name = {int(v): k for k, v in labels_map.items()} if isinstance(labels_map, dict) else {}

    tokens = [p.strip() for p in raw_text.split(",") if p.strip()]
    if not tokens:
        tokens = ["volcano"]

    # Multiple comma-separated classes: map across grid tiles
    if len(tokens) > 1:
        resolved = [_resolve_single_class_label(tok, labels_map, id_to_name) for tok in tokens]
        cids = [resolved[i % len(resolved)][0] for i in range(batch_size)]
        names = [f"{resolved[i % len(resolved)][1]} (#{cids[i]})" for i in range(batch_size)]
        return cids, names

    # Single query + "lenses" mode in 2x2 / 3x3: find up to batch_size related classes!
    if batch_size > 1 and variation_mode == "lenses" and isinstance(labels_map, dict):
        related = _find_related_lens_labels(labels_map, tokens[0], batch_size)
        if related is not None:
            return related

    cid, cname = _resolve_single_class_label(tokens[0], labels_map, id_to_name)
    return [cid] * batch_size, [f"{cname} (#{cid})" for _ in range(batch_size)]
