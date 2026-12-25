"""Regression and performance tests for model_forensics.inspect_checkpoint weight profiling."""
from __future__ import annotations

import json
import struct
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import model_forensics
from forensics_contract import ForensicsBackendAdapter, ForensicsCapabilities
from model_forensics import BlockWeightStat, inspect_checkpoint


class _FakeTensor:
    """Minimal tensor stub supporting `.detach().float().cpu().numpy()`."""

    def __init__(self, arr: np.ndarray) -> None:
        self._arr = arr

    def detach(self) -> _FakeTensor:
        return self

    def float(self) -> _FakeTensor:
        return self

    def cpu(self) -> _FakeTensor:
        return self

    def numpy(self) -> np.ndarray:
        return self._arr


class _FakeLinear:
    def __init__(self, arr: np.ndarray) -> None:
        self.weight = _FakeTensor(arr)


class _FakeCrossAttnLayer:
    def __init__(self, index: int, wk: np.ndarray, wv: np.ndarray) -> None:
        self.index = index
        self.name = f"blocks.{index}.cross_attn"
        self.to_k = _FakeLinear(wk)
        self.to_v = _FakeLinear(wv)


def _make_mock_layers(num_blocks: int = 12, dim: int = 64, seed: int = 0) -> list[_FakeCrossAttnLayer]:
    rng = np.random.default_rng(seed)
    return [
        _FakeCrossAttnLayer(
            idx,
            rng.standard_normal((dim, dim)).astype(np.float32),
            rng.standard_normal((dim, dim)).astype(np.float32),
        )
        for idx in range(num_blocks)
    ]


class _MockForensicsAdapter:
    """Protocol-compliant ForensicsBackendAdapter stub for weight profiling tests."""

    def __init__(self, layers: list[_FakeCrossAttnLayer]) -> None:
        self._layers = layers

    def capabilities(self) -> ForensicsCapabilities:
        return ForensicsCapabilities(
            supports_weight_inspection=True,
            supports_text_encoding=False,
            supports_vocab_embeddings=False,
            supports_native_snippets=False,
            is_video=False,
            is_hosted=False,
            latent_channels=16,
            latent_downsample=8,
            backend_name="_MockForensicsAdapter",
        )

    def get_device(self) -> Any:
        return None

    def get_denoiser(self) -> Any:
        return None

    def discover_cross_attn_layers(self, text_dim: int | None = None) -> list[_FakeCrossAttnLayer]:
        return list(self._layers)

    def extract_tokens(self, text: str) -> tuple[list[str], list[bool]]:
        return [text], [True]

    def extract_tokens_batch(self, texts: list[str]) -> list[tuple[list[str], list[bool]]]:
        return [([t], [True]) for t in texts]

    def encode_text(self, text: str, device: Any = None) -> Any:
        raise NotImplementedError

    def encode_text_batch(self, texts: list[str], device: Any = None, max_batch_size: int = 16) -> Any:
        raise NotImplementedError

    def encode_concepts(self, words: list[str], **kwargs: Any) -> Any:
        raise NotImplementedError

    def encode_probe_phrases(self, texts: list[str], **kwargs: Any) -> Any:
        raise NotImplementedError

    def extract_raw_vocab_embeddings(self, target_dim: int) -> None:
        return None

    def render_snippets(self, items: list[dict[str, Any]], **kwargs: Any) -> Any:
        raise NotImplementedError


def _write_minimal_safetensors(path: Path) -> None:
    header: dict[str, Any] = {
        "__metadata__": {"modelspec.title": "Test Anima Checkpoint"},
        "blocks.0.cross_attn.k_proj.weight": {"dtype": "F16", "shape": [2, 2], "data_offsets": [0, 8]},
        "blocks.0.cross_attn.v_proj.weight": {"dtype": "F16", "shape": [2, 2], "data_offsets": [8, 16]},
    }
    hdr_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    with open(path, "wb") as fh:
        fh.write(struct.pack("<Q", len(hdr_bytes)))
        fh.write(hdr_bytes)
        fh.write(b"\x00" * 16)


def test_live_pipe_skips_weight_profiling_when_disabled(monkeypatch: pytest.MonkeyPatch) -> None:
    """inspect_checkpoint with profile_weights=False and a live pipe must skip weight profiling."""
    pipe_calls: list[Any] = []
    svd_calls: list[tuple[int, ...]] = []

    def spy_profile_pipe(pipe: Any, max_blocks: int = 32) -> list[BlockWeightStat]:
        pipe_calls.append(pipe)
        return [BlockWeightStat(0, "blocks.0", 0.1, 0.2, 10.0, 0.3)]

    orig_svd = np.linalg.svd

    def spy_svd(a: Any, *args: Any, **kwargs: Any) -> Any:
        svd_calls.append(np.asarray(a).shape)
        return orig_svd(a, *args, **kwargs)

    monkeypatch.setattr(model_forensics, "profile_cross_attn_blocks_from_pipe", spy_profile_pipe)
    monkeypatch.setattr(np.linalg, "svd", spy_svd)

    mock_pipe = object()
    rep = inspect_checkpoint("active_model", profile_weights=False, pipe=mock_pipe, family_hint="anima")

    assert pipe_calls == []
    assert svd_calls == []
    assert rep.block_stats == []
    assert rep.slg_candidate_blocks == []


def test_live_pipe_profiles_weights_when_enabled(monkeypatch: pytest.MonkeyPatch) -> None:
    """inspect_checkpoint with profile_weights=True and a live pipe must call profile_cross_attn_blocks_from_pipe."""
    layers = _make_mock_layers(num_blocks=10, dim=32, seed=42)
    mock_pipe = _MockForensicsAdapter(layers)
    assert isinstance(mock_pipe, ForensicsBackendAdapter)

    called_with: list[Any] = []
    orig_profile = model_forensics.profile_cross_attn_blocks_from_pipe

    def spy_profile_pipe(pipe: Any, max_blocks: int = 32) -> list[BlockWeightStat]:
        called_with.append(pipe)
        return orig_profile(pipe, max_blocks=max_blocks)

    monkeypatch.setattr(model_forensics, "profile_cross_attn_blocks_from_pipe", spy_profile_pipe)

    rep = inspect_checkpoint("active_model", profile_weights=True, pipe=mock_pipe, family_hint="anima")

    assert called_with == [mock_pipe]
    assert len(rep.block_stats) == 10
    assert len(rep.slg_candidate_blocks) == 3
    assert all(2 <= idx <= 6 for idx in rep.slg_candidate_blocks)


def test_format_report_renders_cleanly_when_block_stats_empty() -> None:
    """format_report() omits weight-energy and SLG block sections cleanly when block_stats is empty."""
    rep = inspect_checkpoint("active_model", profile_weights=False, pipe=object(), family_hint="anima")
    assert rep.block_stats == []
    assert rep.slg_candidate_blocks == []

    rendered = rep.format_report()
    assert "CHECKPOINT FORENSICS: active_model" in rendered
    assert "Optimal Resolutions" in rendered
    assert "Prompting Blueprint" in rendered
    assert "Per-Block Cross-Attention Weight Energy" not in rendered
    assert "SLG Blocks" not in rendered


def test_profile_weights_true_prefers_live_pipe_over_safetensors_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """When both a .safetensors path and a live pipe are passed with profile_weights=True, prefer pipe."""
    ckpt = tmp_path / "anima_model.safetensors"
    _write_minimal_safetensors(ckpt)

    pipe_calls: list[Any] = []
    file_calls: list[Path] = []

    monkeypatch.setattr(
        model_forensics,
        "profile_cross_attn_blocks_from_pipe",
        lambda pipe, max_blocks=32: (pipe_calls.append(pipe), [BlockWeightStat(0, "b0", 0.1, 0.1, 2.0, 0.1)])[1],
    )
    monkeypatch.setattr(
        model_forensics,
        "profile_cross_attn_blocks_from_file",
        lambda path, fam, max_blocks=32: (file_calls.append(path), [])[1],
    )

    mock_pipe = object()
    rep = inspect_checkpoint(ckpt, profile_weights=True, pipe=mock_pipe, family_hint="anima")

    assert pipe_calls == [mock_pipe]
    assert file_calls == []
    assert len(rep.block_stats) == 1


def test_safetensors_file_profiling_respects_profile_weights_without_pipe(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """File-based profiling still runs when pipe is None and profile_weights=True, and skips when False."""
    ckpt = tmp_path / "anima_model.safetensors"
    _write_minimal_safetensors(ckpt)

    file_calls: list[Path] = []
    monkeypatch.setattr(
        model_forensics,
        "profile_cross_attn_blocks_from_file",
        lambda path, fam, max_blocks=32: (file_calls.append(path), [BlockWeightStat(0, "b0", 0.1, 0.1, 2.0, 0.1)])[1],
    )

    rep_disabled = inspect_checkpoint(ckpt, profile_weights=False, pipe=None, family_hint="anima")
    assert file_calls == []
    assert rep_disabled.block_stats == []

    rep_enabled = inspect_checkpoint(ckpt, profile_weights=True, pipe=None, family_hint="anima")
    assert file_calls == [ckpt]
    assert len(rep_enabled.block_stats) == 1


def test_gating_live_pipe_avoids_svd_and_is_significantly_faster(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify zero profiler/SVD calls when profile_weights=False and compare elapsed time vs un-gated profiling."""
    layers = _make_mock_layers(num_blocks=24, dim=192, seed=7)
    mock_pipe = _MockForensicsAdapter(layers)

    profile_calls = 0
    svd_calls = 0
    orig_profile = model_forensics.profile_cross_attn_blocks_from_pipe
    orig_svd = np.linalg.svd

    def counting_profile(pipe: Any, max_blocks: int = 32) -> list[BlockWeightStat]:
        nonlocal profile_calls
        profile_calls += 1
        return orig_profile(pipe, max_blocks=max_blocks)

    def counting_svd(a: Any, *args: Any, **kwargs: Any) -> Any:
        nonlocal svd_calls
        svd_calls += 1
        return orig_svd(a, *args, **kwargs)

    monkeypatch.setattr(model_forensics, "profile_cross_attn_blocks_from_pipe", counting_profile)
    monkeypatch.setattr(np.linalg, "svd", counting_svd)

    # Before-fix behavior (un-gated): live pipe profiling executes all block SVDs
    t0 = time.perf_counter()
    rep_ungated = inspect_checkpoint("active_model", profile_weights=True, pipe=mock_pipe, family_hint="anima")
    ungated_elapsed = time.perf_counter() - t0
    assert profile_calls == 1
    assert svd_calls == 24
    assert len(rep_ungated.block_stats) == 24

    # Reset counters and run after-fix gated path (profile_weights=False)
    profile_calls = 0
    svd_calls = 0
    t1 = time.perf_counter()
    rep_gated = inspect_checkpoint("active_model", profile_weights=False, pipe=mock_pipe, family_hint="anima")
    gated_elapsed = time.perf_counter() - t1

    assert profile_calls == 0
    assert svd_calls == 0
    assert rep_gated.block_stats == []
    assert rep_gated.slg_candidate_blocks == []
    assert gated_elapsed < ungated_elapsed
