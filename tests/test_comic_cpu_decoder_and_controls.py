"""Unit and headless Qt tests for Comic CPU decoder fallback and ComicTab controls."""
from __future__ import annotations

import os
import sys
import threading
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest
import torch
from PIL import Image
from PySide6.QtWidgets import QApplication, QFileDialog

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import magic_mirror
from native_runtime.consistent_char import run_consistent_cosmos_panels
from native_runtime.cosmos_dit import CosmosImageDiT
from native_runtime.tiny_cpu_decode import TieredTinyCPUDecoder
from tabs.comic_tab import ComicTab
from tabs.common import MAGIC_MIRROR_STYLE


class _StubCosmosDiT(CosmosImageDiT):
    """Minimal CosmosImageDiT stub with self-attention blocks for fast CPU tests."""

    def __init__(self, num_blocks: int = 8) -> None:
        torch.nn.Module.__init__(self)
        self.blocks = [SimpleNamespace(self_attn=SimpleNamespace(_shared_kv=None)) for _ in range(num_blocks)]

    def forward(self, x: torch.Tensor, t: torch.Tensor, context: torch.Tensor) -> torch.Tensor:  # type: ignore[override]
        return torch.zeros_like(x)


def _make_stub_facade(
    *,
    vae: Any = None,
    tae: Any = None,
    cpu_decode_default: bool = True,
    ensure_vae_fn: Any = None,
) -> SimpleNamespace:
    facade = SimpleNamespace(
        device=torch.device("cpu"),
        dtype=torch.float32,
        dit=_StubCosmosDiT(),
        text_encoder=torch.nn.Identity(),
        vae=vae,
        tae=tae,
        tae_path=None,
        cpu_decode_default=cpu_decode_default,
        cpu_decoder=TieredTinyCPUDecoder(family="wan21", tier="micro"),
        latent_fmt=SimpleNamespace(process_in=lambda x: x, process_out=lambda x: x),
        encode_prompt_cached=lambda _p: torch.zeros((1, 4, 8), dtype=torch.float32),
        _move_only=lambda _k: None,
        _module_on_gpu=lambda _m: False,
    )
    if ensure_vae_fn is not None:
        facade.ensure_vae_loaded = ensure_vae_fn
    return facade


@pytest.fixture(scope="module")
def qapp() -> QApplication:
    app = QApplication.instance()
    if app is None:
        app = QApplication([])
    app.setStyleSheet(MAGIC_MIRROR_STYLE)
    return app


def test_consistent_panels_cpu_mode_without_vae(monkeypatch: pytest.MonkeyPatch) -> None:
    """Text-only comic generation succeeds in CPU mode with facade.vae=None and emits tiny_cpu previews."""
    monkeypatch.delenv("MAGIC_MIRROR_CPU_DECODE", raising=False)
    facade = _make_stub_facade(vae=None, tae=None, cpu_decode_default=True)
    events: list[dict[str, Any]] = []
    meta: dict[str, Any] = {}

    pils = run_consistent_cosmos_panels(
        facade,
        panel_prompts=["hero portrait", "hero running", "hero jumping", "hero smiling"],
        character_prompt="comic hero",
        negative_prompt="",
        seeds=[11, 22, 33, 44],
        width=256,
        height=256,
        steps=4,
        cfg=1.0,
        consistency=0.65,
        preview_decoder="tiny_cpu",
        result_meta=meta,
        emit=events.append,
        run_id="cpu-comic-1",
    )

    assert len(pils) == 4
    assert all(isinstance(im, Image.Image) and im.size == (256, 256) for im in pils)
    assert meta["decoder"] == "tiny_cpu_micro"
    assert events
    assert all(ev.get("decoder") == "tiny_cpu_micro" for ev in events if ev.get("type") == "step")


def test_consistent_panels_reference_image_lazy_loads_vae_or_raises_clear_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Reference-image generation lazy-loads VAE via _ensure_facade_vae, or raises FileNotFoundError when absent."""
    monkeypatch.delenv("MAGIC_MIRROR_CPU_DECODE", raising=False)
    ref_img = Image.new("RGB", (256, 256), (120, 80, 200))

    # 1) Missing VAE raises actionable FileNotFoundError
    def _missing_vae(emit: Any = None) -> Any:
        raise FileNotFoundError(
            "Full Wan/Qwen VAE (qwen_image_vae.safetensors) is required for img2img encoding or Full VAE decode."
        )

    facade_missing = _make_stub_facade(vae=None, cpu_decode_default=True, ensure_vae_fn=_missing_vae)
    with pytest.raises(FileNotFoundError, match="qwen_image_vae.safetensors"):
        run_consistent_cosmos_panels(
            facade_missing,
            panel_prompts=["panel 1", "panel 2"],
            character_prompt="hero",
            negative_prompt="",
            seeds=[1, 2],
            width=256,
            height=256,
            steps=4,
            cfg=1.0,
            reference_pil=ref_img,
        )

    # 2) Available VAE is lazy-loaded cleanly for encoding while final decode still uses CPU decoder
    encode_calls = 0
    ensure_calls = 0

    class _FakeVAE:
        def encode(self, x: torch.Tensor) -> torch.Tensor:
            nonlocal encode_calls
            encode_calls += 1
            b, _c, t, h, w = x.shape
            return torch.zeros((b, 16, t, h // 8, w // 8), dtype=torch.float32)

        def decode_2d(self, z: torch.Tensor) -> torch.Tensor:
            raise AssertionError("Full VAE decode_2d should not be called when Tiny CPU Decode is active")

    fake_vae = _FakeVAE()
    facade_lazy = _make_stub_facade(vae=None, cpu_decode_default=True)

    def _lazy_load(emit: Any = None) -> Any:
        nonlocal ensure_calls
        ensure_calls += 1
        if emit:
            emit({"type": "status", "message": "Lazy-loading full VAE…"})
        facade_lazy.vae = fake_vae
        return fake_vae

    facade_lazy.ensure_vae_loaded = _lazy_load
    events: list[dict[str, Any]] = []
    meta: dict[str, Any] = {}

    pils = run_consistent_cosmos_panels(
        facade_lazy,
        panel_prompts=["panel 1", "panel 2"],
        character_prompt="hero",
        negative_prompt="",
        seeds=[3, 4],
        width=256,
        height=256,
        steps=4,
        cfg=1.0,
        reference_pil=ref_img,
        preview_decoder="tiny_cpu",
        result_meta=meta,
        emit=events.append,
    )

    assert ensure_calls == 1
    assert encode_calls == 1
    assert len(pils) == 2
    assert meta["decoder"] == "tiny_cpu_micro"
    assert any(ev.get("type") == "status" for ev in events)


def test_consistent_panels_full_vae_preserves_tae_preview_and_vae_decode(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """When Full VAE is selected, TAEW2.1 fast previews and WanVAE decode_2d are preserved."""
    monkeypatch.delenv("MAGIC_MIRROR_CPU_DECODE", raising=False)
    tae_calls = 0
    vae_decode_calls = 0

    class _FakeTAE:
        def decode_to_pils(self, lat: torch.Tensor) -> list[Image.Image]:
            nonlocal tae_calls
            tae_calls += 1
            return [Image.new("RGB", (256, 256), (10, 20, 30)) for _ in range(lat.shape[0])]

    class _FakeVAE:
        def decode_2d(self, z: torch.Tensor) -> torch.Tensor:
            nonlocal vae_decode_calls
            vae_decode_calls += 1
            b, _c, lh, lw = z.shape
            return torch.zeros((b, 3, lh * 8, lw * 8), dtype=torch.float32)

    facade = _make_stub_facade(vae=_FakeVAE(), tae=_FakeTAE(), cpu_decode_default=False)
    events: list[dict[str, Any]] = []
    meta: dict[str, Any] = {}

    pils = run_consistent_cosmos_panels(
        facade,
        panel_prompts=["panel 1", "panel 2"],
        character_prompt="hero",
        negative_prompt="",
        seeds=[10, 20],
        width=256,
        height=256,
        steps=4,
        cfg=1.0,
        preview_decoder="vae",
        result_meta=meta,
        emit=events.append,
    )

    assert len(pils) == 2
    assert tae_calls >= 1
    assert vae_decode_calls == 2
    assert meta["decoder"] == "vae"
    assert any(ev.get("decoder") == "taew21" for ev in events)


def test_worker_generate_comic_forwards_decoder_and_emits_actual_final_decoder(
    qapp: QApplication, monkeypatch: pytest.MonkeyPatch
) -> None:
    """MirrorWorker.generate_comic forwards preview_decoder and emits the real active decoder on stage='final'."""
    monkeypatch.delenv("MAGIC_MIRROR_CPU_DECODE", raising=False)
    from engine import DiffusionEngine

    facade = _make_stub_facade(vae=None, tae=None, cpu_decode_default=True)
    fake_engine = SimpleNamespace(
        pipe=facade,
        model_id="/tmp/cosmos.safetensors",
        generating=False,
        _cancel_event=threading.Event(),
    )
    fake_engine.generate_comic = DiffusionEngine.generate_comic.__get__(fake_engine)
    worker = magic_mirror.MirrorWorker(fake_engine, SimpleNamespace())  # type: ignore[arg-type]

    emitted: list[dict[str, Any]] = []
    errors: list[Any] = []
    worker.comic_ev.connect(emitted.append)
    worker.error.connect(errors.append)

    worker.generate_comic(
        {
            "run_id": "comic-worker-1",
            "model_id": "/tmp/cosmos.safetensors",
            "character_prompt": "hero",
            "panel_prompts": ["p1", "p2"],
            "negative_prompt": "",
            "seeds": [1, 2],
            "width": 256,
            "height": 256,
            "steps": 4,
            "cfg": 1.0,
            "consistency": 0.65,
            "style": "concat_rope",
            "preview_decoder": "tiny_cpu",
        }
    )

    assert not errors
    final_events = [ev for ev in emitted if ev.get("stage") == "final"]
    assert len(final_events) == 1
    assert final_events[0]["decoder"] == "tiny_cpu_micro"
    assert len(final_events[0]["pil_images"]) == 2


def test_comic_tab_decoder_selection_panel_reset_double_click_and_empty_load(
    qapp: QApplication, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify ComicTab combo_decoder, on_model_loaded, count reset, double-click save, and empty Load Model feedback."""
    tab = ComicTab(
        engine=SimpleNamespace(),
        local_assets={"models": [], "text_encoders": [], "vaes": []},
        model_settings={},
        save_settings_cb=lambda: None,
    )

    # 1) Empty Load Model emits toast and updates status instead of silently returning
    toasts: list[str] = []
    load_calls: list[Any] = []
    tab.toast_requested.connect(toasts.append)
    tab.load_model_requested.connect(lambda *args: load_calls.append(args))

    tab._on_load_clicked()
    assert not load_calls
    assert len(toasts) == 1
    assert "checkpoint" in toasts[0].lower() or "model" in toasts[0].lower()
    assert tab.lbl_status.text() == toasts[0]

    # 2) on_model_loaded auto-selects tiny_cpu when cpu_decode_default is True
    assert tab.combo_decoder.currentData() == "latent_rgb"
    tab.on_model_loaded({"cpu_decode_default": False})
    assert tab.combo_decoder.currentData() == "latent_rgb"
    tab.on_model_loaded({"cpu_decode_default": True})
    assert tab.combo_decoder.currentData() == "tiny_cpu"

    # Verify _on_generate_clicked forwards preview_decoder
    gen_payloads: list[dict[str, Any]] = []
    tab.generate_comic_requested.connect(gen_payloads.append)
    tab._on_generate_clicked()
    assert len(gen_payloads) == 1
    assert gen_payloads[0]["preview_decoder"] == "tiny_cpu"

    # 3) Double-clicking an empty tile does nothing (does not open save dialog)
    # Restore 4-panel grid (CPU-tiny default sets 1 panel on cpu_decode_default=True)
    idx_four = tab.combo_count.findData(4)
    assert idx_four >= 0
    tab.combo_count.setCurrentIndex(idx_four)
    save_dialog_calls: list[str] = []

    def _fake_save_dialog(_parent: Any, title: str, default_name: str, _filt: str) -> tuple[str, str]:
        save_dialog_calls.append(f"{title}:{default_name}")
        return "", ""

    monkeypatch.setattr(QFileDialog, "getSaveFileName", _fake_save_dialog)
    tab._tiles[1].double_clicked.emit(1)
    assert save_dialog_calls == []

    # 4) Populate finished panels via final comic event -> enables action buttons & shows decoder in status
    fake_imgs = [Image.new("RGB", (128, 128), (i * 40, 80, 120)) for i in range(4)]
    tab.handle_comic_event(
        {
            "type": "step",
            "step": 4,
            "total_steps": 4,
            "stage": "final",
            "decoder": "tiny_cpu_micro",
            "step_ms": 12,
            "pil_images": fake_imgs,
        }
    )
    assert len(tab._final_pils) == 4
    assert tab.btn_save_page.isEnabled() is True
    assert tab.btn_lock_sel.isEnabled() is True
    assert tab.btn_to_vid.isEnabled() is True
    assert "tiny_cpu_micro" in tab.lbl_status.text()

    # 5) Double-clicking a populated tile opens save dialog for that panel index
    tab._tiles[2].double_clicked.emit(2)
    assert len(save_dialog_calls) == 1
    assert save_dialog_calls[0].startswith("Save Panel 3:")
    assert "panel3" in save_dialog_calls[0].lower() or "panel_3" in save_dialog_calls[0].lower()
    assert save_dialog_calls[0].endswith(".png")

    # 6) Changing combo_count clears _final_pils and disables action buttons immediately
    idx_six = tab.combo_count.findData(6)
    assert idx_six >= 0
    tab.combo_count.setCurrentIndex(idx_six)
    assert tab._final_pils == []
    assert tab.btn_save_page.isEnabled() is False
    assert tab.btn_lock_sel.isEnabled() is False
    assert tab.btn_to_vid.isEnabled() is False
    assert len(tab._tiles) == 6

    # Double-clicking newly rebuilt empty tile does nothing
    save_dialog_calls.clear()
    tab._tiles[0].double_clicked.emit(0)
    assert save_dialog_calls == []
