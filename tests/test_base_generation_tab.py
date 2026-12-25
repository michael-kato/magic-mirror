"""Unit and smoke tests for BaseGenerationTab and the three generation tabs."""
from __future__ import annotations

import sys
import types
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock, patch

import pytest
from PIL import Image


def _ensure_lightweight_ml_stubs() -> None:
    """Stub heavy ML modules only when torch is unavailable so tests run with PySide6 alone."""
    try:
        import torch  # noqa: F401
        return
    except ImportError:
        pass

    if "prompt_probe" not in sys.modules:
        pp = types.ModuleType("prompt_probe")

        def _get_family_presets(family: str) -> dict[str, Any]:
            if family == "cosmos_video":
                return {
                    "default_negative": "static video, blurry",
                    "negative_presets": [
                        ("Clean Motion", "static video, blurry, jittery"),
                        ("Sharp Detail", "low resolution, artifacts"),
                    ],
                    "motion_presets": [],
                }
            if family == "cosmos_image":
                return {
                    "default_negative": "deformed, blurry",
                    "negative_presets": [
                        ("Clean Ink", "blurry, muddy"),
                        ("Crisp Portrait", "extra limbs, distorted"),
                    ],
                    "motion_presets": [],
                }
            return {
                "default_negative": "generic bad quality",
                "negative_presets": [("Generic Clean", "bad quality, noise")],
                "motion_presets": [],
            }

        pp.get_family_presets = _get_family_presets  # type: ignore[attr-defined]
        sys.modules["prompt_probe"] = pp

    if "native_runtime" not in sys.modules:
        nr = types.ModuleType("native_runtime")
        nr.__path__ = []  # type: ignore[attr-defined]
        sys.modules["native_runtime"] = nr

    if "native_runtime.backend" not in sys.modules:
        nb = types.ModuleType("native_runtime.backend")

        def _classify_local_model(path: Path) -> dict[str, Any]:
            return {"id": str(path), "name": path.stem, "family": "cosmos_image", "modality": "image"}

        nb.classify_local_model = _classify_local_model  # type: ignore[attr-defined]
        sys.modules["native_runtime.backend"] = nb

    if "native_runtime.consistent_char" not in sys.modules:
        cc = types.ModuleType("native_runtime.consistent_char")
        cc.compose_comic_page = lambda imgs, cols=2, labels=None: imgs[0]  # type: ignore[attr-defined]
        sys.modules["native_runtime.consistent_char"] = cc

    for mod_name in ("brain3d", "xray", "resource_guard", "model_forensics", "model_atlas", "reverse_lens"):
        if mod_name not in sys.modules:
            m = types.ModuleType(mod_name)
            if mod_name == "brain3d":
                from PySide6.QtWidgets import QWidget

                m.CAT_LABELS = {}  # type: ignore[attr-defined]
                m.Embedding3DCanvas = QWidget  # type: ignore[attr-defined]
                m._friendly_layer_label = lambda x: str(x)  # type: ignore[attr-defined]
            elif mod_name == "xray":
                class _DummyRule:
                    def __init__(self, **kw: Any) -> None:
                        self.__dict__.update(kw)

                m.SuppressionRule = _DummyRule  # type: ignore[attr-defined]
                m.ConceptXRayResult = object  # type: ignore[attr-defined]
            elif mod_name == "resource_guard":
                m.ResourceGuard = object  # type: ignore[attr-defined]
                m.ResourceSnapshot = object  # type: ignore[attr-defined]
                m.SafetyLimits = object  # type: ignore[attr-defined]
            elif mod_name == "model_forensics":
                m.inspect_checkpoint = lambda *_a, **_kw: None  # type: ignore[attr-defined]
            elif mod_name == "model_atlas":
                m.EmbeddingAtlas = object  # type: ignore[attr-defined]
                m.clear_snippet_cache = lambda: 0  # type: ignore[attr-defined]
                m.get_cache_stats = lambda: {"count": 0, "bytes": 0}  # type: ignore[attr-defined]
            elif mod_name == "reverse_lens":
                m.ConceptGalaxyLayout = object  # type: ignore[attr-defined]
                m.HeadDictionaryEntry = object  # type: ignore[attr-defined]
                m.ModelDictionaryResult = object  # type: ignore[attr-defined]
            sys.modules[mod_name] = m


_ensure_lightweight_ml_stubs()

from PySide6.QtWidgets import QApplication, QFileDialog  # noqa: E402

from tabs.comic_tab import ComicTab  # noqa: E402
from tabs.common import BaseGenerationTab, BaseWorkspaceTab  # noqa: E402
from tabs.image_tab import ImageGenTab  # noqa: E402
from tabs.labs_tab import LabsTab  # noqa: E402
from tabs.model_viewer_tab import ModelViewerTab  # noqa: E402
from tabs.sculpt_tab import SculptTab  # noqa: E402
from tabs.video_tab import VideoGenTab  # noqa: E402


@pytest.fixture(scope="session")
def qapp() -> QApplication:
    app = QApplication.instance()
    if app is None:
        app = QApplication([])
    return app


def _sample_assets() -> dict[str, Any]:
    return {
        "models": [
            {
                "id": "vid_wan",
                "name": "Wan 2.1 Video",
                "family": "cosmos_video",
                "modality": "video",
                "default_frames": 17,
                "default_fps": 12,
                "default_steps": 20,
                "default_cfg": 5.5,
            },
            {
                "id": "img_sdxl",
                "name": "SDXL Base",
                "family": "custom",
                "modality": "image",
                "default_steps": 16,
                "default_cfg": 5.0,
            },
            {
                "id": "img_cosmos",
                "name": "Cosmos Image 2B",
                "family": "cosmos_image",
                "modality": "image",
                "default_steps": 12,
                "default_cfg": 4.0,
            },
        ],
        "text_encoders": [{"name": "Qwen3", "path": "/models/qwen3.safetensors"}],
        "vaes": [{"name": "WanVAE", "path": "/models/wan_vae.safetensors"}],
    }


def _make_tabs(qapp: QApplication) -> tuple[ImageGenTab, VideoGenTab, ComicTab]:
    engine = MagicMock()
    assets = _sample_assets()
    settings: dict[str, dict[str, Any]] = {}
    save_cb = MagicMock()
    return (
        ImageGenTab(engine, assets, settings, save_cb),
        VideoGenTab(engine, assets, settings, save_cb),
        ComicTab(engine, assets, settings, save_cb),
    )


def test_inheritance_hierarchy() -> None:
    assert issubclass(BaseGenerationTab, BaseWorkspaceTab)
    for cls in (ImageGenTab, VideoGenTab, ComicTab):
        assert issubclass(cls, BaseGenerationTab)
        assert issubclass(cls, BaseWorkspaceTab)

    for non_gen_cls in (LabsTab, ModelViewerTab, SculptTab):
        assert issubclass(non_gen_cls, BaseWorkspaceTab)
        assert not issubclass(non_gen_cls, BaseGenerationTab)


def test_no_duplicated_methods_in_generation_tabs() -> None:
    shared_methods = (
        "_populate_models",
        "selected_model_id",
        "_on_load_clicked",
        "_on_browse_model",
        "on_busy_changed",
        "_on_neg_preset_selected",
        "set_prompt",
        "append_prompt",
        "set_negative_prompt",
        "_on_lock_seed_toggled",
        "_on_step_scrub",
        "toggle_replay",
        "_toggle_replay",
        "_stop_replay",
        "_on_replay_tick",
    )
    for cls in (ImageGenTab, VideoGenTab, ComicTab):
        for method_name in shared_methods:
            assert method_name not in cls.__dict__, f"{cls.__name__} should inherit {method_name} from BaseGenerationTab"


def test_model_population_ordering_and_labels(qapp: QApplication) -> None:
    img_tab, vid_tab, comic_tab = _make_tabs(qapp)

    # ImageGenTab: image models first, then video models, no prefix
    img_ids = [img_tab.combo_model.itemData(i) for i in range(img_tab.combo_model.count())]
    img_labels = [img_tab.combo_model.itemText(i) for i in range(img_tab.combo_model.count())]
    assert img_ids == ["img_sdxl", "img_cosmos", "vid_wan"]
    assert img_labels == ["SDXL Base", "Cosmos Image 2B", "Wan 2.1 Video"]
    assert img_tab.selected_model_id() == "img_sdxl"

    # VideoGenTab: video models first, non-video models prefixed with "[Other] "
    vid_ids = [vid_tab.combo_model.itemData(i) for i in range(vid_tab.combo_model.count())]
    vid_labels = [vid_tab.combo_model.itemText(i) for i in range(vid_tab.combo_model.count())]
    assert vid_ids == ["vid_wan", "img_sdxl", "img_cosmos"]
    assert vid_labels == ["Wan 2.1 Video", "[Other] SDXL Base", "[Other] Cosmos Image 2B"]
    assert vid_tab.selected_model_id() == "vid_wan"

    # ComicTab: cosmos_image first, then other non-video models (video excluded)
    comic_ids = [comic_tab.combo_model.itemData(i) for i in range(comic_tab.combo_model.count())]
    comic_labels = [comic_tab.combo_model.itemText(i) for i in range(comic_tab.combo_model.count())]
    assert comic_ids == ["img_cosmos", "img_sdxl"]
    assert comic_labels == ["Cosmos Image 2B", "SDXL Base"]
    assert comic_tab.selected_model_id() == "img_cosmos"


def test_load_model_and_browse_model(qapp: QApplication) -> None:
    img_tab, vid_tab, comic_tab = _make_tabs(qapp)

    # Select explicit TE & VAE on image and video tabs
    img_tab.combo_te.setCurrentIndex(1)
    img_tab.combo_vae.setCurrentIndex(1)
    vid_tab.combo_te.setCurrentIndex(1)
    vid_tab.combo_vae.setCurrentIndex(1)

    img_loads: list[tuple[Any, ...]] = []
    vid_loads: list[tuple[Any, ...]] = []
    comic_loads: list[tuple[Any, ...]] = []
    img_tab.load_model_requested.connect(lambda *a: img_loads.append(a))
    vid_tab.load_model_requested.connect(lambda *a: vid_loads.append(a))
    comic_tab.load_model_requested.connect(lambda *a: comic_loads.append(a))

    img_tab._on_load_clicked()
    vid_tab._on_load_clicked()
    comic_tab._on_load_clicked()

    assert img_loads == [("img_sdxl", "auto", "/models/qwen3.safetensors", "/models/wan_vae.safetensors")]
    assert vid_loads == [("vid_wan", "auto", "/models/qwen3.safetensors", "/models/wan_vae.safetensors")]
    assert comic_loads == [("img_cosmos", "auto", None, None)]

    # Busy suppresses load emission
    img_tab.on_busy_changed(True)
    img_tab._on_load_clicked()
    assert len(img_loads) == 1

    # Browse model uses tab-specific dialog title and inserts at index 0
    with patch.object(QFileDialog, "getOpenFileName", return_value=("/models/custom_pick.safetensors", "")) as dlg:
        img_tab._on_browse_model()
        assert dlg.call_args.args[1] == "Choose Image Model"
        assert img_tab.selected_model_id() == "/models/custom_pick.safetensors"
        assert img_tab.combo_model.currentIndex() == 0

    with patch.object(QFileDialog, "getOpenFileName", return_value=("/models/vid_pick.safetensors", "")) as dlg:
        vid_tab._on_browse_model()
        assert dlg.call_args.args[1] == "Choose Video Model"
        assert vid_tab.selected_model_id() == "/models/vid_pick.safetensors"
        assert vid_tab.combo_model.currentIndex() == 0


def test_busy_state_toggling_and_image_live_regen(qapp: QApplication) -> None:
    img_tab, vid_tab, comic_tab = _make_tabs(qapp)

    cases = [
        (img_tab, "Generate", (img_tab.btn_load, img_tab.btn_browse, img_tab.btn_next_seeds, img_tab.btn_compare)),
        (vid_tab, "Generate Video", (vid_tab.btn_load, vid_tab.btn_browse, vid_tab.btn_next, vid_tab.btn_mp4, vid_tab.btn_gif)),
        (comic_tab, "Generate Panels", (comic_tab.btn_load, comic_tab.btn_presets)),
    ]

    for tab, idle_label, disabled_widgets in cases:
        tab.on_busy_changed(True)
        assert tab._busy is True
        assert tab.btn_gen.text() == "Stop"
        assert tab.btn_gen.objectName() == "StopBtn"
        for w in disabled_widgets:
            assert not w.isEnabled()

        tab.on_busy_changed(False)
        assert tab._busy is False
        assert tab.btn_gen.text() == idle_label
        assert tab.btn_gen.objectName() == "PrimaryBtn"
        for w in disabled_widgets:
            assert w.isEnabled()

    # ImageGenTab pending live regen fires when returning to idle in live mode
    generated: list[Any] = []
    img_tab.generate_requested.connect(generated.append)
    img_tab.set_prompt("bioluminescent reef")
    img_tab.btn_live_mode.setChecked(True)
    img_tab._pending_live_regen = True
    img_tab.on_busy_changed(False)
    assert img_tab._pending_live_regen is False
    assert len(generated) == 1


def test_negative_presets_and_prompt_helpers(qapp: QApplication) -> None:
    img_tab, vid_tab, _ = _make_tabs(qapp)

    # Initial auto-seed happened on population
    assert img_tab.edit_neg.text() == "generic bad quality"
    assert vid_tab.edit_neg.text() == "static video, blurry"

    # Switching model updates auto-seeded negative prompt when it still matches _last_auto_neg
    img_tab.combo_model.setCurrentIndex(1)  # img_cosmos -> cosmos_image
    assert img_tab.edit_neg.text() == "deformed, blurry"
    assert img_tab.combo_neg_preset.count() == 3  # placeholder + 2 presets

    # User custom negative prompt is NOT overwritten on model switch
    img_tab.edit_neg.setText("user custom avoid")
    img_tab.combo_model.setCurrentIndex(0)
    assert img_tab.edit_neg.text() == "user custom avoid"

    # Selecting a negative preset updates edit_neg and emits toast
    toasts: list[str] = []
    vid_tab.toast_requested.connect(toasts.append)
    vid_tab.combo_neg_preset.setCurrentIndex(1)
    assert vid_tab.edit_neg.text() == "static video, blurry, jittery"
    assert toasts[-1] == "Applied negative preset: Clean Motion"

    # Prompt helpers
    img_tab.set_prompt("neon alley")
    assert img_tab.edit_prompt.text() == "neon alley"
    img_tab.append_prompt("rainy night")
    assert img_tab.edit_prompt.text() == "neon alley, rainy night"
    img_tab.set_negative_prompt("lowres")
    assert img_tab.edit_neg.text() == "lowres"
    assert img_tab._last_auto_neg == "lowres"

    vid_tab.set_prompt("")
    vid_tab.append_prompt("gentle waves")
    assert vid_tab.edit_prompt.text() == "gentle waves"


def test_seed_locking(qapp: QApplication) -> None:
    img_tab, vid_tab, _ = _make_tabs(qapp)

    img_toasts: list[str] = []
    vid_toasts: list[str] = []
    img_tab.toast_requested.connect(img_toasts.append)
    vid_tab.toast_requested.connect(vid_toasts.append)

    # ImageGenTab locks selected tile's seed
    img_tab._active_seeds = [111, 222, 333]
    img_tab._selected_tile = 1
    img_tab.btn_lock_seed.setChecked(True)
    assert img_tab.spin_seed.value() == 222
    assert img_tab.btn_lock_seed.text() == "🔒 Seed"
    assert img_toasts[-1] == "Locked seed 222"

    img_tab.btn_lock_seed.setChecked(False)
    assert img_tab.spin_seed.value() == -1
    assert img_tab.btn_lock_seed.text() == "🔓 Seed"

    # VideoGenTab locks active seed[0] with video-specific toast prefix
    vid_tab._active_seeds = [9876]
    vid_tab.btn_lock_seed.setChecked(True)
    assert vid_tab.spin_seed.value() == 9876
    assert vid_tab.btn_lock_seed.text() == "🔒 Seed"
    assert vid_toasts[-1] == "Locked video seed 9876"

    vid_tab.btn_lock_seed.setChecked(False)
    assert vid_tab.spin_seed.value() == -1
    assert vid_tab.btn_lock_seed.text() == "🔓 Seed"


def test_step_replay_controller(qapp: QApplication) -> None:
    img_tab, vid_tab, comic_tab = _make_tabs(qapp)

    assert img_tab._replay_timer is not None and img_tab._replay_timer.interval() == 180
    assert vid_tab._replay_timer is not None and vid_tab._replay_timer.interval() == 200
    assert comic_tab._replay_timer is None

    frame = Image.new("RGB", (32, 32), (20, 40, 80))

    for tab, idle_label in ((img_tab, "▶ Replay"), (vid_tab, "▶ Replay Steps")):
        tab.handle_stream_event({"type": "run_start", "run_id": "r1", "grid": 1, "seeds": [42]})
        tab.handle_stream_event({"type": "step", "step": 1, "total_steps": 2, "stage": "x0", "pil_images": [frame]})
        tab.handle_stream_event({"type": "step", "step": 2, "total_steps": 2, "stage": "final", "pil_images": [frame]})

        assert len(tab._history) == 2
        assert tab.slider_step.maximum() == 1
        assert tab.slider_step.value() == 1
        assert tab._step_idx == 1

        # Start replay from end wraps to step 0 on first tick
        tab.toggle_replay()
        assert tab._replay_timer.isActive()
        assert tab.btn_replay.text() == "⏸ Pause"

        tab._on_replay_tick()
        assert tab._step_idx == 0
        assert tab.slider_step.value() == 0

        tab._on_replay_tick()
        assert tab._step_idx == 1
        assert tab.slider_step.value() == 1

        # Next tick reaches end and stops replay with exact idle label
        tab._on_replay_tick()
        assert not tab._replay_timer.isActive()
        assert tab.btn_replay.text() == idle_label

        # Scrubbing while playing stops replay
        tab.toggle_replay()
        assert tab._replay_timer.isActive()
        tab._on_step_scrub(0)
        assert not tab._replay_timer.isActive()
        assert tab.btn_replay.text() == idle_label
        assert tab._step_idx == 0

        # stop_timers stops replay cleanly
        tab.toggle_replay()
        assert tab._replay_timer.isActive()
        tab.stop_timers()
        assert not tab._replay_timer.isActive()
