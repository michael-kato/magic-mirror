"""Dedicated Negative Sculpt / LoRA workspace tab."""
from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QDoubleSpinBox,
    QFileDialog,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QPushButton,
    QSlider,
    QSpinBox,
    QVBoxLayout,
)

from backend_contracts import resolve_sculpt_capability
from error_recovery import RecoveryOperation, map_exception_to_recovery
from hosted_backend import HostedPipelineFacade, is_hosted_status
from native_runtime.nano_flow import is_builtin_model_id
from xray import NegativeLoRASculptor, SuppressionRule

from .common import BaseWorkspaceTab, WorkspaceTabId
from .export_service import CATEGORY_LORAS, ExportNameSpec, build_export_path, get_export_dir, set_export_dir


class SculptTab(BaseWorkspaceTab):
    """Manage closed-form Negative Concept LoRA rules and strictly-negative attention head dampening."""

    tab_id = WorkspaceTabId.SCULPT
    tab_title = "Negative Sculpt"

    rebuild_requested = Signal()
    save_lora_requested = Signal(str)
    load_lora_requested = Signal(str)
    compare_in_image_requested = Signal()
    add_rule_requested = Signal(object)
    remove_rule_requested = Signal(int)
    clear_rules_requested = Signal()
    reset_heads_requested = Signal()
    global_scale_changed = Signal(float)
    sculpt_changed = Signal()

    _HOSTED_SCULPT_TOOLTIP = (
        "Negative Sculpt and LoRA editing require a local model — "
        "download a local model via '⬇ Get Models'."
    )

    def __init__(self, engine: Any, parent: Any = None) -> None:
        super().__init__(parent)
        self.engine = engine
        self._busy = False
        self._is_hosted = False
        self._is_builtin = False
        self._has_status_caps = False
        self._supports_sculpt = True
        self._sculpt_reason = ""
        self._build_ui()
        self.refresh_view()

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(6, 6, 6, 6)
        root.setSpacing(10)

        # 1) Add Suppression Rule Card
        add_card = QFrame()
        add_card.setObjectName("SectionCard")
        al = QGridLayout(add_card)
        al.setContentsMargins(14, 12, 14, 12)
        al.setSpacing(8)

        hdr = QLabel("Closed-Form Negative Concept LoRA — Subtract Concepts Without Training")
        hdr.setObjectName("SectionTitle")
        al.addWidget(hdr, 0, 0, 1, 6)

        self.edit_erase = QLineEdit()
        self.edit_erase.setAccessibleName("Concepts to erase")
        self.edit_erase.setPlaceholderText("Concept(s) to erase (e.g. watermark, text, blurry, fog)")
        self.edit_target = QLineEdit()
        self.edit_target.setAccessibleName("Smooth toward safe neighbor concept")
        self.edit_target.setPlaceholderText("Optional: smooth toward safe neighbor (leave blank for neutral)")
        self.edit_preserve = QLineEdit()
        self.edit_preserve.setAccessibleName("Concepts to preserve")
        self.edit_preserve.setPlaceholderText("Optional: lock concepts in place (e.g. face, eyes, sunset)")

        self.spin_strength = QDoubleSpinBox()
        self.spin_strength.setAccessibleName("Suppression rule strength")
        self.spin_strength.setRange(0.1, 1.5)
        self.spin_strength.setSingleStep(0.1)
        self.spin_strength.setValue(1.0)

        self.spin_rank = QSpinBox()
        self.spin_rank.setAccessibleName("Suppression LoRA rank")
        self.spin_rank.setRange(2, 32)
        self.spin_rank.setValue(8)

        self.btn_add = QPushButton("Add && Apply Rule")
        self.btn_add.setObjectName("EraseBtn")
        self.btn_add.setAccessibleName("Add and apply suppression rule")
        self.btn_add.clicked.connect(self._on_add_rule)

        lbl_erase = QLabel("Erase")
        lbl_erase.setBuddy(self.edit_erase)
        lbl_strength = QLabel("Strength")
        lbl_strength.setBuddy(self.spin_strength)
        lbl_target = QLabel("Smooth Toward")
        lbl_target.setBuddy(self.edit_target)
        lbl_rank = QLabel("Rank")
        lbl_rank.setBuddy(self.spin_rank)
        lbl_preserve = QLabel("Preserve")
        lbl_preserve.setBuddy(self.edit_preserve)

        al.addWidget(lbl_erase, 1, 0)
        al.addWidget(self.edit_erase, 1, 1, 1, 3)
        al.addWidget(lbl_strength, 1, 4)
        al.addWidget(self.spin_strength, 1, 5)

        al.addWidget(lbl_target, 2, 0)
        al.addWidget(self.edit_target, 2, 1, 1, 3)
        al.addWidget(lbl_rank, 2, 4)
        al.addWidget(self.spin_rank, 2, 5)

        al.addWidget(lbl_preserve, 3, 0)
        al.addWidget(self.edit_preserve, 3, 1, 1, 3)
        al.addWidget(self.btn_add, 3, 4, 1, 2)
        root.addWidget(add_card)

        # 2) Active Rules & Faded Heads Split
        mid = QHBoxLayout()
        mid.setSpacing(10)

        # Left: Active Concept Rules
        rules_card = QFrame()
        rules_card.setObjectName("SectionCard")
        rl = QVBoxLayout(rules_card)
        rl.setContentsMargins(12, 10, 12, 10)
        rl.setSpacing(8)
        r_hdr = QHBoxLayout()
        r_lbl = QLabel("Active Suppression Rules")
        r_lbl.setObjectName("SectionTitle")
        self.btn_remove_rule = QPushButton("Remove Selected")
        self.btn_remove_rule.setObjectName("GhostBtn")
        self.btn_remove_rule.setAccessibleName("Remove selected suppression rule")
        self.btn_remove_rule.clicked.connect(self._on_remove_selected)
        self.btn_clear_rules = QPushButton("Clear All")
        self.btn_clear_rules.setObjectName("GhostBtn")
        self.btn_clear_rules.setAccessibleName("Clear all suppression rules")
        self.btn_clear_rules.clicked.connect(self._on_clear_rules)
        r_hdr.addWidget(r_lbl)
        r_hdr.addStretch(1)
        r_hdr.addWidget(self.btn_remove_rule)
        r_hdr.addWidget(self.btn_clear_rules)
        rl.addLayout(r_hdr)

        self.list_rules = QListWidget()
        self.list_rules.setAccessibleName("Active suppression rules list")
        r_lbl.setBuddy(self.list_rules)
        rl.addWidget(self.list_rules, 1)
        mid.addWidget(rules_card, 3)

        # Right: Faded Attention Heads
        heads_card = QFrame()
        heads_card.setObjectName("SectionCard")
        hl = QVBoxLayout(heads_card)
        hl.setContentsMargins(12, 10, 12, 10)
        hl.setSpacing(8)
        h_hdr = QHBoxLayout()
        h_lbl = QLabel("Faded Attention Heads (From 3D Layers)")
        h_lbl.setObjectName("SectionTitle")
        self.btn_reset_heads = QPushButton("Restore All Heads")
        self.btn_reset_heads.setObjectName("GhostBtn")
        self.btn_reset_heads.setAccessibleName("Restore all faded attention heads")
        self.btn_reset_heads.clicked.connect(self._on_reset_heads)
        h_hdr.addWidget(h_lbl)
        h_hdr.addStretch(1)
        h_hdr.addWidget(self.btn_reset_heads)
        hl.addLayout(h_hdr)

        self.list_heads = QListWidget()
        self.list_heads.setAccessibleName("Faded attention heads list")
        h_lbl.setBuddy(self.list_heads)
        hl.addWidget(self.list_heads, 1)
        mid.addWidget(heads_card, 2)

        root.addLayout(mid, 1)

        # 3) Bottom LoRA Export / Global Scale Bar
        bar = QFrame()
        bar.setObjectName("BottomBar")
        bl = QHBoxLayout(bar)
        bl.setContentsMargins(12, 8, 12, 8)
        bl.setSpacing(10)

        self.lbl_scale = QLabel("Global Erase Strength: 100%")
        self.lbl_scale.setObjectName("MutedText")
        self.lbl_scale.setFixedWidth(168)
        self.slider_scale = QSlider(Qt.Orientation.Horizontal)
        self.slider_scale.setAccessibleName("Global erase strength percentage")
        self.slider_scale.setRange(0, 150)
        self.slider_scale.setValue(100)
        self.slider_scale.valueChanged.connect(self._on_scale_changed)
        self.lbl_scale.setBuddy(self.slider_scale)

        self.btn_rebuild = QPushButton("Rebuild LoRA")
        self.btn_rebuild.setObjectName("TealBtn")
        self.btn_rebuild.setAccessibleName("Rebuild Negative LoRA")
        self.btn_rebuild.clicked.connect(self._on_rebuild_clicked)

        self.btn_save = QPushButton("Export .safetensors…")
        self.btn_save.setObjectName("PrimaryBtn")
        self.btn_save.setAccessibleName("Export Negative LoRA safetensors")
        self.btn_save.clicked.connect(self._on_save_clicked)

        self.btn_load = QPushButton("Load .safetensors…")
        self.btn_load.setObjectName("GhostBtn")
        self.btn_load.setAccessibleName("Load Negative LoRA safetensors")
        self.btn_load.clicked.connect(self._on_load_clicked)

        self.btn_compare = QPushButton("Compare A/B → Image Tab")
        self.btn_compare.setObjectName("GhostBtn")
        self.btn_compare.setAccessibleName("Compare A/B in Image Tab")
        self.btn_compare.clicked.connect(self.compare_in_image_requested.emit)

        bl.addWidget(self.lbl_scale)
        bl.addWidget(self.slider_scale, 1)
        bl.addWidget(self.btn_rebuild)
        bl.addWidget(self.btn_load)
        bl.addWidget(self.btn_save)
        bl.addWidget(self.btn_compare)
        root.addWidget(bar)

        tab_chain = (
            self.edit_erase,
            self.spin_strength,
            self.edit_target,
            self.spin_rank,
            self.edit_preserve,
            self.btn_add,
            self.btn_remove_rule,
            self.btn_clear_rules,
            self.list_rules,
            self.btn_reset_heads,
            self.list_heads,
            self.slider_scale,
            self.btn_rebuild,
            self.btn_load,
            self.btn_save,
            self.btn_compare,
        )
        for first, second in zip(tab_chain, tab_chain[1:], strict=False):
            self.setTabOrder(first, second)

    def _is_hosted_active(self) -> bool:
        if self._is_hosted:
            return True
        pipe = getattr(self.engine, "pipe", None)
        return isinstance(pipe, HostedPipelineFacade) or getattr(pipe, "is_hosted", False) is True

    def _resolve_active_sculpt_capability(self) -> tuple[bool, str]:
        if not self._supports_sculpt:
            return False, self._sculpt_reason or self._HOSTED_SCULPT_TOOLTIP
        pipe = getattr(self.engine, "pipe", None)
        if self._has_status_caps:
            if pipe is not None:
                supported, reason = resolve_sculpt_capability(None, pipe=pipe)
                if not supported:
                    return False, reason
            return True, ""
        caps = getattr(self.engine, "capabilities", None)
        mid = getattr(self.engine, "model_id", None)
        if pipe is not None or isinstance(caps, Mapping):
            supported, reason = resolve_sculpt_capability(
                caps if isinstance(caps, Mapping) else None,
                pipe=pipe,
                model_id=str(mid) if isinstance(mid, str) else None,
            )
            if not supported:
                return False, reason
        if self._is_hosted_active():
            return False, self._HOSTED_SCULPT_TOOLTIP
        return True, ""

    def _has_loaded_model(self) -> bool:
        if getattr(self.engine, "pipe", None) is None:
            return False
        supported, _reason = self._resolve_active_sculpt_capability()
        return supported

    def _update_model_guard_state(self) -> None:
        supported, reason = self._resolve_active_sculpt_capability()
        loaded = self._has_loaded_model()
        can_use = (not self._busy) and supported
        guarded_controls = (
            self.btn_add,
            self.btn_remove_rule,
            self.btn_clear_rules,
            self.btn_reset_heads,
            self.btn_rebuild,
            self.btn_save,
            self.btn_load,
            self.btn_compare,
            self.slider_scale,
        )
        for b in guarded_controls:
            b.setEnabled(can_use)

        if not supported:
            tip = reason or self._HOSTED_SCULPT_TOOLTIP
            for b in guarded_controls:
                b.setToolTip(tip)
        elif loaded:
            self.btn_add.setToolTip("Add a suppression rule and rebuild the Negative LoRA")
            self.btn_remove_rule.setToolTip("Remove the selected suppression rule")
            self.btn_clear_rules.setToolTip("Clear all suppression rules")
            self.btn_reset_heads.setToolTip("Reset all dampened attention heads to 100%")
            self.btn_rebuild.setToolTip("Rebuild the closed-form Negative LoRA for the active model")
            self.btn_load.setToolTip("Load a saved .safetensors Negative LoRA into the active model")
            self.btn_save.setToolTip("Save the active Negative LoRA to a .safetensors file")
            self.btn_compare.setToolTip("Compare Original vs Sculpted side-by-side in the Image tab")
            self.slider_scale.setToolTip("Adjust global Negative LoRA erase strength")
        else:
            tip = "Load a model from the Image or Video tab first (local model required) before sculpting or applying a Negative LoRA."
            for b in guarded_controls:
                b.setToolTip(tip)

    def on_model_loaded(self, status: dict[str, Any]) -> None:
        pipe = getattr(self.engine, "pipe", None)
        caps = status.get("capabilities") or {}
        mid = str(status.get("model_id") or "")
        self._is_hosted = is_hosted_status(status) or bool(getattr(pipe, "is_hosted", False))
        self._is_builtin = (
            bool(caps.get("is_builtin", False))
            or is_builtin_model_id(mid)
            or bool(getattr(pipe, "is_builtin", False))
        )
        self._has_status_caps = True
        self._supports_sculpt, self._sculpt_reason = resolve_sculpt_capability(
            status,
            pipe=pipe,
            model_id=mid,
        )
        self._update_model_guard_state()

    def on_model_unloaded(self, status: dict[str, Any] | None = None) -> None:
        self._is_hosted = False
        self.refresh_view()

    def on_busy_changed(self, busy: bool) -> None:
        self._busy = busy
        self._update_model_guard_state()

    def _sculptor_snapshot(self) -> dict[str, Any]:
        sc = getattr(self.engine, "sculptor", None)
        if sc is None:
            return {"rules": [], "head_scales": {}, "global_lora_scale": 1.0, "num_lora_modules": 0}
        if isinstance(sc, NegativeLoRASculptor):
            return sc.get_snapshot()
        lora_weights = getattr(sc, "lora_weights", None)
        return {
            "rules": list(getattr(sc, "rules", []) or []),
            "head_scales": dict(getattr(sc, "head_scales", {}) or {}),
            "global_lora_scale": float(getattr(sc, "global_lora_scale", 1.0)),
            "num_lora_modules": (
                len(lora_weights)
                if isinstance(lora_weights, Mapping)
                else int(getattr(sc, "num_lora_modules", 0) or 0)
            ),
        }

    def refresh_view(self) -> None:
        self._update_model_guard_state()
        snap = self._sculptor_snapshot()
        rules = snap["rules"]
        head_scales = snap["head_scales"]
        global_lora_scale = float(snap["global_lora_scale"])

        self.list_rules.clear()
        if not rules:
            it = QListWidgetItem("No suppression rules yet — add one above or click Erase in Model Viewer.")
            it.setFlags(Qt.ItemFlag.NoItemFlags)
            self.list_rules.addItem(it)
        else:
            for idx, r in enumerate(rules):
                name = r.label or r.erase or "carved SVD axis"
                extra = f" → {r.target}" if r.target else " (neutral)"
                pres = f" · keep [{r.preserve}]" if r.preserve else ""
                item = QListWidgetItem(f"{idx + 1}.  − {name}{extra}   (str {r.strength:.1f}, r={r.rank}){pres}")
                item.setData(Qt.ItemDataRole.UserRole, idx)
                self.list_rules.addItem(item)

        self.list_heads.clear()
        if not head_scales:
            it = QListWidgetItem("No attention heads faded — click any layer orb in 3D Layers to fade.")
            it.setFlags(Qt.ItemFlag.NoItemFlags)
            self.list_heads.addItem(it)
        else:
            for (li, hi), val in sorted(head_scales.items()):
                self.list_heads.addItem(QListWidgetItem(f"Layer {li + 1} · Head #{hi + 1}   →  {int(val * 100)}% strength"))

        pct = int(round(global_lora_scale * 100))
        self.slider_scale.blockSignals(True)
        self.slider_scale.setValue(max(0, min(150, pct)))
        self.slider_scale.blockSignals(False)
        self.lbl_scale.setText(f"Global Erase Strength: {pct}%")

    def _emit_model_required(self, operation: str = RecoveryOperation.REBUILD_LORA) -> None:
        supported, reason = self._resolve_active_sculpt_capability()
        if not supported:
            msg = reason or self._HOSTED_SCULPT_TOOLTIP
        else:
            msg = "Load a model first."
        info = map_exception_to_recovery(msg, operation=operation)
        self.recovery_requested.emit(info, None)

    def _on_rebuild_clicked(self) -> None:
        if not self._has_loaded_model():
            self._emit_model_required(RecoveryOperation.REBUILD_LORA)
            return
        self.rebuild_requested.emit()

    def _on_add_rule(self) -> None:
        if self._busy:
            return
        if not self._has_loaded_model():
            self._emit_model_required(RecoveryOperation.REBUILD_LORA)
            return
        erase = self.edit_erase.text().strip()
        if not erase:
            self.edit_erase.setFocus()
            return
        rule = SuppressionRule(
            erase=erase,
            target=self.edit_target.text().strip(),
            preserve=self.edit_preserve.text().strip(),
            strength=float(self.spin_strength.value()),
            rank=int(self.spin_rank.value()),
            enabled=True,
            label=erase,
        )
        self.edit_erase.clear()
        self.edit_target.clear()
        self.add_rule_requested.emit(rule)

    def _on_remove_selected(self) -> None:
        if self._busy or not self._sculptor_snapshot()["rules"]:
            return
        item = self.list_rules.currentItem()
        if item is None:
            return
        idx = item.data(Qt.ItemDataRole.UserRole)
        if idx is None or not isinstance(idx, int):
            return
        self.remove_rule_requested.emit(idx)

    def _on_clear_rules(self) -> None:
        if self._busy or not self._sculptor_snapshot()["rules"]:
            return
        self.clear_rules_requested.emit()

    def _on_reset_heads(self) -> None:
        if self._busy or not self._sculptor_snapshot()["head_scales"]:
            return
        self.reset_heads_requested.emit()

    def _on_scale_changed(self, val: int) -> None:
        self.lbl_scale.setText(f"Global Erase Strength: {val}%")
        if self._busy:
            return
        self.global_scale_changed.emit(val / 100.0)

    def _has_exportable_sculpt(self) -> bool:
        if getattr(self.engine, "sculptor", None) is None:
            return False
        snap = self._sculptor_snapshot()
        rules = snap.get("rules") or []
        has_active_rules = any(
            getattr(r, "enabled", True)
            and (str(getattr(r, "erase", "") or "").strip() or getattr(r, "axis_vector", None) is not None)
            for r in rules
        )
        if has_active_rules:
            return True
        if int(snap.get("num_lora_modules", 0) or 0) > 0:
            return True
        head_scales = snap.get("head_scales")
        if isinstance(head_scales, Mapping) and any(float(s) < 0.999 for s in head_scales.values()):
            return True
        return False

    def trigger_save(self) -> bool:
        self._on_save_clicked()
        return True

    def _on_save_clicked(self) -> None:
        if not self._has_loaded_model():
            self._emit_model_required("save_lora")
            return
        if not self._has_exportable_sculpt():
            info = map_exception_to_recovery(
                "No active Negative LoRA rules or shrunk attention heads to export.",
                operation="save_lora",
            )
            self.recovery_requested.emit(info, None)
            return
        model_stem = Path(str(getattr(self.engine, "model_id", "") or "")).stem
        rules = self._sculptor_snapshot()["rules"]
        rule_slug = ""
        if rules:
            first_rule = rules[0]
            rule_slug = (
                str(getattr(first_rule, "erase", "") or "").strip()
                or str(getattr(first_rule, "erase_text", "") or "").strip()
                or str(getattr(first_rule, "label", "") or "").strip()
            )
        slug_src = rule_slug or model_stem or "magic_mirror_negative"
        default_path = build_export_path(
            CATEGORY_LORAS,
            ExportNameSpec(
                slug_source=slug_src,
                ext="safetensors",
                fallback="magic_mirror_negative",
            ),
        )
        path, _ = QFileDialog.getSaveFileName(
            self, "Save Negative LoRA", default_path, "SafeTensors (*.safetensors)"
        )
        if path:
            set_export_dir(CATEGORY_LORAS, path)
            self.save_lora_requested.emit(path)

    def _on_load_clicked(self) -> None:
        if not self._has_loaded_model():
            self._emit_model_required("load_lora")
            return
        start_dir = str(get_export_dir(CATEGORY_LORAS))
        path, _ = QFileDialog.getOpenFileName(
            self, "Load Negative LoRA", start_dir, "SafeTensors (*.safetensors)"
        )
        if path:
            set_export_dir(CATEGORY_LORAS, path)
            self.load_lora_requested.emit(path)
