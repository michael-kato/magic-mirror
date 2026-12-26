"""Model Hub & Downloader Dialog — Free no-sign-up downloads and hosting site links."""
from __future__ import annotations

import threading
from pathlib import Path
from typing import Any

from PySide6.QtCore import Qt, QThread, QUrl, Signal
from PySide6.QtGui import QDesktopServices
from PySide6.QtWidgets import (
    QApplication,
    QComboBox,
    QDialog,
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from model_hub import (
    CURATED_FREE_MODELS,
    MODEL_HOSTING_SITES,
    DownloadCancelledError,
    DownloadTarget,
    check_disk_space,
    default_models_dir,
    execute_download,
    format_bytes,
    normalize_download_target,
    parse_size_label_bytes,
    resolve_curated_entry_path,
    sanitize_filename,
)
from native_runtime.backend import register_model_root
from tabs.common import MAGIC_MIRROR_STYLE, shutdown_qthread
from tabs.settings_store import AppSettingsStore, get_shared_settings_store

# Keep strong Python references to detached QThreads until Qt's finished signal fires
# so Python GC never destroys a QThread wrapper while its OS thread is still exiting.
_DETACHED_DOWNLOAD_THREADS: set[QThread] = set()


class _ModelDownloadThread(QThread):
    """Background worker thread streaming anonymous model downloads off the UI thread."""

    progress = Signal(int, str)       # (percent 0..100 or -1 indeterminate, status text)
    finished_ok = Signal(str)         # local saved file or folder path
    failed = Signal(str)              # plain-language error message
    cancelled = Signal()

    def __init__(
        self,
        target: DownloadTarget,
        dest_dir: Path,
        *,
        allow_patterns: list[str] | None = None,
        overwrite: bool = False,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._target = target
        self._dest_dir = Path(dest_dir)
        self._allow_patterns = allow_patterns
        self._overwrite = bool(overwrite)
        self._cancel_event = threading.Event()

    def cancel(self) -> None:
        self._cancel_event.set()

    def run(self) -> None:
        try:
            def _on_prog(done: int, total: int, msg: str) -> None:
                if total > 0:
                    pct = max(0, min(100, int(round(done * 100 / total))))
                else:
                    pct = -1
                self.progress.emit(pct, msg)

            dl_kwargs: dict[str, Any] = {
                "allow_patterns": self._allow_patterns,
                "cancel_event": self._cancel_event,
                "progress_cb": _on_prog,
            }
            if self._overwrite:
                dl_kwargs["overwrite"] = True
            saved = execute_download(
                self._target,
                self._dest_dir,
                **dl_kwargs,
            )
            self.finished_ok.emit(str(saved))
        except DownloadCancelledError:
            self.cancelled.emit()
        except Exception as exc:
            self.failed.emit(str(exc))


class ModelHubDialog(QDialog):
    """In-app free model downloader & directory of no-sign-up model hosting sites."""

    TAB_QUICK_DOWNLOAD = 0
    TAB_URL_DOWNLOAD = 1
    TAB_SITES = 2

    models_changed = Signal(str)        # emitted with newly downloaded path (or "" on manual rescan)
    use_hosted_requested = Signal(str)  # emitted with hosted model ID (e.g. "hosted:pollinations:flux")
    use_builtin_requested = Signal(str)  # emitted with built-in model ID (e.g. "builtin:nanoflow")

    def __init__(
        self,
        parent: QWidget | None = None,
        *,
        initial_tab: int = TAB_QUICK_DOWNLOAD,
        settings_store: AppSettingsStore | None = None,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle("Get Free Models & Hosting Links — Magic Mirror")
        self.resize(860, 660)
        self.setMinimumSize(720, 520)
        self.setStyleSheet(MAGIC_MIRROR_STYLE)

        self._settings_store: AppSettingsStore = (
            settings_store if settings_store is not None else get_shared_settings_store()
        )
        saved_dest = self._settings_store.get_model_hub_dest_dir()
        self._dest_root: Path = Path(saved_dest) if saved_dest else default_models_dir()
        self._dl_thread: _ModelDownloadThread | None = None
        self._dl_buttons: list[QPushButton] = []
        self._catalog_filter: str = "all"
        self._cancel_confirmed: bool = False

        self._build_ui()
        if 0 <= initial_tab < self.tabs.count():
            self.tabs.setCurrentIndex(initial_tab)

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(14, 12, 14, 12)
        root.setSpacing(10)

        # Header + Instant Free Hosted Cloud shortcut
        hdr = QFrame()
        hdr.setObjectName("TopBar")
        hl = QHBoxLayout(hdr)
        hl.setContentsMargins(14, 10, 14, 10)
        hl.setSpacing(10)

        title_col = QVBoxLayout()
        title_col.setSpacing(2)
        lbl_title = QLabel("⬇ Get Free Models & Free Hosted Cloud")
        lbl_title.setObjectName("CardTitle")
        self.lbl_header_sub = QLabel("")
        self.lbl_header_sub.setObjectName("CardSub")
        self.lbl_header_sub.setWordWrap(True)
        title_col.addWidget(lbl_title)
        title_col.addWidget(self.lbl_header_sub)

        self.btn_try_builtin = QPushButton("⚡ Use Built-in CPU (Offline)")
        self.btn_try_builtin.setObjectName("PrimaryBtn")
        self.btn_try_builtin.setToolTip(
            "Start generating immediately on CPU with Built-in NanoFlow (64–128px, 100% offline, zero downloads)"
        )
        self.btn_try_builtin.clicked.connect(self._on_use_builtin_clicked)

        self.btn_try_hosted = QPushButton("☁ Use Free Hosted Model")
        self.btn_try_hosted.setObjectName("TealBtn")
        self.btn_try_hosted.setAccessibleName("Use free hosted model")
        self.btn_try_hosted.setToolTip("Start generating immediately with Pollinations Flux (free, no sign-up)")
        self.btn_try_hosted.clicked.connect(self._on_use_hosted_clicked)

        hl.addLayout(title_col, 1)
        hl.addWidget(self.btn_try_builtin)
        hl.addWidget(self.btn_try_hosted)
        root.addWidget(hdr)

        # Tabs
        self.tabs = QTabWidget()
        self.tabs.setObjectName("MainTabs")
        self.tabs.setAccessibleName("Model Hub sections")
        self.tabs.addTab(self._build_quick_download_tab(), "📦 Quick Download (Free)")
        self.tabs.addTab(self._build_url_download_tab(), "🔗 Paste URL / Repo ID")
        self.tabs.addTab(self._build_sites_tab(), "🌐 Free Hosting Sites")
        root.addWidget(self.tabs, 1)

        # Download Progress & Action Footer
        footer = QFrame()
        footer.setObjectName("BottomBar")
        fl = QVBoxLayout(footer)
        fl.setContentsMargins(12, 8, 12, 8)
        fl.setSpacing(6)

        prog_row = QHBoxLayout()
        prog_row.setSpacing(8)
        self.lbl_dl_status = QLabel(f"Models folder: {self._dest_root}")
        self.lbl_dl_status.setObjectName("MutedText")
        self.lbl_dl_status.setWordWrap(True)

        self.btn_cancel_dl = QPushButton("Cancel Download")
        self.btn_cancel_dl.setObjectName("StopBtn")
        self.btn_cancel_dl.setAccessibleName("Cancel active model download")
        self.btn_cancel_dl.setVisible(False)
        self.btn_cancel_dl.clicked.connect(self._on_cancel_download)

        self.btn_open_folder = QPushButton("📂 Open Models Folder")
        self.btn_open_folder.setObjectName("GhostBtn")
        self.btn_open_folder.setAccessibleName("Open local models folder")
        self.btn_open_folder.clicked.connect(self._on_open_models_folder)

        self.btn_rescan = QPushButton("🔄 Rescan Local")
        self.btn_rescan.setObjectName("GhostBtn")
        self.btn_rescan.setAccessibleName("Rescan local model folders")
        self.btn_rescan.clicked.connect(self._on_rescan_clicked)

        self.btn_close = QPushButton("Close")
        self.btn_close.setObjectName("GhostBtn")
        self.btn_close.setAccessibleName("Close Model Hub")
        self.btn_close.clicked.connect(self.accept)

        prog_row.addWidget(self.lbl_dl_status, 1)
        prog_row.addWidget(self.btn_cancel_dl)
        prog_row.addWidget(self.btn_open_folder)
        prog_row.addWidget(self.btn_rescan)
        prog_row.addWidget(self.btn_close)
        fl.addLayout(prog_row)

        self.progress_bar = QProgressBar()
        self.progress_bar.setAccessibleName("Model download progress")
        self.progress_bar.setRange(0, 100)
        self.progress_bar.setValue(0)
        self.progress_bar.setFixedHeight(10)
        self.progress_bar.setTextVisible(False)
        self.progress_bar.setVisible(False)
        fl.addWidget(self.progress_bar)

        root.addWidget(footer)
        self._refresh_dest_labels()

    # ------------------------------------------------------------------
    # Tab 1: Quick Download Curated Un-Gated Models
    # ------------------------------------------------------------------

    def _build_quick_download_tab(self) -> QWidget:
        page = QWidget()
        lay = QVBoxLayout(page)
        lay.setContentsMargins(6, 8, 6, 4)
        lay.setSpacing(8)

        # Filter + Destination folder bar
        top_row = QHBoxLayout()
        top_row.setSpacing(6)

        self._filter_btns: dict[str, QPushButton] = {}
        for key, label, acc_name in (
            ("all", "All Models", "Filter all models"),
            ("image", "🖼 Image", "Filter image models"),
            ("video", "🎬 Video", "Filter video models"),
        ):
            btn = QPushButton(label)
            btn.setObjectName("ChipBtn")
            btn.setAccessibleName(acc_name)
            btn.setCheckable(True)
            btn.setChecked(key == "all")
            btn.clicked.connect(lambda _c=False, k=key: self._set_catalog_filter(k))
            self._filter_btns[key] = btn
            top_row.addWidget(btn)

        top_row.addStretch(1)
        lbl_dest = QLabel("Save to:")
        lbl_dest.setObjectName("MutedText")
        self.edit_dest_dir = QLineEdit(str(self._dest_root))
        self.edit_dest_dir.setAccessibleName("Models download destination folder")
        self.edit_dest_dir.setReadOnly(True)
        self.edit_dest_dir.setMinimumWidth(220)
        lbl_dest.setBuddy(self.edit_dest_dir)
        btn_pick_dest = QPushButton("Change…")
        btn_pick_dest.setObjectName("GhostBtn")
        btn_pick_dest.setAccessibleName("Change models download folder")
        btn_pick_dest.clicked.connect(self._on_pick_dest_dir)

        top_row.addWidget(lbl_dest)
        top_row.addWidget(self.edit_dest_dir)
        top_row.addWidget(btn_pick_dest)
        lay.addLayout(top_row)

        self._catalog_scroll = QScrollArea()
        self._catalog_scroll.setWidgetResizable(True)
        self._catalog_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self._catalog_box = QWidget()
        self._catalog_lay = QVBoxLayout(self._catalog_box)
        self._catalog_lay.setContentsMargins(2, 2, 6, 2)
        self._catalog_lay.setSpacing(8)
        self._catalog_scroll.setWidget(self._catalog_box)
        lay.addWidget(self._catalog_scroll, 1)

        self._rebuild_catalog_cards()
        return page

    def _set_catalog_filter(self, key: str) -> None:
        self._catalog_filter = key
        for k, b in self._filter_btns.items():
            b.blockSignals(True)
            b.setChecked(k == key)
            b.blockSignals(False)
        self._rebuild_catalog_cards()

    def _rebuild_catalog_cards(self, *, busy: bool | None = None) -> None:
        while self._catalog_lay.count():
            item = self._catalog_lay.takeAt(0)
            w = item.widget()
            if w is not None:
                w.setParent(None)
                w.deleteLater()
        self._dl_buttons = [b for b in self._dl_buttons if b is self.btn_url_download] if hasattr(self, "btn_url_download") else []

        if busy is None:
            busy = self._is_downloading()
        for entry in CURATED_FREE_MODELS:
            if self._catalog_filter != "all" and entry.get("modality") != self._catalog_filter:
                continue
            installed = resolve_curated_entry_path(entry, self._dest_root).exists()
            card = QFrame()
            card.setObjectName("MetaCard")
            cl = QHBoxLayout(card)
            cl.setContentsMargins(12, 10, 12, 10)
            cl.setSpacing(10)

            info_col = QVBoxLayout()
            info_col.setSpacing(3)

            title_row = QHBoxLayout()
            title_row.setSpacing(6)
            mod_icon = "🎬" if entry.get("modality") == "video" else "🖼"
            name_lbl = QLabel(f"{mod_icon} {entry['name']}")
            name_lbl.setObjectName("CardTitle")
            title_row.addWidget(name_lbl)
            if installed:
                installed_badge = QLabel("✓ Installed")
                installed_badge.setObjectName("StatusPill")
                title_row.addWidget(installed_badge)
            title_row.addStretch(1)

            meta_lbl = QLabel(
                f"{entry.get('host', 'Hugging Face')} · {entry.get('size_label', '')} · Free · No Sign-Up"
            )
            meta_lbl.setObjectName("MutedText")

            desc_lbl = QLabel(str(entry.get("description") or ""))
            desc_lbl.setObjectName("CardSub")
            desc_lbl.setWordWrap(True)

            info_col.addLayout(title_row)
            info_col.addWidget(meta_lbl)
            info_col.addWidget(desc_lbl)

            btn_col = QVBoxLayout()
            btn_col.setSpacing(6)
            if installed:
                btn_dl = QPushButton("↻ Re-download")
                btn_dl.setObjectName("GhostBtn")
                btn_dl.setAccessibleName(f"Re-download {entry['name']}")
            else:
                btn_dl = QPushButton("⬇ Download")
                btn_dl.setObjectName("PrimaryBtn")
                btn_dl.setAccessibleName(f"Download {entry['name']}")
            btn_dl.setMinimumWidth(116)
            btn_dl.setEnabled(not busy)
            btn_dl.clicked.connect(lambda _c=False, e=entry: self._start_curated_download(e))
            self._dl_buttons.append(btn_dl)

            btn_open = QPushButton("Open Page ↗")
            btn_open.setObjectName("GhostBtn")
            btn_open.setAccessibleName(f"Open model page for {entry['name']}")
            btn_open.setMinimumWidth(116)
            page_url = str(entry.get("page_url", ""))
            btn_open.clicked.connect(lambda _c=False, u=page_url: self._open_url(u))

            btn_col.addWidget(btn_dl)
            btn_col.addWidget(btn_open)
            btn_col.addStretch(1)

            cl.addLayout(info_col, 1)
            cl.addLayout(btn_col)
            self._catalog_lay.addWidget(card)

        self._catalog_lay.addStretch(1)

    # ------------------------------------------------------------------
    # Tab 2: Paste Any URL or Hugging Face Repo ID
    # ------------------------------------------------------------------

    def _build_url_download_tab(self) -> QWidget:
        page = QWidget()
        lay = QVBoxLayout(page)
        lay.setContentsMargins(10, 12, 10, 8)
        lay.setSpacing(10)

        intro = QLabel(
            "Paste a Hugging Face repo ID (e.g. <code>stabilityai/sd-turbo</code>), a Hugging Face "
            "<code>/blob/</code> or <code>/resolve/</code> file link, a ModelScope link, or any direct "
            "public <code>.safetensors</code> / <code>.ckpt</code> / <code>.gguf</code> download URL "
            "(Civitai, OpenModelDB, GitHub Releases, etc.). No account or API token required."
        )
        intro.setObjectName("CardSub")
        intro.setTextFormat(Qt.TextFormat.RichText)
        intro.setWordWrap(True)
        lay.addWidget(intro)

        card = QFrame()
        card.setObjectName("MetaCard")
        fl = QVBoxLayout(card)
        fl.setContentsMargins(14, 12, 14, 12)
        fl.setSpacing(8)

        lbl_url = QLabel("Model URL or Hugging Face Repo ID")
        lbl_url.setObjectName("SectionTitle")
        self.edit_url_input = QLineEdit()
        self.edit_url_input.setAccessibleName("Model URL or Hugging Face repository ID")
        self.edit_url_input.setPlaceholderText(
            "e.g. stabilityai/sd-turbo  or  https://huggingface.co/.../resolve/main/model.safetensors"
        )
        self.edit_url_input.textChanged.connect(self._update_url_preview)
        lbl_url.setBuddy(self.edit_url_input)

        lbl_file = QLabel("Optional File Path inside Repo (leave blank to download full Diffusers repo or direct URL)")
        lbl_file.setObjectName("MutedText")
        self.edit_url_filename = QLineEdit()
        self.edit_url_filename.setAccessibleName("Optional file path inside repository")
        self.edit_url_filename.setPlaceholderText("Optional: e.g. sd_xl_turbo_1.0_fp16.safetensors")
        self.edit_url_filename.textChanged.connect(self._update_url_preview)
        lbl_file.setBuddy(self.edit_url_filename)

        dest_row = QHBoxLayout()
        dest_row.setSpacing(8)
        lbl_sub = QLabel("Destination Subfolder")
        lbl_sub.setObjectName("MutedText")
        self._url_subdir_specs: tuple[tuple[str, str], ...] = (
            ("", "(Diffusers repos & general models)"),
            ("checkpoints", "(SD 1.5 / SDXL checkpoints)"),
            ("diffusion_models", "(Cosmos / Wan / Flux DiTs)"),
            ("text_encoders", "(Qwen / UMT5 / CLIP)"),
            ("vae", "(VAE files)"),
        )
        self.combo_url_subdir = QComboBox()
        self.combo_url_subdir.setAccessibleName("Destination subfolder for downloaded model")
        for subdir, _desc in self._url_subdir_specs:
            self.combo_url_subdir.addItem("", subdir)
        self._refresh_url_subdir_labels()
        lbl_sub.setBuddy(self.combo_url_subdir)
        dest_row.addWidget(lbl_sub)
        dest_row.addWidget(self.combo_url_subdir, 1)

        self.lbl_url_preview = QLabel("Paste a URL or repo ID above to preview the resolved download target.")
        self.lbl_url_preview.setObjectName("MutedText")
        self.lbl_url_preview.setWordWrap(True)

        action_row = QHBoxLayout()
        action_row.addStretch(1)
        self.btn_url_download = QPushButton("⬇ Download to Local Models")
        self.btn_url_download.setObjectName("PrimaryBtn")
        self.btn_url_download.setAccessibleName("Download model from URL to local models")
        self.btn_url_download.clicked.connect(self._start_url_download)
        self._dl_buttons.append(self.btn_url_download)
        action_row.addWidget(self.btn_url_download)

        fl.addWidget(lbl_url)
        fl.addWidget(self.edit_url_input)
        fl.addWidget(lbl_file)
        fl.addWidget(self.edit_url_filename)
        fl.addLayout(dest_row)
        fl.addWidget(self.lbl_url_preview)
        fl.addLayout(action_row)
        lay.addWidget(card)
        lay.addStretch(1)
        return page

    def _display_dest_root(self) -> str:
        try:
            rel = self._dest_root.resolve(strict=False).relative_to(Path.home().resolve(strict=False))
            return f"~/{rel.as_posix()}" if str(rel) != "." else "~"
        except ValueError:
            return str(self._dest_root)

    def _refresh_url_subdir_labels(self) -> None:
        if not hasattr(self, "combo_url_subdir"):
            return
        base_lbl = self._display_dest_root().rstrip("/\\")
        for idx, (subdir, desc) in enumerate(self._url_subdir_specs):
            path_lbl = f"{base_lbl}/{subdir}" if subdir else base_lbl
            self.combo_url_subdir.setItemText(idx, f"{path_lbl}  {desc}")

    def _refresh_dest_labels(self) -> None:
        dest_lbl = self._display_dest_root()
        if hasattr(self, "lbl_header_sub"):
            self.lbl_header_sub.setText(
                f"100% free & no sign-up required. Download open weights into {dest_lbl} for offline use, "
                "or try a free hosted model right now."
            )
        if hasattr(self, "lbl_sites_note"):
            self.lbl_sites_note.setText(
                "Browse open-weight image and video models on these free platforms (no sign-up required for "
                f"public models). Drop any downloaded .safetensors/.ckpt/.gguf file into {dest_lbl} and click Rescan."
            )
        self._refresh_url_subdir_labels()

    def _is_downloading(self) -> bool:
        return self._dl_thread is not None and self._dl_thread.isRunning()

    def _update_url_preview(self) -> None:
        raw = self.edit_url_input.text().strip()
        busy = self._is_downloading()
        if not raw:
            self.lbl_url_preview.setText("Paste a URL or repo ID above to preview the resolved download target.")
            if hasattr(self, "btn_url_download"):
                self.btn_url_download.setEnabled(not busy)
            return
        try:
            target = normalize_download_target(raw, self.edit_url_filename.text())
            kind_lbl = "Diffusers repo (anonymous)" if target.kind == "hf_repo" else "Direct file download"
            self.lbl_url_preview.setText(
                f"✓ {target.host} · {kind_lbl} → saves as '{target.suggested_name}'"
            )
            if hasattr(self, "btn_url_download"):
                self.btn_url_download.setEnabled(not busy)
        except ValueError as exc:
            self.lbl_url_preview.setText(f"⚠ {exc}")
            if hasattr(self, "btn_url_download"):
                self.btn_url_download.setEnabled(False)

    # ------------------------------------------------------------------
    # Tab 3: Free Model Hosting Sites Directory (External Links)
    # ------------------------------------------------------------------

    def _build_sites_tab(self) -> QWidget:
        page = QWidget()
        lay = QVBoxLayout(page)
        lay.setContentsMargins(6, 8, 6, 4)
        lay.setSpacing(8)

        self.lbl_sites_note = QLabel("")
        self.lbl_sites_note.setObjectName("CardSub")
        self.lbl_sites_note.setWordWrap(True)
        lay.addWidget(self.lbl_sites_note)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        box = QWidget()
        bl = QVBoxLayout(box)
        bl.setContentsMargins(2, 2, 6, 2)
        bl.setSpacing(8)

        for site in MODEL_HOSTING_SITES:
            card = QFrame()
            card.setObjectName("MetaCard")
            cl = QHBoxLayout(card)
            cl.setContentsMargins(12, 10, 12, 10)
            cl.setSpacing(10)

            col = QVBoxLayout()
            col.setSpacing(2)
            t_lbl = QLabel(site["name"])
            t_lbl.setObjectName("CardTitle")
            tag_lbl = QLabel(f"{site['tag']}  ·  {site['url']}")
            tag_lbl.setObjectName("MutedText")
            d_lbl = QLabel(site["description"])
            d_lbl.setObjectName("CardSub")
            d_lbl.setWordWrap(True)
            col.addWidget(t_lbl)
            col.addWidget(tag_lbl)
            col.addWidget(d_lbl)

            btns = QVBoxLayout()
            btns.setSpacing(5)
            btn_open = QPushButton("Open Site ↗")
            btn_open.setObjectName("TealBtn")
            btn_open.setAccessibleName(f"Open {site['name']} website")
            btn_open.setMinimumWidth(104)
            btn_open.clicked.connect(lambda _c=False, u=site["url"]: self._open_url(u))
            btn_copy = QPushButton("Copy Link")
            btn_copy.setObjectName("GhostBtn")
            btn_copy.setAccessibleName(f"Copy link for {site['name']}")
            btn_copy.setMinimumWidth(104)
            btn_copy.clicked.connect(lambda _c=False, u=site["url"]: self._copy_url(u))
            btns.addWidget(btn_open)
            btns.addWidget(btn_copy)
            btns.addStretch(1)

            cl.addLayout(col, 1)
            cl.addLayout(btns)
            bl.addWidget(card)

        bl.addStretch(1)
        scroll.setWidget(box)
        lay.addWidget(scroll, 1)
        return page

    # ------------------------------------------------------------------
    # Download Orchestration & Actions
    # ------------------------------------------------------------------

    def _set_downloading(self, active: bool) -> None:
        for b in self._dl_buttons:
            try:
                b.setEnabled(not active)
            except RuntimeError:
                pass
        self.btn_cancel_dl.setVisible(active)
        self.progress_bar.setVisible(active)
        if active:
            self.progress_bar.setRange(0, 0)  # indeterminate until bytes arrive
        elif hasattr(self, "edit_url_input"):
            self._update_url_preview()

    def _resolve_target_path(self, target: DownloadTarget, dest_dir: Path) -> Path:
        if target.kind == "hf_repo":
            return dest_dir / sanitize_filename(target.suggested_name, fallback="hf_model")
        return dest_dir / sanitize_filename(target.suggested_name)

    def _confirm_overwrite(self, target_path: Path) -> bool:
        kind = "folder" if target_path.is_dir() else "file"
        ans = QMessageBox.question(
            self,
            "Overwrite Existing Model?",
            f"The target {kind} '{target_path.name}' already exists in:\n{target_path.parent}\n\n"
            f"Replace the existing {kind} and re-download?",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        )
        return ans == QMessageBox.StandardButton.Yes

    def _confirm_cancel_active_download(self) -> bool:
        ans = QMessageBox.question(
            self,
            "Cancel Active Download?",
            "A model download is currently in progress.\n\n"
            "Stop the active download and discard partial progress?",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        )
        return ans == QMessageBox.StandardButton.Yes

    def _start_curated_download(self, entry: dict[str, Any]) -> None:
        if self._dl_thread is not None and self._dl_thread.isRunning():
            return
        subdir = str(entry.get("dest_subdir") or "").strip()
        dest_dir = self._dest_root / subdir if subdir else self._dest_root
        if entry["kind"] == "hf_repo":
            target = DownloadTarget(
                kind="hf_repo",
                source=str(entry["id"]),
                suggested_name=str(entry.get("folder_name") or entry["id"].split("/")[-1]),
                host=str(entry.get("host") or "Hugging Face"),
            )
        else:
            target = DownloadTarget(
                kind="file_url",
                source=str(entry["url"]),
                suggested_name=str(entry.get("filename") or "model.safetensors"),
                host=str(entry.get("host") or "Direct URL"),
            )
        expected_bytes = parse_size_label_bytes(str(entry.get("size_label") or ""))
        self._launch_download(
            target,
            dest_dir,
            allow_patterns=entry.get("allow_patterns"),
            expected_bytes=expected_bytes,
        )

    def _start_url_download(self) -> None:
        if self._dl_thread is not None and self._dl_thread.isRunning():
            return
        try:
            target = normalize_download_target(self.edit_url_input.text(), self.edit_url_filename.text())
        except ValueError as exc:
            self.lbl_dl_status.setText(f"⚠ {exc}")
            return
        subdir = str(self.combo_url_subdir.currentData() or "").strip()
        dest_dir = self._dest_root / subdir if subdir else self._dest_root
        self._launch_download(target, dest_dir, expected_bytes=0)

    def _launch_download(
        self,
        target: DownloadTarget,
        dest_dir: Path,
        *,
        allow_patterns: list[str] | None = None,
        expected_bytes: int = 0,
    ) -> None:
        ok, free_bytes, needed_bytes = check_disk_space(dest_dir, expected_bytes)
        if not ok:
            self.lbl_dl_status.setText(
                f"⚠ Not enough free disk space in {dest_dir}: need at least {format_bytes(needed_bytes)}, "
                f"only {format_bytes(free_bytes)} available."
            )
            return

        target_path = self._resolve_target_path(target, dest_dir)
        overwrite = False
        if target_path.exists():
            if not self._confirm_overwrite(target_path):
                self.lbl_dl_status.setText(f"Kept existing model: {target_path.name}.")
                return
            overwrite = True

        register_model_root(self._dest_root)
        self._set_downloading(True)
        self.lbl_dl_status.setText(f"Starting download from {target.host} (no sign-up)…")
        th = _ModelDownloadThread(
            target,
            dest_dir,
            allow_patterns=allow_patterns,
            overwrite=overwrite,
            parent=self,
        )
        th.progress.connect(self._on_dl_progress)
        th.finished_ok.connect(self._on_dl_finished)
        th.failed.connect(self._on_dl_failed)
        th.cancelled.connect(self._on_dl_cancelled)
        self._dl_thread = th
        th.start()

    def _on_dl_progress(self, pct: int, msg: str) -> None:
        if pct < 0:
            if self.progress_bar.maximum() != 0:
                self.progress_bar.setRange(0, 0)
        else:
            if self.progress_bar.maximum() != 100:
                self.progress_bar.setRange(0, 100)
            self.progress_bar.setValue(pct)
        self.lbl_dl_status.setText(msg)

    def _on_dl_finished(self, saved_path: str) -> None:
        self._set_downloading(False)
        self._rebuild_catalog_cards(busy=False)
        self.lbl_dl_status.setText(f"✓ Downloaded and ready offline: {saved_path}")
        self.models_changed.emit(saved_path)

    def _on_dl_failed(self, err: str) -> None:
        self._set_downloading(False)
        self.lbl_dl_status.setText(f"⚠ Download failed: {err}")

    def _on_dl_cancelled(self) -> None:
        self._set_downloading(False)
        self.lbl_dl_status.setText("Download cancelled.")

    def _on_cancel_download(self) -> None:
        if self._dl_thread is not None and self._dl_thread.isRunning():
            self._dl_thread.cancel()
            self.lbl_dl_status.setText("Cancelling download…")

    def _on_pick_dest_dir(self) -> None:
        chosen = QFileDialog.getExistingDirectory(self, "Choose Models Folder", str(self._dest_root))
        if chosen:
            self._dest_root = Path(chosen)
            register_model_root(self._dest_root)
            self.edit_dest_dir.setText(str(self._dest_root))
            self._refresh_dest_labels()
            self._rebuild_catalog_cards()
            if self._settings_store.set_model_hub_dest_dir(self._dest_root):
                self.lbl_dl_status.setText(f"Models folder: {self._dest_root}")
            else:
                err = self._settings_store.last_error or "Could not write settings file"
                self.lbl_dl_status.setText(f"⚠ Failed to save models folder: {err}")

    def _on_open_models_folder(self) -> None:
        self._dest_root.mkdir(parents=True, exist_ok=True)
        QDesktopServices.openUrl(QUrl.fromLocalFile(str(self._dest_root)))

    def _on_rescan_clicked(self) -> None:
        self._rebuild_catalog_cards()
        self.models_changed.emit("")
        self.lbl_dl_status.setText("Rescanned local model folders.")

    def _on_use_builtin_clicked(self) -> None:
        if self._is_downloading():
            if not self._confirm_cancel_active_download():
                return
            self._cancel_confirmed = True
            try:
                self.use_builtin_requested.emit("builtin:nanoflow")
                self.accept()
            finally:
                self._cancel_confirmed = False
            return
        self.use_builtin_requested.emit("builtin:nanoflow")
        self.accept()

    def _on_use_hosted_clicked(self) -> None:
        if self._is_downloading():
            if not self._confirm_cancel_active_download():
                return
            self._cancel_confirmed = True
            try:
                self.use_hosted_requested.emit("hosted:pollinations:flux")
                self.accept()
            finally:
                self._cancel_confirmed = False
            return
        self.use_hosted_requested.emit("hosted:pollinations:flux")
        self.accept()

    def _open_url(self, url: str) -> None:
        if url:
            QDesktopServices.openUrl(QUrl(url))

    def _copy_url(self, url: str) -> None:
        if url:
            QApplication.clipboard().setText(url)
            self.lbl_dl_status.setText(f"Copied link: {url}")

    def _teardown_download_thread(self, wait_ms: int = 500) -> None:
        th = self._dl_thread
        if th is None:
            return
        self._dl_thread = None
        for attr, slot in (
            ("progress", self._on_dl_progress),
            ("finished_ok", self._on_dl_finished),
            ("failed", self._on_dl_failed),
            ("cancelled", self._on_dl_cancelled),
        ):
            sig = getattr(th, attr, None)
            if sig is None or not hasattr(sig, "disconnect"):
                continue
            try:
                sig.disconnect(slot)
            except (RuntimeError, TypeError):
                pass
        if th.isRunning():
            cancel_fn = getattr(th, "cancel", None)
            if not shutdown_qthread(th, wait_ms, cancel_fn=cancel_fn):
                _DETACHED_DOWNLOAD_THREADS.add(th)
                th.finished.connect(lambda t=th: _DETACHED_DOWNLOAD_THREADS.discard(t))
                if not th.isRunning():
                    _DETACHED_DOWNLOAD_THREADS.discard(th)

    def done(self, result: int) -> None:
        if self._is_downloading() and not self._cancel_confirmed:
            if not self._confirm_cancel_active_download():
                return
        self._cancel_confirmed = True
        try:
            self._teardown_download_thread()
            super().done(result)
        finally:
            self._cancel_confirmed = False

    def closeEvent(self, event: Any) -> None:
        if self._is_downloading() and not self._cancel_confirmed:
            if not self._confirm_cancel_active_download():
                event.ignore()
                return
        self._cancel_confirmed = True
        try:
            self._teardown_download_thread()
            super().closeEvent(event)
        finally:
            self._cancel_confirmed = False
