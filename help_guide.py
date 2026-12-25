"""In-app Help, Model Tuning Cheat Sheet, Prompt Blueprints, Shortcuts & About dialog for Magic Mirror."""
from __future__ import annotations

import html
import sys
from pathlib import Path
from typing import Any

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QApplication,
    QDialog,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QTabWidget,
    QTextBrowser,
    QVBoxLayout,
    QWidget,
)

from tabs.common import MAGIC_MIRROR_STYLE


_HTML_CSS = """
<style>
  body {
    font-family: "Inter", "Segoe UI", "Cantarell", sans-serif;
    font-size: 13px;
    color: #e9eef8;
    background-color: #0b0e18;
    line-height: 1.5;
  }
  h2 {
    color: #46e0cd;
    font-size: 15px;
    margin: 14px 0 6px 0;
    border-bottom: 1px solid #1e2538;
    padding-bottom: 4px;
  }
  h3 {
    color: #c7bfff;
    font-size: 13.5px;
    margin: 12px 0 4px 0;
  }
  p, li {
    color: #d6e0f8;
    margin: 4px 0;
  }
  .muted {
    color: #93a0bd;
    font-size: 12px;
  }
  .warn {
    color: #ffcf7d;
    font-weight: 600;
  }
  .good {
    color: #6ee7b7;
    font-weight: 600;
  }
  .no {
    color: #fca5a5;
    font-weight: 600;
  }
  table {
    width: 100%;
    border-collapse: collapse;
    margin: 8px 0 12px 0;
    font-size: 12.5px;
  }
  th {
    background-color: #161d31;
    color: #46e0cd;
    text-align: left;
    padding: 7px 9px;
    border: 1px solid #26314f;
    font-weight: 700;
  }
  td {
    background-color: #101420;
    color: #dce4f7;
    padding: 7px 9px;
    border: 1px solid #1e263d;
    vertical-align: top;
  }
  code {
    background-color: #171e32;
    color: #9debe0;
    padding: 1px 5px;
    border-radius: 4px;
    font-family: "JetBrains Mono", "Fira Code", monospace;
    font-size: 12px;
  }
  .box {
    background-color: #101420;
    border: 1px solid #232d48;
    border-left: 3px solid #46e0cd;
    border-radius: 6px;
    padding: 8px 11px;
    margin: 6px 0 10px 0;
    font-family: "JetBrains Mono", "Fira Code", monospace;
    font-size: 12px;
    color: #eef2fc;
  }
  .negbox {
    background-color: #14111c;
    border: 1px solid #35233c;
    border-left: 3px solid #f472b6;
    border-radius: 6px;
    padding: 8px 11px;
    margin: 6px 0 10px 0;
    font-family: "JetBrains Mono", "Fira Code", monospace;
    font-size: 12px;
    color: #f8dff0;
  }
</style>
"""


CLI_FORENSICS_CMD = f"{sys.executable} {Path(__file__).resolve().parent / 'model_forensics.py'} --all --weights"

MODEL_CHEAT_SHEET_HTML = _HTML_CSS + """
<h2>Model Tuning Cheat Sheet — Recommended Magic Mirror Settings</h2>
<p class="muted">
  Practical starting points for the major local model families supported by Magic Mirror (Anima DiT, Krea 2 MMDiT, SDXL UNet, and Cosmos/Wan Video).
  Adjust these values directly in the <b>Image Generation</b> or <b>Video Generation</b> toolbar and <b>More Settings</b> drawer.
</p>

<table>
  <tr>
    <th style="width:18%">Magic Mirror Control</th>
    <th style="width:27%">Anima<br><span class="muted">2B / 2.9B DiT checkpoints</span></th>
    <th style="width:27%">Krea 2<br><span class="muted">Single-stream MMDiT / Turbo</span></th>
    <th style="width:28%">SDXL<br><span class="muted">Anime, Illustrious, &amp; Photoreal UNet</span></th>
  </tr>
  <tr>
    <td><b>Size / Exact Size</b></td>
    <td>
      <span class="good">768×768</span> or <span class="good">1024×1024</span><br>
      Portrait / Landscape sweet spots: <code>896×1152</code>, <code>832×1216</code>, <code>1152×896</code><br>
      <span class="muted">Keep dimensions a multiple of 16</span>
    </td>
    <td>
      <span class="good">768×768</span> or <span class="good">1024×1024</span><br>
      Portrait / Landscape: <code>736×1120</code>, <code>832×1216</code>, <code>1120×736</code><br>
      <span class="muted">Keep dimensions a multiple of 16</span>
    </td>
    <td>
      <span class="good">768×768</span> or <span class="good">1024×1024</span><br>
      Portrait / Landscape: <code>832×1216</code>, <code>896×1152</code>, <code>1216×832</code><br>
      <span class="warn">Stay near ~1.0 MP single-pass</span> to avoid doubled anatomy.<br>
      <span class="muted">Keep dimensions a multiple of 64</span>
    </td>
  </tr>
  <tr>
    <td><b>CFG &amp; Early Prompt Lock</b></td>
    <td>
      <span class="good">CFG 4.0 – 7.0</span><br>
      Set <b>Early Prompt Lock</b> to <code>Always</code> when you want full fine-tuned style fidelity across all steps.
    </td>
    <td>
      <span class="good">CFG 1.0</span><br>
      Distilled flow models work best at <code>1.0</code> — higher CFG burns contrast and alters lighting.
    </td>
    <td>
      <span class="good">CFG 4.0 – 6.0</span><br>
      Stylized SDXL fine-tunes oversaturate quickly above <code>7.0</code>.
    </td>
  </tr>
  <tr>
    <td><b>Steps &amp; Sampler</b><br><span class="muted">More Settings ▾</span></td>
    <td>
      <code>Euler · simple</code> or <code>ER-SDE · simple</code><br>
      18–32 steps (use <b>Detail</b> preset for final renders)
    </td>
    <td>
      <code>Euler · simple</code><br>
      12–24 steps (turbo checkpoints converge in 8–16 steps)
    </td>
    <td>
      <code>DPM++ 2M · karras</code> or <code>Euler a</code><br>
      20–30 steps for crisp detail
    </td>
  </tr>
  <tr>
    <td><b>Speed Toggles</b><br><span class="muted">Toolbar Row 3</span></td>
    <td>
      Keep <b>Progressive Upscale</b> and <b>Fast Cache</b> on for fast exploration; turn <b>Fast Cache</b> off if fine textures soften.
    </td>
    <td>
      Use <b>Fast Color Preview</b> for instant feedback and <b>Exact Full Preview</b> when checking subtle lighting.
    </td>
    <td>
      Leave <b>Half-Step Guidance</b> on for drafts and turn it off with <b>Early Prompt Lock = Always</b> for final outputs.
    </td>
  </tr>
  <tr>
    <td><b>Negative Prompt &amp; Concept Eraser</b></td>
    <td>
      Use <b>Avoid</b> presets in <b>More Settings</b>, or suppress recurring artifacts in the <b>Negative Sculpt</b> tab.
    </td>
    <td>
      At <code>CFG = 1.0</code>, keep <b>Avoid</b> minimal and use the <b>Negative Sculpt</b> Concept Eraser to remove unwanted traits.
    </td>
    <td>
      Pick an <b>Avoid</b> preset in <b>More Settings</b> (auto-seeded per family) and fine-tune with <b>Negative Sculpt</b>.
    </td>
  </tr>
</table>

<h3>Video Models (Cosmos-Predict2 Video2World &amp; Wan 2.x)</h3>
<ul>
  <li><b>Resolution &amp; Length:</b> <code>640×384</code> or <code>704×416</code>, 17–33 frames at 16 FPS in the <b>Video Generation</b> tab.</li>
  <li><b>CFG &amp; Speed:</b> Cosmos <code>6.0–6.5</code> · Wan 2.x <code>5.0–5.5</code>. Keep <b>CFG: Always</b> and leave <b>Fast Cache</b> off if motion or subject identity drifts.</li>
  <li><b>Image-to-Video (I2V):</b> Click <b>Grab from Image Tab</b> or <b>Pick Start Frame…</b> to animate a still frame.</li>
</ul>
"""


PROMPT_BLUEPRINTS_HTML = _HTML_CSS + """
<h2>Prompting Blueprints — Playing to Each Architecture's Strengths</h2>

<h3>1. Anima (DiT Checkpoints)</h3>
<p><b>Strength:</b> Hybrid <b>descriptive tags + concise natural-language lighting &amp; framing</b>. Front-load your main subject and style, and avoid contradictory keywords.</p>
<div class="box"><b>Positive:</b> masterpiece, best quality, highres, &lt;subject, pose, expression&gt;, &lt;clothing &amp; materials&gt;, &lt;lighting &amp; color palette&gt;, &lt;camera framing &amp; lens&gt;</div>
<div class="negbox"><b>Avoid (Negative Prompt):</b> worst quality, low quality, blurry, lowres, bad anatomy, bad hands, extra digits, missing fingers, deformed face, watermark, text, jpeg artifacts</div>

<h3>2. Krea 2 (Natural-Language MMDiT)</h3>
<p><b>Strength:</b> <b>Rich, descriptive natural-language photography &amp; lighting prose</b> (1–3 full sentences). <span class="warn">Avoid comma-separated tag soup</span> — describe lighting, fabrics, camera lens, and texture in plain sentences.</p>
<div class="box"><b>Positive:</b> A candid 35mm photograph of &lt;detailed subject and action&gt;, wearing &lt;specific fabrics and colors&gt;, set in &lt;specific environment and background depth&gt;. Natural &lt;direction &amp; quality of lighting&gt;, authentic skin texture, subtle film grain, shallow depth of field, crisp focus on the eyes.</div>
<div class="negbox"><b>Avoid / Concept Eraser:</b> At <code>CFG = 1.0</code>, leave <b>Avoid</b> light or empty and use the <b>Negative Sculpt</b> tab (<b>Concept Eraser</b>) to remove watermarks, plastic skin, or artifacts.</div>

<h3>3. SDXL (Illustrious / Stylized / Photoreal)</h3>
<p><b>Strength:</b> <b>Ordered subject, outfit, pose, lighting, and style phrasing</b>. Keep prompts focused — earliest tokens carry the strongest weight, and you can pick a starter <b>Avoid</b> list from <b>Negative Presets…</b> in <b>More Settings</b>.</p>
<div class="box"><b>Positive:</b> masterpiece, best quality, highres, &lt;subject&gt;, &lt;appearance &amp; outfit&gt;, &lt;pose &amp; camera angle&gt;, &lt;lighting &amp; background&gt;, &lt;style modifiers&gt;</div>
<div class="negbox"><b>Avoid (Negative Prompt):</b> worst quality, low quality, lowres, bad anatomy, bad hands, missing fingers, extra digits, blurry, watermark, signature, text, jpeg artifacts</div>

<h3>4. Cosmos-Predict2 / Wan 2.x Video</h3>
<p><b>Strength:</b> Physical motion verbs, weight shift, camera trajectory, and secondary physics (hair, fabric, lighting parallax) in 1–3 clear sentences. Try <b>Motion Presets ▾</b> in the <b>Video Generation</b> tab for ready-made templates.</p>
<div class="box"><b>Positive:</b> A realistic 35mm daylight video of &lt;subject&gt; &lt;physical action with natural weight shift&gt;, subtle hair and clothing movement, &lt;camera motion&gt;, crisp focus.</div>
<div class="negbox"><b>Avoid (Negative Prompt):</b> static with no motion, frozen pose, blurry, motion blur, jittery, flickering, morphing face, deformed hands, extra limbs, low resolution, artifacts.</div>
"""


INSPECTION_TOOLS_HTML = (
    _HTML_CSS
    + f"""
<h2>Model Inspection &amp; Prompt-Discovery Tools in Magic Mirror</h2>

<h3>1. CPU-Only Safetensors Inspector (Instant — No GPU Required)</h3>
<ul>
  <li><b>In the UI:</b> Open the <b>🧪 Labs &amp; Future</b> tab and click <b>Inspect .safetensors…</b> to pick any local checkpoint.</li>
  <li>Reads safetensors headers &amp; embedded training metadata in milliseconds: trained tag frequencies, resolution buckets, prediction type, parameter count, quantization, and tailored Magic Mirror recommendations.</li>
</ul>

<h3>2. Live Prompt Inspector</h3>
<ul>
  <li><b>In the UI:</b> Load any Image or Video model, open <b>🧪 Labs &amp; Future</b>, and click <b>Probe Active Model</b>.</li>
  <li>Tests how strongly the loaded model responds to prompt styles, quality boosters, motion cues, and negative anchors, then lets you apply the top recommendations in one click.</li>
</ul>

<h3>3. 3D Model Viewer &amp; Concept Eraser</h3>
<ul>
  <li><b>🧠 Model Viewer 3D (<code>Ctrl+F</code>):</b> Search any word to see where it lives in the model's 3D concept map and which attention layers respond strongest.</li>
  <li><b>✂ Negative Sculpt (Concept Eraser):</b> Remove unwanted concepts (like watermarks or blur) without retraining, or dampen individual attention heads found in 3D Layers.</li>
</ul>

<h3>4. CLI Batch Scanner</h3>
<p>Run <code>model_forensics.py</code> from your terminal to scan your local model folders on CPU (0 VRAM):</p>
<div class="box">{html.escape(CLI_FORENSICS_CMD)}</div>
<p class="muted">Inspect a single file by passing its path instead of <code>--all</code>. Add <code>--json</code> for machine-readable output.</p>
"""
)

SHORTCUTS_ROWS: list[tuple[str, str]] = [
    ("Ctrl + 1 .. 6", "Switch workspace tabs (Image, Video, Comic & Sheet, Model Viewer 3D, Sculpt, Labs)"),
    ("Ctrl + Enter", "Generate (or Stop) in the active tab"),
    ("Ctrl + F", "Jump to Model Viewer 3D word-search heatmap"),
    ("Ctrl + R  /  Ctrl + D", "New Random image batch  /  A/B Compare"),
    ("Ctrl + S  /  Ctrl + Z", "Save PNG  /  Undo last erased concept"),
    ("Alt + 1 .. 4", "Image presets (Draft, Survey 3×3, Balanced, Detail)"),
    ("3D Drag / Right-Drag / Wheel", "Orbit / Pan / Zoom in Model Viewer 3D"),
    ("3D Shift + Click", "Drop a 3D Space Probe between words to blend & preview"),
    ("F1", "Open Help, Model Guide & Shortcuts"),
    ("Esc", "Cancel active generation or snippet resolution"),
]


class HelpAboutDialog(QDialog):
    """Tabbed Help, Model Tuning Cheat Sheet, Prompt Blueprints, Shortcuts & About dialog."""

    TAB_CHEAT_SHEET = 0
    TAB_PROMPTS = 1
    TAB_TOOLS = 2
    TAB_SHORTCUTS_ABOUT = 3

    def __init__(self, parent: Any = None, initial_tab: int = 0) -> None:
        super().__init__(parent)
        self.setWindowTitle("Magic Mirror — Help, Model Guide & About")
        self.resize(900, 660)
        self.setMinimumSize(680, 500)
        self.setStyleSheet(MAGIC_MIRROR_STYLE)
        self._build_ui()
        if 0 <= initial_tab < self.tabs.count():
            self.tabs.setCurrentIndex(initial_tab)

    def _make_browser(self, html: str) -> QTextBrowser:
        tb = QTextBrowser()
        tb.setOpenExternalLinks(False)
        tb.setHtml(html)
        tb.setStyleSheet(
            "QTextBrowser { background-color: #0b0e18; border: 1px solid #1e2538; border-radius: 10px; padding: 10px 14px; }"
        )
        return tb

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(16, 14, 16, 14)
        root.setSpacing(10)

        hdr = QLabel("◈ MAGIC <span style='color:#46e0cd'>MIRROR</span> — Model Guide, Prompt Blueprints &amp; Help")
        hdr.setTextFormat(Qt.TextFormat.RichText)
        hdr.setStyleSheet("font-size: 16px; font-weight: 800; color: #f3f6ff;")
        root.addWidget(hdr)

        self.tabs = QTabWidget()
        self.tabs.setObjectName("MainTabs")

        # Tab 0: Model Cheat Sheet
        self.tabs.addTab(self._make_browser(MODEL_CHEAT_SHEET_HTML), "📘 Model Cheat Sheet")

        # Tab 1: Prompt Blueprints
        self.tabs.addTab(self._make_browser(PROMPT_BLUEPRINTS_HTML), "✍️ Prompt Blueprints")

        # Tab 2: Weight Inspection Tools + Copy CLI button
        tools_page = QWidget()
        tl = QVBoxLayout(tools_page)
        tl.setContentsMargins(0, 6, 0, 0)
        tl.setSpacing(8)
        tl.addWidget(self._make_browser(INSPECTION_TOOLS_HTML), 1)
        cli_row = QHBoxLayout()
        self.btn_copy_cli = QPushButton("Copy model_forensics.py CLI Command")
        self.btn_copy_cli.setObjectName("GhostBtn")
        self.btn_copy_cli.clicked.connect(self._copy_cli_command)
        cli_row.addWidget(self.btn_copy_cli)
        cli_row.addStretch(1)
        tl.addLayout(cli_row)
        self.tabs.addTab(tools_page, "🔬 Weight Inspection Tools")

        # Tab 3: Shortcuts & About
        about_page = QWidget()
        al = QVBoxLayout(about_page)
        al.setContentsMargins(8, 10, 8, 8)
        al.setSpacing(12)

        sc_hdr = QLabel("<b>Keyboard &amp; 3D Workspace Shortcuts</b>")
        sc_hdr.setStyleSheet("font-size: 14px; color: #46e0cd;")
        al.addWidget(sc_hdr)

        grid = QGridLayout()
        grid.setHorizontalSpacing(18)
        grid.setVerticalSpacing(6)
        for r, (k, desc) in enumerate(SHORTCUTS_ROWS):
            lk = QLabel(f"<span style='color:#46e0cd; font-family:monospace'><b>{k}</b></span>")
            ld = QLabel(desc)
            ld.setStyleSheet("color:#cbd5ec;")
            ld.setWordWrap(True)
            grid.addWidget(lk, r, 0)
            grid.addWidget(ld, r, 1)
        grid.setColumnStretch(1, 1)
        al.addLayout(grid)

        about_browser = self._make_browser(
            _HTML_CSS
            + """
            <h2>About Magic Mirror</h2>
            <p>
              <b>Magic Mirror</b> is a local-only Diffusion Studio, 3D Concept &amp; Attention Explorer, and Checkpoint Forensics toolkit.
              It supports native DiT/MMDiT/UNet execution with driver-agnostic lossless GPU acceleration:
            </p>
            <ul>
              <li><b>AMD ROCm:</b> <code>hipBLASLt</code> BF16/FP16 GEMMs, <code>AOTriton</code> FlashAttention, MIOpen FAST autotuning, and <code>torch.compile</code> Inductor caching.</li>
              <li><b>NVIDIA CUDA:</b> TF32 Tensor Cores, cuDNN benchmark autotuning, and Flash / cuDNN SDPA.</li>
              <li><b>Safety Guard:</b> Live VRAM/GTT/RAM watchdog preventing system freezes and OOM crashes.</li>
            </ul>
            """
        )
        al.addWidget(about_browser, 1)
        self.tabs.addTab(about_page, "⌨️ Shortcuts & About")

        root.addWidget(self.tabs, 1)

        footer = QHBoxLayout()
        tip = QLabel("Tip: Press F1 anytime to open this guide · All text above is selectable & copyable.")
        tip.setObjectName("CardSub")
        btn_close = QPushButton("Close")
        btn_close.setObjectName("PrimaryBtn")
        btn_close.clicked.connect(self.accept)
        footer.addWidget(tip, 1)
        footer.addWidget(btn_close)
        root.addLayout(footer)

    def _copy_cli_command(self) -> None:
        cb = QApplication.clipboard()
        if cb is not None:
            cb.setText(CLI_FORENSICS_CMD)
            self.btn_copy_cli.setText("✓ Copied CLI Command!")
