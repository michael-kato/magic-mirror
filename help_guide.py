"""In-app Help, Model Tuning Cheat Sheet, Prompt Blueprints, Shortcuts & About dialog for Magic Mirror."""
from __future__ import annotations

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


MODEL_CHEAT_SHEET_HTML = _HTML_CSS + """
<h2>Model Tuning Cheat Sheet — Resolutions, CFG, CLIP Skip &amp; Skip-Layer Guidance</h2>
<p class="muted">
  Tailored to your local architectures (Anima 2B/2.9B DiT, Krea 2 Single-Stream MMDiT, SDXL Illustrious/Pony UNet, and Cosmos/Wan Video).
  Prioritizes full fine-tuned style fidelity and prompt adherence with zero quality compromises.
</p>

<table>
  <tr>
    <th style="width:17%">Setting</th>
    <th style="width:28%">Anima<br><span class="muted">CyberAnima · CakePop · Anima-Gem</span></th>
    <th style="width:27%">Krea 2<br><span class="muted">Krea2_RealismYogi · Turbo</span></th>
    <th style="width:28%">SDXL Illustrious<br><span class="muted">prefect_illustrious_v8.fp16</span></th>
  </tr>
  <tr>
    <td><b>Sweet-Spot Resolutions</b></td>
    <td>
      <span class="good">896×1152</span> or <span class="good">832×1216</span> (~1.0 MP — sharpest anatomy &amp; ~2.3× faster attention)<br>
      Square: <code>1024×1024</code><br>
      Landscape: <code>1152×896</code>, <code>1216×832</code><br>
      Hi-Res ceiling: <code>1024×1536</code><br>
      <span class="muted">Multiple of 16</span>
    </td>
    <td>
      <span class="good">736×1120</span>, <span class="good">832×1216</span>, or <span class="good">896×1152</span><br>
      Square: <code>1024×1024</code><br>
      Landscape: <code>1120×736</code>, <code>1216×832</code>, <code>1344×768</code><br>
      <span class="muted">Multiple of 16</span>
    </td>
    <td>
      <span class="good">832×1216</span> (gold standard), <span class="good">896×1152</span>, <code>768×1344</code><br>
      Square: <code>1024×1024</code><br>
      Landscape: <code>1216×832</code>, <code>1152×896</code><br>
      <span class="warn">Stay ≤1.1 MP single-pass</span> (higher causes double heads/limbs)<br>
      <span class="muted">Multiple of 64</span>
    </td>
  </tr>
  <tr>
    <td><b>Best CFG</b></td>
    <td>
      <span class="good">4.0 – 7.0</span><br>
      <span class="warn">Keep FULL CFG on ALL steps.</span> Dropping CFG to 1.0 strips the fine-tuned checkpoint style and drops adherence.
    </td>
    <td>
      <span class="good">1.0 ONLY</span><br>
      Distilled flow model — <code>CFG &gt; 1.5</code> burns contrast and breaks lighting.
    </td>
    <td>
      <span class="good">4.0 – 6.0</span><br>
      Illustrious/Pony fine-tunes saturate and fry quickly above <code>7.0</code>.
    </td>
  </tr>
  <tr>
    <td><b>CLIP Skip</b><br><span class="muted">CLIPSetLastLayer</span></td>
    <td>
      <span class="no">NO (Off)</span><br>
      Qwen3-0.6B feeds a trained 6-layer <code>LLMAdapter</code>; skipping layers breaks its feature distribution.
    </td>
    <td>
      <span class="no">NO (Off)</span><br>
      Qwen3-VL-4B embeddings are directly aligned to Krea 2's MMDiT.
    </td>
    <td>
      <span class="good">YES — set to -2 (CLIP Skip 2)</span><br>
      Illustrious &amp; Pony models are trained on the penultimate CLIP layer. Leaving it at <code>-1</code> dulls tag adherence &amp; colors.
    </td>
  </tr>
  <tr>
    <td><b>Skip-Layer Guidance (SLG) / Guidance Nodes</b></td>
    <td>
      <span class="warn">OPTIONAL:</span> <code>SkipLayerGuidanceDiT</code> on mid-blocks (typically blocks <code>7–10</code>, <code>scale=2.5</code>, <code>start=0.05</code>, <code>end=0.25</code>).<br>
      Adds crisp structure/contrast at ~30% extra compute while active; keep <b>OFF</b> for pure baseline look.
    </td>
    <td>
      <span class="no">NO SLG</span><br>
      For negative-prompt steering at <code>CFG=1.0</code>, use <b>NAG</b> (<code>ComfyUI-Krea2-NAG</code>) instead.
    </td>
    <td>
      <span class="no">NO DiT SLG</span> (SDXL is a UNet).<br>
      Optional UNet analog: <code>PerturbedAttentionGuidance</code> (<b>PAG</b>, <code>scale 1.5–2.5</code>) for cleaner anatomy without CFG bloat.
    </td>
  </tr>
  <tr>
    <td><b>Best Sampler &amp; Scheduler</b></td>
    <td>
      <code>sa_solver</code>, <code>res_2m_ode</code>, <code>uni_pc_bh2</code>, or <code>lms</code><br>
      + <code>simple</code> or <code>sgm_uniform</code> (28–40 steps)
    </td>
    <td>
      <code>euler</code> + <code>simple</code><br>
      (16–24 steps; turbo variants converge in 8–16 steps)
    </td>
    <td>
      <code>dpmpp_2m_sde_gpu</code> + <code>karras</code> (24–30 steps)<br>
      <span class="muted"><code>dpmpp_2m_sde_heun_gpu</code> is 2nd-order (2× slower, 60 NFEs)</span>
    </td>
  </tr>
</table>

<h3>Video Models (Cosmos-Predict2 Video2World &amp; Wan 2.x)</h3>
<ul>
  <li><b>Resolution:</b> <code>640×384</code> or <code>704×480</code> (mult. of 16), 17–33 frames at 16 FPS.</li>
  <li><b>CFG &amp; Caching:</b> Cosmos <code>6.0–6.5</code> · Wan 2.x <code>5.0–5.5</code> (full CFG is always preserved across all steps; <b>LiteCa Cache (Exp)</b> is OFF by default for maximum quality and can be enabled optionally to test ~1.4×–1.8× faster inference).</li>
  <li><b>CLIP Skip / SLG:</b> Keep CLIP Skip OFF. Optional SLG on mid-blocks only if you want extra temporal edge contrast.</li>
</ul>
"""


PROMPT_BLUEPRINTS_HTML = _HTML_CSS + """
<h2>Prompting Blueprints — Playing to Each Architecture's Strengths</h2>

<h3>1. Anima (CyberAnima · CakePop · Anima-Gem-2.9B-v3)</h3>
<p><b>Strength:</b> Hybrid <b>Danbooru tag precision + concise natural-language lighting &amp; framing</b> via Qwen3 + LLMAdapter. Front-load subject &amp; style; avoid typos or contradictory style keywords.</p>
<div class="box"><b>Positive:</b> masterpiece, best quality, score_9, score_8, highres, absurdres, &lt;subject, pose, expression&gt;, &lt;clothing &amp; materials&gt;, &lt;lighting &amp; color palette&gt;, &lt;camera framing &amp; lens&gt;</div>
<div class="negbox"><b>Negative:</b> worst quality, low quality, score_1, score_2, score_3, blurry, lowres, bad anatomy, bad hands, extra digits, missing fingers, fused limbs, deformed face, watermark, text, jpeg artifacts</div>

<h3>2. Krea 2 (Krea2_RealismYogi · Turbo + Qwen3-VL-4B)</h3>
<p><b>Strength:</b> <b>Rich, descriptive natural-language photography &amp; lighting prose</b> (1–3 full sentences). <span class="warn">Avoid Danbooru tag soup</span> (<code>score_9</code>, <code>1girl</code>, <code>masterpiece</code>) — Qwen3-VL responds dramatically stronger to vivid sentences describing lighting, fabrics, camera lens, and skin texture.</p>
<div class="box"><b>Positive:</b> A candid 35mm photograph of &lt;detailed subject and action&gt;, wearing &lt;specific fabrics and colors&gt;, set in &lt;specific environment and background depth&gt;. Natural &lt;direction &amp; quality of lighting&gt;, authentic skin texture, subtle film grain, shallow depth of field, crisp focus on the eyes.</div>
<div class="negbox"><b>Negative:</b> Leave <code>ConditioningZeroOut</code> at pure <code>CFG=1.0</code>. If using <b>NAG</b> (<code>ComfyUI-Krea2-NAG</code>): blurry, out of focus, plastic skin, over-sharpened, oversaturated, artificial CGI, deformed hands, distorted face, watermark, text</div>

<h3>3. SDXL Illustrious / Pony (prefect_illustrious_v8.fp16)</h3>
<p><b>Strength:</b> <b>Ordered Danbooru/Illustrious tag hierarchy</b> (quality prefix → subject count → character traits/outfit → pose/framing → lighting → style). Keep prompts crisp — CLIP processes 75-token chunks, and earliest tokens carry the strongest weight. Always pair with <code>CLIPSetLastLayer = -2</code>.</p>
<div class="box"><b>Positive:</b> masterpiece, best quality, newest, absurdres, highres, &lt;1girl / subject&gt;, &lt;appearance &amp; outfit&gt;, &lt;pose &amp; camera angle&gt;, &lt;lighting &amp; background&gt;, &lt;style / photoreal or illustration modifiers&gt;</div>
<div class="negbox"><b>Negative:</b> worst quality, low quality, old, early, lowres, bad anatomy, bad hands, missing fingers, extra digits, blurry, watermark, signature, text, jpeg artifacts</div>

<h3>4. Cosmos-Predict2 / Wan 2.x Video</h3>
<p><b>Strength:</b> Physical motion verbs, weight shift, camera trajectory, and secondary physics (hair, fabric, lighting parallax) in 1–3 clear sentences.</p>
<div class="box"><b>Positive:</b> A realistic 35mm daylight video of &lt;subject&gt; &lt;physical action with natural weight shift&gt;, subtle hair and clothing movement, &lt;camera motion&gt;, crisp focus.</div>
<div class="negbox"><b>Negative:</b> static with no motion, frozen pose, blurry, motion blur, jittery, flickering, morphing face, deformed hands, extra limbs, low resolution, artifacts.</div>
"""


INSPECTION_TOOLS_HTML = _HTML_CSS + """
<h2>Weight Inspection &amp; Prompt-Discovery Tools in Magic Mirror</h2>

<h3>1. Zero-VRAM Safetensors Forensics (Instant — No GPU Required)</h3>
<ul>
  <li><b>In the UI:</b> Open the inline <b>Model Insights</b> drawer inside <b>🖼 Image Generation</b> or <b>🎬 Video Generation</b> and click <b>Inspect .safetensors…</b> to pick any checkpoint in <code>ComfyUI/models</code>.</li>
  <li>Reads safetensors headers &amp; embedded <code>__metadata__</code> in &lt;20 ms: trained tag frequencies/trigger words (<code>ss_tag_frequency</code>), trained resolution buckets (<code>ss_bucket_info</code>), <code>ss_clip_skip</code>, <code>v_pred</code> vs <code>eps</code>, parameter count, quantization, and exact tuning recommendations.</li>
</ul>

<h3>2. Live Cross-Attention Prompt Prober</h3>
<ul>
  <li><b>In the UI:</b> Load any model (Image or Video), open the inline <b>Model Insights</b> drawer, and click <b>Probe Active Model</b>.</li>
  <li>Projects prompt styles, quality boosters, motion cues, and negative anchors through the model's real cross-attention <code>W_k</code> / <code>W_v</code> weights to rank what fires strongest, builds an orthogonal complementary positive combo, and applies recommendations in place without leaving your active tab.</li>
</ul>

<h3>3. 3D Atlas, 2D Brain X-Ray &amp; Reverse Model Dictionary</h3>
<ul>
  <li><b>🧠 Model Viewer 3D (<code>Ctrl+F</code>):</b> Switch between <b>3D Atlas</b>, <b>2D Brain X-Ray</b>, and <b>Model Dictionary</b> to inspect and brush cross-attention heads or decode SVD weight axes into words (supports Anima <code>cross_attn</code>, Krea 2 <code>wk</code>/<code>wv</code>, SDXL <code>attn2</code>, Cosmos, and Wan).</li>
  <li><b>✂ Negative Sculpt:</b> Dampen unwanted attention heads or build a closed-form Negative Concept LoRA without retraining.</li>
  <li><b>🛡 System Guard &amp; Diagnostics:</b> Click the <b>Guard Active</b> pill in the top bar anytime to inspect live VRAM/RAM pressure, adjust <code>ResourceGuard</code> reserves, or copy engine status JSON.</li>
</ul>

<h3>4. CLI Batch Scanner (With Per-Block Weight Profiling)</h3>
<p>Run <code>model_forensics.py</code> from your terminal to scan all local ComfyUI &amp; Magic Mirror checkpoints and compute per-block cross-attention energy &amp; SLG candidate blocks on CPU (0 VRAM):</p>
<div class="box">python model_forensics.py --all --weights</div>
<p class="muted">Inspect a single file: pass its path instead of <code>--all</code>. Add <code>--json</code> for machine-readable output.</p>
"""


CLI_FORENSICS_CMD = "python model_forensics.py --all --weights"

SHORTCUTS_ROWS: list[tuple[str, str]] = [
    ("Ctrl + 1 .. 5", "Switch workspace tabs (Image, Video, Comic & Sheet, Model Viewer 3D, Negative Sculpt)"),
    ("Ctrl + Enter", "Generate (or Stop) in the active tab"),
    ("Ctrl + F", "Focus word-search input (Model Viewer 3D tab)"),
    ("Ctrl + R", "New random seed / batch (Image & Video tabs)"),
    ("Ctrl + D", "A/B Compare vs Original (Image tab)"),
    ("Ctrl + S", "Save active tab output (Image PNG, Video MP4, Comic page, or Negative LoRA)"),
    ("Ctrl + Z", "Undo last erased concept (when focus is outside text inputs)"),
    ("Alt + 1 .. 4", "Image presets — Draft, Survey 3×3, Balanced, Detail (Image tab)"),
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


__all__ = [
    "MODEL_CHEAT_SHEET_HTML",
    "PROMPT_BLUEPRINTS_HTML",
    "INSPECTION_TOOLS_HTML",
    "CLI_FORENSICS_CMD",
    "SHORTCUTS_ROWS",
    "HelpAboutDialog",
]

