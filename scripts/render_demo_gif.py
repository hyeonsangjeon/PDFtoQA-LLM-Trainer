#!/usr/bin/env python3
"""Render an optimized terminal demo GIF from real offline pdftoqa CLI output.

Runs the real ``pdftoqa presets``, ``pdftoqa demo``, and ``pdftoqa eval``
commands inside a temporary directory (so tracked ``examples/`` and ``eval/``
directories are never mutated), sanitizes temporary paths, and renders a crisp
720x420 dark-terminal GIF using Pillow.
"""

from __future__ import annotations

import argparse
import re
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

# Strict GIF media budgets (enforced alongside scripts/audit_repo_hygiene.py).
MAX_WIDTH_PX = 720
MAX_FRAMES = 60
TARGET_MAX_FRAMES = 50
MAX_SIZE_BYTES = 2 * 1024 * 1024

DEFAULT_WIDTH = 720
DEFAULT_HEIGHT = 420
TITLE_BAR_HEIGHT = 34
FOOTER_BAR_HEIGHT = 30
BODY_PADDING_X = 16
BODY_PADDING_Y = 14
LINE_HEIGHT = 21
FONT_SIZE = 13
TITLE_FONT_SIZE = 12
FOOTER_FONT_SIZE = 11

WINDOW_TITLE = "pdftoqa — air-gapped local PDF → QA → LoRA"
FOOTER_TEXT = "Offline curation eval — Live GPU LoRA not executed in CI"

# Slate / teal / emerald / indigo dark terminal theme.
BG_COLOR = (15, 23, 42)  # #0F172A
CHROME_BG = (30, 41, 59)  # #1E293B
BORDER_COLOR = (51, 65, 85)  # #334155
TRAFFIC_RED = (239, 68, 68)  # #EF4444
TRAFFIC_AMBER = (245, 158, 11)  # #F59E0B
TRAFFIC_GREEN = (34, 197, 94)  # #22C55E

TEXT_PRIMARY = (226, 232, 240)  # #E2E8F0
TEXT_BRIGHT = (248, 250, 252)  # #F8FAFC
TEXT_MUTED = (148, 163, 184)  # #94A3B8
TEXT_DIM = (100, 116, 139)  # #64748B
ACCENT_TEAL = (45, 212, 191)  # #2DD4BF
ACCENT_EMERALD = (52, 211, 153)  # #34D399
ACCENT_INDIGO = (129, 140, 248)  # #818CF8
ACCENT_AMBER = (251, 191, 36)  # #FBBF24
ACCENT_CYAN = (56, 189, 248)  # #38BDF8
BAR_TRACK = (30, 41, 59)  # #1E293B
BAR_RAW = (148, 163, 184)  # #94A3B8
BAR_VERIFIED = (20, 184, 166)  # #14B8A6
PILL_BG = (19, 78, 74)  # #134E4A
PILL_BORDER = (20, 184, 166)  # #14B8A6

Span = tuple[str, tuple[int, int, int], bool]


@dataclass(frozen=True)
class TerminalLine:
    """Single styled terminal line with optional inline metric bar."""

    spans: tuple[Span, ...]
    metric_bar: tuple[float, float] | None = None


@dataclass(frozen=True)
class CapturedOutputs:
    """Real sanitized CLI outputs captured from pdftoqa subcommands."""

    presets_lines: list[str]
    demo_lines: list[str]
    eval_lines: list[str]


def _find_font_paths() -> tuple[Path | None, Path | None]:
    """Locate crisp monospace regular and bold fonts (prefer bundled matplotlib TTF)."""
    candidates: list[tuple[Path, Path]] = []

    try:
        import matplotlib

        mpl_ttf = Path(matplotlib.get_data_path()) / "fonts" / "ttf"
        candidates.append(
            (mpl_ttf / "DejaVuSansMono.ttf", mpl_ttf / "DejaVuSansMono-Bold.ttf")
        )
    except ImportError:
        pass

    candidates.extend(
        [
            (
                Path("/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf"),
                Path("/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf"),
            ),
            (
                Path("/System/Library/Fonts/Menlo.ttc"),
                Path("/System/Library/Fonts/Menlo.ttc"),
            ),
            (
                Path("/System/Library/Fonts/SFNSMono.ttf"),
                Path("/System/Library/Fonts/SFNSMono.ttf"),
            ),
        ]
    )

    for reg, bold in candidates:
        if reg.is_file():
            return reg, bold if bold.is_file() else reg
    return None, None


def _load_fonts() -> dict[str, ImageFont.FreeTypeFont | ImageFont.ImageFont]:
    """Load regular, bold, title, and footer monospace fonts."""
    reg_path, bold_path = _find_font_paths()
    if reg_path is None:
        fallback = ImageFont.load_default()
        return {
            "regular": fallback,
            "bold": fallback,
            "title": fallback,
            "footer": fallback,
        }
    return {
        "regular": ImageFont.truetype(str(reg_path), FONT_SIZE),
        "bold": ImageFont.truetype(str(bold_path), FONT_SIZE),
        "title": ImageFont.truetype(str(bold_path), TITLE_FONT_SIZE),
        "footer": ImageFont.truetype(str(reg_path), FOOTER_FONT_SIZE),
    }


def _sanitize_text(text: str, replacements: list[tuple[str, str]]) -> str:
    """Replace temporary/host paths with clean repository-relative paths."""
    cleaned = text
    for old, new in replacements:
        if old:
            cleaned = cleaned.replace(old, new)
    return cleaned


def _assert_no_leaked_paths(lines: list[str], forbidden_fragments: list[str]) -> None:
    """Fail fast if any temporary directory or user home path survived sanitization."""
    for line in lines:
        for fragment in forbidden_fragments:
            if fragment and fragment in line:
                raise RuntimeError(
                    f"Unsanitized local path detected in captured CLI output: {line!r}"
                )


def capture_real_cli_outputs(
    repo_root: Path,
    pdf_path: Path,
    temp_parent: Path,
) -> CapturedOutputs:
    """Execute real pdftoqa CLI commands in an isolated TemporaryDirectory."""
    temp_parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".pdftoqa_gif_", dir=temp_parent) as tmp_str:
        tmp_dir = Path(tmp_str)
        demo_dir = tmp_dir / "demo"
        eval_dir = tmp_dir / "eval"
        chart_path = tmp_dir / "eval_before_after.png"

        def _run_pdftoqa(args: list[str]) -> str:
            proc = subprocess.run(
                [sys.executable, "-m", "pdftoqa", *args],
                cwd=repo_root,
                capture_output=True,
                text=True,
                check=True,
            )
            return proc.stdout

        presets_raw = _run_pdftoqa(["presets"])
        demo_raw = _run_pdftoqa(
            [
                "demo",
                "--pdf",
                str(pdf_path),
                "--output-dir",
                str(demo_dir),
            ]
        )
        eval_raw = _run_pdftoqa(
            [
                "eval",
                "--pdf",
                str(pdf_path),
                "--output-dir",
                str(eval_dir),
                "--chart-out",
                str(chart_path),
                "--mode",
                "offline",
            ]
        )

        # Ordered longest-first so nested paths sanitize cleanly.
        replacements = [
            (str(chart_path.resolve()), "assets/images/eval_before_after.png"),
            (str(chart_path), "assets/images/eval_before_after.png"),
            (str(eval_dir.resolve()), "eval/results"),
            (str(eval_dir), "eval/results"),
            (str(demo_dir.resolve()), "examples"),
            (str(demo_dir), "examples"),
            (str(tmp_dir.resolve()), "examples"),
            (str(tmp_dir), "examples"),
            (str(repo_root.resolve()) + "/", ""),
            (str(repo_root) + "/", ""),
        ]

        presets_lines = [
            line.rstrip()
            for line in _sanitize_text(presets_raw, replacements).splitlines()
            if line.strip()
        ]
        demo_lines = [
            line.rstrip()
            for line in _sanitize_text(demo_raw, replacements).splitlines()
            if line.strip()
        ]
        eval_lines = [
            line.rstrip()
            for line in _sanitize_text(eval_raw, replacements).splitlines()
            if line.strip()
        ]

        forbidden = [
            tmp_dir.name,
            str(tmp_dir),
            str(Path.home()),
            "/var/folders/",
        ]
        _assert_no_leaked_paths(presets_lines + demo_lines + eval_lines, forbidden)

        return CapturedOutputs(
            presets_lines=presets_lines,
            demo_lines=demo_lines,
            eval_lines=eval_lines,
        )


def _format_presets_display(raw_lines: list[str]) -> list[TerminalLine]:
    """Parse real `pdftoqa presets` stdout into compact styled terminal rows."""
    styled: list[TerminalLine] = [
        TerminalLine(
            spans=(
                (
                    f"{'PRESET':<13} {'SCOPE':<7} {'ENDPOINT':<25} {'DEFAULT MODEL'}",
                    ACCENT_CYAN,
                    True,
                ),
            )
        ),
        TerminalLine(spans=(("-" * 86, BORDER_COLOR, False),)),
    ]

    # Parse tabular lines produced by `pdftoqa presets` (skip header and divider).
    for line in raw_lines[2:]:
        parts = re.split(r"\s{2,}", line.strip(), maxsplit=4)
        if len(parts) < 4:
            continue
        preset, kind, endpoint = parts[0], parts[1], parts[2]
        # Model identifiers never contain spaces; split off description if column touched.
        model = parts[3].split()[0]
        if len(model) > 38:
            model = model[:37] + "…"

        if kind == "local_openai":
            scope = "local"
            preset_color = ACCENT_TEAL
            scope_color = ACCENT_EMERALD
            endpoint_color = ACCENT_TEAL
            model_color = TEXT_PRIMARY
        elif kind == "mock":
            scope = "offline"
            preset_color = ACCENT_CYAN
            scope_color = ACCENT_EMERALD
            endpoint_color = TEXT_MUTED
            model_color = TEXT_PRIMARY
        else:
            scope = "opt-in*"
            endpoint = "(--allow-remote opt-in)"
            preset_color = TEXT_MUTED
            scope_color = ACCENT_AMBER
            endpoint_color = TEXT_DIM
            model_color = TEXT_MUTED

        styled.append(
            TerminalLine(
                spans=(
                    (f"{preset:<13} ", preset_color, kind in {"local_openai", "mock"}),
                    (f"{scope:<7} ", scope_color, False),
                    (f"{endpoint:<25} ", endpoint_color, False),
                    (model, model_color, False),
                )
            )
        )

    styled.append(TerminalLine(spans=(("", TEXT_PRIMARY, False),)))
    styled.append(
        TerminalLine(
            spans=(
                ("SSRF Guard ", ACCENT_TEAL, True),
                (
                    "127.0.0.1 / ::1 only by default · blocks 169.254/16 & remote DNS",
                    TEXT_MUTED,
                    False,
                ),
            )
        )
    )
    styled.append(
        TerminalLine(
            spans=(
                ("* opt-in   ", ACCENT_AMBER, True),
                (
                    "Cloud adapters disabled unless --allow-remote is passed explicitly",
                    TEXT_DIM,
                    False,
                ),
            )
        )
    )
    return styled


def _style_demo_line(line: str) -> TerminalLine:
    """Apply terminal syntax highlighting to a real `pdftoqa demo` stdout line."""
    if line.startswith("==="):
        return TerminalLine(spans=((line, ACCENT_INDIGO, True),))

    if ":" in line:
        prefix, rest = line.split(":", 1)
        if prefix.strip().startswith(("1.", "2.", "3.", "4.")):
            # Highlight key metrics/paths in step lines.
            if "verified /" in rest:
                return TerminalLine(
                    spans=(
                        (prefix + ":", ACCENT_TEAL, True),
                        (rest, ACCENT_EMERALD, False),
                    )
                )
            return TerminalLine(
                spans=(
                    (prefix + ":", ACCENT_TEAL, True),
                    (rest, TEXT_PRIMARY, False),
                )
            )
        if "Removed" in prefix:
            return TerminalLine(
                spans=(
                    (prefix + ":", ACCENT_AMBER, True),
                    (rest, TEXT_MUTED, False),
                )
            )

    if "->" in line:
        left, right = line.split("->", 1)
        return TerminalLine(
            spans=(
                (left, ACCENT_CYAN, False),
                ("->", TEXT_DIM, False),
                (right, TEXT_PRIMARY, False),
            )
        )

    return TerminalLine(spans=((line, TEXT_PRIMARY, False),))


_METRIC_ROW_RE = re.compile(
    r"^(\s+[A-Za-z0-9 ()-]+?\s*:\s*)(\d+\.\d+)%(\s*->\s*)(\d+\.\d+)%\s*$"
)


def _style_eval_line(line: str) -> TerminalLine:
    """Apply syntax highlighting and inline delta bar metadata to real `pdftoqa eval` lines."""
    if line.startswith("==="):
        return TerminalLine(spans=((line, ACCENT_INDIGO, True),))

    if line.startswith("PDF:"):
        return TerminalLine(spans=((line, ACCENT_CYAN, True),))

    match = _METRIC_ROW_RE.match(line)
    if match:
        label, before_s, arrow, after_s = match.groups()
        before_val = float(before_s)
        after_val = float(after_s)
        delta = after_val - before_val
        return TerminalLine(
            spans=(
                (label, TEXT_PRIMARY, False),
                (f"{before_val:5.1f}%", ACCENT_AMBER, False),
                (arrow, TEXT_DIM, False),
                (f"{after_val:5.1f}%", ACCENT_EMERALD, True),
                (f"  (+{delta:4.1f}pp)", ACCENT_TEAL, False),
            ),
            metric_bar=(before_val, after_val),
        )

    if line.startswith(("Summary JSON", "Chart PNG")):
        label, rest = line.split(":", 1)
        return TerminalLine(
            spans=(
                (label + ":", TEXT_MUTED, True),
                (rest, ACCENT_CYAN, False),
            )
        )

    if line.startswith("Note"):
        label, rest = line.split(":", 1)
        return TerminalLine(
            spans=(
                (label + ":", ACCENT_AMBER, True),
                (rest, TEXT_MUTED, False),
            )
        )

    return TerminalLine(spans=((line, TEXT_PRIMARY, False),))


def _prompt_line(cmd_text: str, *, show_cursor: bool = False) -> TerminalLine:
    """Construct a shell prompt line with optional block cursor."""
    spans: list[Span] = [
        ("airgap", ACCENT_TEAL, True),
        (":", TEXT_DIM, False),
        ("~/pdftoqa", ACCENT_INDIGO, True),
        ("$ ", TEXT_MUTED, True),
        (cmd_text, TEXT_BRIGHT, True),
    ]
    if show_cursor:
        spans.append(("█", ACCENT_TEAL, False))
    return TerminalLine(spans=tuple(spans))


def _render_frame(
    *,
    width: int,
    height: int,
    lines: list[TerminalLine],
    step_label: str,
    fonts: dict[str, ImageFont.FreeTypeFont | ImageFont.ImageFont],
    scene_banner: str | None = None,
) -> Image.Image:
    """Render one crisp 720x420 dark-terminal RGB frame."""
    img = Image.new("RGB", (width, height), BG_COLOR)
    draw = ImageDraw.Draw(img)

    # Outer 1px border.
    draw.rectangle([0, 0, width - 1, height - 1], outline=BORDER_COLOR, width=1)

    # Title bar.
    draw.rectangle([1, 1, width - 2, TITLE_BAR_HEIGHT], fill=CHROME_BG)
    draw.line([(1, TITLE_BAR_HEIGHT), (width - 2, TITLE_BAR_HEIGHT)], fill=BORDER_COLOR, width=1)

    # macOS-style traffic light dots.
    dot_y = TITLE_BAR_HEIGHT // 2
    for dot_x, color in ((20, TRAFFIC_RED), (38, TRAFFIC_AMBER), (56, TRAFFIC_GREEN)):
        draw.ellipse([dot_x - 5, dot_y - 5, dot_x + 5, dot_y + 5], fill=color)

    # Centered title text.
    title_font = fonts["title"]
    title_w = draw.textlength(WINDOW_TITLE, font=title_font)
    title_x = max(76.0, (width - title_w) / 2.0 - 20.0)
    draw.text((title_x, 10), WINDOW_TITLE, font=title_font, fill=TEXT_PRIMARY)

    # Top-right air-gapped badge.
    badge_text = "127.0.0.1"
    badge_font = fonts["footer"]
    badge_w = int(draw.textlength(badge_text, font=badge_font)) + 16
    badge_x1 = width - 14
    badge_x0 = badge_x1 - badge_w
    draw.rounded_rectangle(
        [badge_x0, 7, badge_x1, TITLE_BAR_HEIGHT - 7],
        radius=8,
        fill=PILL_BG,
        outline=PILL_BORDER,
        width=1,
    )
    draw.text((badge_x0 + 8, 10), badge_text, font=badge_font, fill=ACCENT_TEAL)

    # Terminal body.
    y = TITLE_BAR_HEIGHT + BODY_PADDING_Y
    if scene_banner:
        banner_font = fonts["footer"]
        draw.text((BODY_PADDING_X, y), scene_banner, font=banner_font, fill=TEXT_DIM)
        y += LINE_HEIGHT + 4

    max_y = height - FOOTER_BAR_HEIGHT - 8
    for term_line in lines:
        if y + LINE_HEIGHT > max_y:
            break
        x = float(BODY_PADDING_X)
        for text, color, is_bold in term_line.spans:
            font = fonts["bold"] if is_bold else fonts["regular"]
            draw.text((x, y), text, font=font, fill=color)
            x += draw.textlength(text, font=font)

        if term_line.metric_bar is not None:
            before_pct, after_pct = term_line.metric_bar
            bar_x0 = 468
            bar_x1 = width - 18
            bar_w = bar_x1 - bar_x0
            bar_y0 = y + 3
            bar_y1 = y + 13
            draw.rounded_rectangle(
                [bar_x0, bar_y0, bar_x1, bar_y1],
                radius=3,
                fill=BAR_TRACK,
                outline=BORDER_COLOR,
                width=1,
            )
            after_w = max(2, int(bar_w * (after_pct / 100.0)))
            before_w = max(2, int(bar_w * (before_pct / 100.0)))
            draw.rounded_rectangle(
                [bar_x0, bar_y0, bar_x0 + after_w, bar_y1],
                radius=3,
                fill=BAR_VERIFIED,
            )
            draw.rounded_rectangle(
                [bar_x0, bar_y0, bar_x0 + before_w, bar_y1],
                radius=3,
                fill=BAR_RAW,
            )
            # Crisp amber notch separating raw baseline from curation gain.
            marker_x = bar_x0 + before_w
            draw.line([(marker_x, bar_y0 - 1), (marker_x, bar_y1 + 1)], fill=ACCENT_AMBER, width=2)

        y += LINE_HEIGHT

    # Bottom status/footer bar.
    footer_y0 = height - FOOTER_BAR_HEIGHT
    draw.rectangle([1, footer_y0, width - 2, height - 2], fill=CHROME_BG)
    draw.line([(1, footer_y0), (width - 2, footer_y0)], fill=BORDER_COLOR, width=1)

    footer_font = fonts["footer"]
    draw.text((BODY_PADDING_X, footer_y0 + 8), FOOTER_TEXT, font=footer_font, fill=TEXT_MUTED)

    step_w = draw.textlength(step_label, font=footer_font)
    draw.text(
        (width - BODY_PADDING_X - step_w, footer_y0 + 8),
        step_label,
        font=footer_font,
        fill=ACCENT_TEAL,
    )

    return img


def _typing_prefixes(command: str, steps: int) -> list[str]:
    """Split a CLI command into smooth progressive typing prefixes."""
    if steps <= 1 or len(command) <= 1:
        return [command]
    prefixes: list[str] = []
    for idx in range(1, steps + 1):
        cut = max(1, round(len(command) * idx / steps))
        prefix = command[:cut]
        if not prefixes or prefix != prefixes[-1]:
            prefixes.append(prefix)
    if prefixes[-1] != command:
        prefixes[-1] = command
    return prefixes


def build_frame_sequence(
    outputs: CapturedOutputs,
    *,
    width: int,
    height: int,
) -> tuple[list[Image.Image], list[int]]:
    """Build the 3-scene terminal animation frames and per-frame durations (ms)."""
    fonts = _load_fonts()
    frames: list[Image.Image] = []
    durations: list[int] = []

    def _add(
        lines: list[TerminalLine],
        duration_ms: int,
        step_label: str,
        scene_banner: str | None = None,
    ) -> None:
        frames.append(
            _render_frame(
                width=width,
                height=height,
                lines=lines,
                step_label=step_label,
                fonts=fonts,
                scene_banner=scene_banner,
            )
        )
        durations.append(duration_ms)

    # ── Scene 1: $ pdftoqa presets (13 frames) ──
    s1_banner = "# Step 1/3 · Inspect loopback-guarded local presets (zero cloud lock-in)"
    s1_step = "1/3 presets"
    _add([_prompt_line("", show_cursor=True)], 280, s1_step, s1_banner)
    for partial in _typing_prefixes("pdftoqa presets", steps=6):
        _add([_prompt_line(partial, show_cursor=True)], 85, s1_step, s1_banner)

    preset_styled = _format_presets_display(outputs.presets_lines)
    _add([_prompt_line("pdftoqa presets")], 120, s1_step, s1_banner)

    # Reveal preset table progressively in 4 crisp chunks.
    reveal_counts = [4, 6, 8, len(preset_styled)]
    for count in reveal_counts:
        _add(
            [_prompt_line("pdftoqa presets"), *preset_styled[:count]],
            120,
            s1_step,
            s1_banner,
        )
    # Hold Scene 1 for comfortable reading.
    _add(
        [
            _prompt_line("pdftoqa presets"),
            *preset_styled,
            TerminalLine(spans=(("", TEXT_PRIMARY, False),)),
            _prompt_line("", show_cursor=True),
        ],
        1600,
        s1_step,
        s1_banner,
    )

    # ── Scene 2: $ make demo (14 frames) ──
    s2_banner = "# Step 2/3 · Run deterministic air-gapped PDF → verified QA → SFT JSONL"
    s2_step = "2/3 demo"
    _add([_prompt_line("", show_cursor=True)], 220, s2_step, s2_banner)
    for partial in _typing_prefixes("make demo", steps=5):
        _add([_prompt_line(partial, show_cursor=True)], 85, s2_step, s2_banner)

    demo_styled = [_style_demo_line(line) for line in outputs.demo_lines]
    # Stream real 4-step pipeline output cleanly.
    demo_steps = [1, 2, 3, 4, 5, 6, len(demo_styled)]
    for count in demo_steps:
        clipped = min(count, len(demo_styled))
        _add(
            [_prompt_line("make demo"), *demo_styled[:clipped]],
            170,
            s2_step,
            s2_banner,
        )
    # Hold Scene 2.
    _add(
        [
            _prompt_line("make demo"),
            *demo_styled,
            TerminalLine(spans=(("", TEXT_PRIMARY, False),)),
            TerminalLine(
                spans=(
                    ("✓ ", ACCENT_EMERALD, True),
                    (
                        "Zero API keys · Zero network · Alpaca + ChatML JSONL exported",
                        ACCENT_TEAL,
                        False,
                    ),
                )
            ),
        ],
        1800,
        s2_step,
        s2_banner,
    )

    # ── Scene 3: $ make eval (16 frames) ──
    s3_banner = "# Step 3/3 · Reproduce offline Before/After curation quality benchmark"
    s3_step = "3/3 eval"
    _add([_prompt_line("", show_cursor=True)], 220, s3_step, s3_banner)
    for partial in _typing_prefixes("make eval", steps=5):
        _add([_prompt_line(partial, show_cursor=True)], 85, s3_step, s3_banner)

    eval_styled = [_style_eval_line(line) for line in outputs.eval_lines]
    # Reveal header+PDF summary, then each of the 4 metric bars, then artifacts+note.
    eval_steps = [2, 3, 4, 5, 6, 7, 8, len(eval_styled)]
    for count in eval_steps:
        clipped = min(count, len(eval_styled))
        _add(
            [_prompt_line("make eval"), *eval_styled[:clipped]],
            175,
            s3_step,
            s3_banner,
        )

    final_lines = [
        _prompt_line("make eval"),
        *eval_styled,
        TerminalLine(spans=(("", TEXT_PRIMARY, False),)),
        TerminalLine(
            spans=(
                ("✓ ", ACCENT_EMERALD, True),
                (
                    "Verified SFT ready for Unsloth / Apple MLX LoRA → tune-shrink-serve",
                    ACCENT_TEAL,
                    True,
                ),
            )
        ),
    ]
    # Final comfortable hold frame (2.5s).
    _add(final_lines, 2500, s3_step, s3_banner)

    return frames, durations


def save_optimized_gif(
    frames: list[Image.Image],
    durations: list[int],
    output_path: Path,
    *,
    colors: int = 64,
) -> dict[str, int]:
    """Quantize frames with crisp non-dithered palette and save an optimized GIF."""
    if not frames:
        raise ValueError("Cannot save GIF with zero frames.")
    if len(frames) > TARGET_MAX_FRAMES:
        raise ValueError(
            f"Generated {len(frames)} frames, exceeding target cap of {TARGET_MAX_FRAMES}."
        )

    # Build a shared adaptive palette from key representative frames so text stays crisp
    # and GIF inter-frame delta compression stays ultra-lightweight.
    sample_indices = sorted(
        {
            0,
            len(frames) // 4,
            len(frames) // 2,
            (3 * len(frames)) // 4,
            len(frames) - 1,
        }
    )
    w, h = frames[0].size
    strip = Image.new("RGB", (w, h * len(sample_indices)), BG_COLOR)
    for slot, idx in enumerate(sample_indices):
        strip.paste(frames[idx], (0, slot * h))

    palette_img = strip.quantize(
        colors=colors,
        method=Image.Quantize.MEDIANCUT,
        dither=Image.Dither.NONE,
    )
    quantized = [
        frame.quantize(palette=palette_img, dither=Image.Dither.NONE) for frame in frames
    ]

    output_path.parent.mkdir(parents=True, exist_ok=True)
    quantized[0].save(
        output_path,
        format="GIF",
        save_all=True,
        append_images=quantized[1:],
        duration=durations,
        loop=0,
        optimize=True,
    )

    size_bytes = output_path.stat().st_size
    with Image.open(output_path) as check:
        out_w, out_h = check.size
        out_frames = getattr(check, "n_frames", 1)

    if out_w > MAX_WIDTH_PX:
        raise RuntimeError(f"GIF width {out_w}px exceeds {MAX_WIDTH_PX}px budget.")
    if out_frames > MAX_FRAMES:
        raise RuntimeError(f"GIF frame count {out_frames} exceeds {MAX_FRAMES} budget.")
    if size_bytes > MAX_SIZE_BYTES:
        raise RuntimeError(f"GIF size {size_bytes:,} bytes exceeds {MAX_SIZE_BYTES:,} byte budget.")

    return {
        "width": out_w,
        "height": out_h,
        "frames": out_frames,
        "size_bytes": size_bytes,
    }


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for GIF rendering."""
    parser = argparse.ArgumentParser(
        description="Render a lightweight terminal demo GIF from real offline pdftoqa CLI output."
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("assets/images/demo.gif"),
        help="Output GIF path (default: assets/images/demo.gif).",
    )
    parser.add_argument(
        "--pdf",
        type=Path,
        default=Path("examples/sample_airgap_handbook.pdf"),
        help="Input PDF used for demo & eval runs.",
    )
    parser.add_argument(
        "--width",
        type=int,
        default=DEFAULT_WIDTH,
        help=f"Output GIF width in pixels (<= {MAX_WIDTH_PX}, default: {DEFAULT_WIDTH}).",
    )
    parser.add_argument(
        "--height",
        type=int,
        default=DEFAULT_HEIGHT,
        help=f"Output GIF height in pixels (default: {DEFAULT_HEIGHT}).",
    )
    parser.add_argument(
        "--colors",
        type=int,
        default=64,
        help="Adaptive palette color count (64-128 recommended, default: 64).",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """Run real pdftoqa CLI commands and render the optimized terminal demo GIF."""
    args = parse_args(argv)
    if args.width > MAX_WIDTH_PX:
        raise SystemExit(f"Error: --width {args.width} exceeds {MAX_WIDTH_PX}px budget.")

    repo_root = Path(__file__).resolve().parent.parent
    pdf_path = args.pdf if args.pdf.is_absolute() else (repo_root / args.pdf)
    output_path = args.output if args.output.is_absolute() else (repo_root / args.output)

    if not pdf_path.is_file():
        raise SystemExit(f"Error: input PDF not found: {pdf_path}")

    outputs = capture_real_cli_outputs(
        repo_root=repo_root,
        pdf_path=pdf_path,
        temp_parent=output_path.parent,
    )
    frames, durations = build_frame_sequence(
        outputs,
        width=args.width,
        height=args.height,
    )
    stats = save_optimized_gif(
        frames,
        durations,
        output_path,
        colors=args.colors,
    )
    print(
        f"[render_demo_gif] Saved {output_path.relative_to(repo_root)} "
        f"({stats['width']}x{stats['height']}px, {stats['frames']} frames, "
        f"{stats['size_bytes']:,} bytes / {stats['size_bytes'] / 1024:.1f} KB)"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
