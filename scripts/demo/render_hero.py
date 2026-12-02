#!/usr/bin/env python3
"""Render the README hero image from real ragrep output.

Runs the quick-start queries against the sample handbook and writes the
terminal output as a static SVG. Run these commands from the repository root:

    mkdir -p data/quickstart/raw/handbook
    cp examples/quickstart/handbook.jsonl data/quickstart/raw/handbook/records.jsonl
    RAGREP_NO_DOTENV=1 RAGREP_INDEX_DIR= ragrep ingest --config examples/quickstart/config.toml
    python3 scripts/demo/render_hero.py --out docs/assets/hero.svg

Use the same ragrep binary for ingest and render. If it is outside PATH, use
its path for ingest and pass that path to --binary when you render.
The script replaces the output only after it checks the expected results.
"""

import argparse
import html
import os
import re
import shlex
import shutil
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT / "examples/quickstart/config.toml"
COMMANDS = (
    (
        'ragrep "I can\'t log in" -m grep',
        "exact match finds nothing",
        "0 chunks match 'I can't log in'",
    ),
    (
        'ragrep "I can\'t log in" -n 1 -c 96',
        "hybrid finds the answer",
        "[1] [handbook] How sign-in works",
    ),
    ('ragrep "RL-1007" -n 1 -c 96', "and still nails exact codes", "[1] [handbook] API rate limits"),
)
ANSI = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")


def run(binary: str, cmd: str, env: dict[str, str]) -> list[str]:
    """Run a quick-start query and return the lines to render."""
    argv = shlex.split(cmd)
    argv[0] = binary
    argv += ["--config", str(CONFIG)]
    out = subprocess.run(argv, cwd=ROOT, env=env, capture_output=True, text=True, check=True).stdout
    lines = []
    for line in ANSI.sub("", out).splitlines():
        s = line.rstrip()
        if not s.strip() or s.lstrip().startswith(("id:", "record_id:", "(")):
            continue
        if s.startswith("Top "):
            continue
        lines.append(s)
    return lines


def render(blocks: list[tuple[str, str, list[str]]]) -> str:
    """Render the validated queries and their terminal output as SVG."""
    line_h, pad, font = 22, 28, 15
    widths = [len(cmd) + len(note) + 7 for cmd, note, _ in blocks]
    widths += [len(line) for _, _, output in blocks for line in output]
    width = int(max(widths) * font * 0.62) + pad * 2
    rows = []
    for cmd, note, output in blocks:
        rows.append(("cmd", cmd, note))
        for line in output:
            kind = "hit" if re.match(r"^\s*\[\d+\]", line) else "out"
            rows.append((kind, line, ""))
        rows.append(("gap", "", ""))
    rows.pop()
    height = pad * 2 + 30 + line_h * len(rows)
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'viewBox="0 0 {width} {height}" role="img" aria-label="ragrep terminal session">',
        "<style>text{font-family:ui-monospace,SFMono-Regular,Menlo,Consolas,monospace;"
        f"font-size:{font}px;white-space:pre}}"
        ".p{fill:#7ee787}.c{fill:#f0f6fc}.n{fill:#8b949e;font-style:italic}"
        ".h{fill:#79c0ff}.o{fill:#c9d1d9}</style>",
        f'<rect width="{width}" height="{height}" rx="10" fill="#0d1117"/>',
        '<circle cx="22" cy="20" r="6" fill="#ff5f57"/>'
        '<circle cx="42" cy="20" r="6" fill="#febc2e"/>'
        '<circle cx="62" cy="20" r="6" fill="#28c840"/>',
    ]
    y = pad + 30
    for kind, text, note in rows:
        t = html.escape(text)
        if kind == "cmd":
            parts.append(
                f'<text x="{pad}" y="{y}"><tspan class="p">$ </tspan>'
                f'<tspan class="c">{t}</tspan>'
                f'<tspan class="n">   # {html.escape(note)}</tspan></text>'
            )
        elif kind == "hit":
            parts.append(f'<text x="{pad}" y="{y}" class="h">{t}</text>')
        elif kind == "out":
            parts.append(f'<text x="{pad}" y="{y}" class="o">{t}</text>')
        y += line_h
    parts.append("</svg>")
    return "\n".join(parts) + "\n"


def main() -> None:
    """Validate the quick-start results and replace the hero image."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--binary", default=shutil.which("ragrep") or str(ROOT / "rust/target/release/ragrep"))
    ap.add_argument("--out", type=Path, default=ROOT / "docs/assets/hero.svg")
    args = ap.parse_args()
    binary = shutil.which(args.binary)
    if binary is None:
        ap.error(f"ragrep executable not found: {args.binary}")
    executable = str(Path(binary).resolve())
    env = os.environ.copy()
    env.pop("RAGREP_SERVER", None)
    env.pop("RAGREP_INDEX_DIR", None)
    env["RAGREP_NO_DOTENV"] = "1"
    blocks = []
    for cmd, note, expected_first_line in COMMANDS:
        try:
            output = run(executable, cmd, env)
        except subprocess.CalledProcessError as exc:
            ap.error(f"{cmd} exited with status {exc.returncode}\n{exc.stderr.strip()}")
        if not output or output[0].strip() != expected_first_line:
            ap.error(
                f"The sample handbook did not return {expected_first_line!r} for {cmd}. "
                "Run the quick-start setup in --help."
            )
        blocks.append((cmd, note, output))
    destination = args.out.resolve()
    with TemporaryDirectory(dir=destination.parent) as directory:
        staged = Path(directory) / destination.name
        staged.write_text(render(blocks), encoding="utf-8")
        staged.replace(destination)
    sys.stdout.write(f"wrote {args.out}\n")


if __name__ == "__main__":
    main()
