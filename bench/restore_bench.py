"""Measure how well the tracer restores degraded vector artwork.

Each case is a random flat-color SVG. Its clean render is the ground truth; the
input is the same render shrunk, JPEG-compressed and noised. The pipeline traces
the input, and its SVG is rendered back at ground-truth size for comparison.

    .venv/bin/python bench/restore_bench.py --cases 12 --denoise なし 弱 強

Metrics (higher is better except where noted):
  psnr   PSNR in dB of the re-rendered SVG against the clean render.
  wrong  % of pixels whose nearest palette color differs from the clean render
         (lower is better); measures shape error while ignoring antialiasing.
  kib    SVG size (lower is better).
The "bicubic" row is the degraded input upscaled without tracing.
"""
import argparse
import io
import math
import random
import sys
import tempfile
from pathlib import Path

import numpy as np
import resvg_py
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import trace  # noqa: E402

SIZE = 512
COLORS = ["#d62828", "#1d3557", "#2a9d8f", "#f4a261", "#6a4c93", "#111111", "#ffb703"]


def blob(rng, cx, cy, r):
    points = [(cx + r * rng.uniform(0.6, 1) * math.cos(a), cy + r * rng.uniform(0.6, 1) * math.sin(a))
              for a in (2 * math.pi * i / 6 for i in range(6))]
    d = f"M{(points[0][0] + points[1][0]) / 2:.1f} {(points[0][1] + points[1][1]) / 2:.1f}"
    for i in range(6):
        p, q = points[(i + 1) % 6], points[(i + 2) % 6]
        d += f"Q{p[0]:.1f} {p[1]:.1f} {(p[0] + q[0]) / 2:.1f} {(p[1] + q[1]) / 2:.1f}"
    return f'<path d="{d}Z"'


def artwork(rng, kind):
    shapes = []
    palette = rng.sample(COLORS, 5)
    for _ in range(rng.randint(4, 7)):
        cx, cy, r = rng.uniform(80, 432), rng.uniform(80, 432), rng.uniform(30, 110)
        if kind == "lineart":
            points = " ".join(f"{rng.uniform(40, 472):.1f},{rng.uniform(40, 472):.1f}" for _ in range(3))
            width = rng.choice([4, 6, 9])
            shapes.append(f'<polyline points="{points}" fill="none" stroke="#111" stroke-width="{width}" '
                          f'stroke-linejoin="round" stroke-linecap="round"/>')
            shapes.append(f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="{r / 2:.1f}" fill="none" stroke="#111" stroke-width="{width}"/>')
            continue
        shape = rng.choice(["circle", "rect", "polygon", "blob"])
        fill = f'fill="{rng.choice(palette)}"'
        if shape == "circle":
            shapes.append(f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="{r:.1f}" {fill}/>')
        elif shape == "rect":
            shapes.append(f'<rect x="{cx - r:.1f}" y="{cy - r / 2:.1f}" width="{2 * r:.1f}" height="{r:.1f}" '
                          f'transform="rotate({rng.uniform(-30, 30):.1f} {cx:.1f} {cy:.1f})" {fill}/>')
        elif shape == "polygon":
            n = rng.choice([3, 5, 6])
            points = " ".join(f"{cx + r * math.cos(2 * math.pi * i / n + 0.3):.1f},{cy + r * math.sin(2 * math.pi * i / n + 0.3):.1f}"
                              for i in range(n))
            shapes.append(f'<polygon points="{points}" {fill}/>')
        else:
            shapes.append(blob(rng, cx, cy, r) + f" {fill}/>")
    if kind == "color":
        # Thin strokes, about 1-1.5 px once the input is shrunk to 128 px, catch filters that erase detail.
        for _ in range(2):
            points = " ".join(f"{rng.uniform(40, 472):.1f},{rng.uniform(40, 472):.1f}" for _ in range(2))
            shapes.append(f'<polyline points="{points}" fill="none" stroke="{rng.choice(palette)}" '
                          f'stroke-width="{rng.choice([4, 6])}" stroke-linecap="round"/>')
    body = "".join(shapes)
    return (f'<svg xmlns="http://www.w3.org/2000/svg" width="{SIZE}" height="{SIZE}" viewBox="0 0 {SIZE} {SIZE}">'
            f'<rect width="100%" height="100%" fill="#fff"/>{body}</svg>'), ["#ffffff", "#111111"] + palette


def render(svg, size=SIZE):
    png = resvg_py.svg_to_bytes(svg_string=svg, width=size, height=size, background="#ffffff")
    return Image.open(io.BytesIO(bytes(png))).convert("RGB")


def degrade(image, rng, edge, aliased=False):
    small = image.resize((edge, edge), Image.Resampling.NEAREST if aliased else Image.Resampling.LANCZOS)
    buffer = io.BytesIO()
    small.save(buffer, "JPEG", quality=rng.choice([30, 45, 60]))
    noisy = np.asarray(Image.open(buffer).convert("RGB"), dtype=np.float32)
    noisy += np.random.default_rng(rng.randrange(2**32)).normal(0, 6, noisy.shape)
    return Image.fromarray(noisy.clip(0, 255).astype(np.uint8))


def nearest(image, palette):
    colors = np.array([[int(c[i:i + 2], 16) for i in (1, 3, 5)] for c in palette], dtype=np.int32)
    pixels = np.asarray(image, dtype=np.int32).reshape(-1, 1, 3)
    return ((pixels - colors) ** 2).sum(-1).argmin(-1)


def score(output, truth, palette):
    a, b = np.asarray(output, dtype=np.float64), np.asarray(truth, dtype=np.float64)
    mse = ((a - b) ** 2).mean()
    psnr = 99.0 if mse == 0 else 10 * math.log10(255**2 / mse)
    wrong = 100 * (nearest(output, palette) != nearest(truth, palette)).mean()
    return psnr, wrong


def run_case(degraded, color, preset, denoise, engine):
    with tempfile.TemporaryDirectory() as temp:
        directory = Path(temp)
        degraded.save(directory / "input.png")
        code = trace.convert(directory, color, preset, denoise, engine)
        if code:
            raise RuntimeError(f"convert exited {code}")
        svg = (directory / "output.svg").read_text(encoding="utf-8")
    return render(svg), len(svg.encode()) / 1024


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cases", type=int, default=12)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--edge", type=int, nargs="+", default=[128, 192], help="degraded input sizes")
    parser.add_argument("--preset", nargs="+", default=["標準"])
    parser.add_argument("--denoise", nargs="+", default=["off"])
    parser.add_argument("--engine", default="vtracer", choices=["vtracer", "palette"])
    parser.add_argument("--kind", default="color", choices=["color", "lineart"])
    parser.add_argument("--aliased", action="store_true", help="shrink without antialiasing, like pixel art")
    parser.add_argument("--save", type=Path, help="directory for sample images of the first case")
    args = parser.parse_args()

    rng = random.Random(args.seed)
    cases = []
    for i in range(args.cases):
        svg, palette = artwork(rng, args.kind)
        truth = render(svg)
        cases.append((truth, palette, degrade(truth, rng, args.edge[i % len(args.edge)], args.aliased)))

    color = "白黒" if args.kind == "lineart" else "カラー"
    rows = [("bicubic", "-", [(*score(d.resize(t.size, Image.Resampling.BICUBIC), t, p), float("nan")) for t, p, d in cases])]
    for preset in args.preset:
        for denoise in args.denoise:
            results = []
            for index, (truth, palette, degraded) in enumerate(cases):
                output, kib = run_case(degraded, color, preset, denoise, args.engine)
                results.append((*score(output, truth, palette), kib))
                if args.save and index == 0:
                    args.save.mkdir(parents=True, exist_ok=True)
                    truth.save(args.save / "truth.png")
                    degraded.save(args.save / "degraded.png")
                    output.save(args.save / f"restored-{preset}-{denoise}.png")
            rows.append((preset, denoise, results))

    print(f"{args.cases} {args.kind}{' aliased' if args.aliased else ''} cases, input edge {args.edge}, engine {args.engine}")
    print(f"{'preset':8} {'denoise':8} {'psnr':>7} {'wrong%':>7} {'kib':>7}")
    for preset, denoise, results in rows:
        psnr, wrong, kib = (float(np.mean(column)) for column in zip(*results))
        print(f"{preset:8} {denoise:8} {psnr:7.2f} {wrong:7.2f} {kib:7.1f}")


if __name__ == "__main__":
    main()
