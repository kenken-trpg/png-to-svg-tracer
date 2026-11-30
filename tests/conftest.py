"""Synthetic test images and helpers to run the worker as the app does."""
import io
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

HAS_POTRACE = shutil.which("potrace") is not None
needs_potrace = pytest.mark.skipif(not HAS_POTRACE, reason="potrace is not installed")


def png_bytes(image):
    buffer = io.BytesIO()
    image.save(buffer, "PNG")
    return buffer.getvalue()


def logo(size=192):
    """Four flat colors on white: a circle, a rectangle, a triangle and a thin line, antialiased."""
    big = Image.new("RGB", (size * 4, size * 4), "white")
    draw = ImageDraw.Draw(big)
    s = size * 4
    draw.ellipse((0.08 * s, 0.1 * s, 0.48 * s, 0.5 * s), fill="#d62828")
    draw.rectangle((0.55 * s, 0.12 * s, 0.9 * s, 0.45 * s), fill="#1d3557")
    draw.polygon([(0.15 * s, 0.9 * s), (0.45 * s, 0.58 * s), (0.6 * s, 0.9 * s)], fill="#2a9d8f")
    draw.line((0.65 * s, 0.6 * s, 0.92 * s, 0.88 * s), fill="#1d3557", width=int(0.03 * s))
    return big.resize((size, size), Image.Resampling.LANCZOS)


def line_art(size=192):
    """Black strokes of two widths on white."""
    big = Image.new("L", (size * 4, size * 4), 255)
    draw = ImageDraw.Draw(big)
    s = size * 4
    draw.line((0.1 * s, 0.2 * s, 0.9 * s, 0.2 * s), fill=0, width=int(0.03 * s))
    draw.line((0.2 * s, 0.35 * s, 0.75 * s, 0.85 * s), fill=0, width=int(0.06 * s))
    draw.arc((0.45 * s, 0.35 * s, 0.9 * s, 0.8 * s), 200, 340, fill=0, width=int(0.03 * s))
    return big.resize((size, size), Image.Resampling.LANCZOS).convert("RGB")


def ramp(size=192):
    """A horizontal linear gradient in a rectangle on white, beside a flat square."""
    pixels = np.full((size, size, 3), 255, np.uint8)
    x = np.linspace(0, 1, size // 2)
    pixels[20:size - 20, 10:10 + size // 2] = np.stack(
        [40 + 200 * x, 80 + 120 * x, 200 - 150 * x], -1).round().astype(np.uint8)[None]
    pixels[60:130, size // 2 + 30:size // 2 + 90] = (30, 30, 30)
    return Image.fromarray(pixels)


def render(svg, size):
    """The SVG drawn over white at `size`, as an RGB array."""
    import resvg_py

    png = resvg_py.svg_to_bytes(svg_string=svg.decode() if isinstance(svg, bytes) else svg,
                                width=size[0], height=size[1], background="#ffffff")
    return np.asarray(Image.open(io.BytesIO(bytes(png))).convert("RGB"), np.float64)


def psnr(svg, image):
    drawn = render(svg, image.size)
    white = Image.new("RGBA", image.size, "white")
    white.alpha_composite(image.convert("RGBA"))
    error = ((drawn - np.asarray(white.convert("RGB"), np.float64)) ** 2).mean()
    return 10 * np.log10(255**2 / max(error, 1e-9))


def run_worker(directory, *arguments):
    return subprocess.run([sys.executable, "-m", "tracer.worker", str(directory), *map(str, arguments)],
                          cwd=ROOT, capture_output=True, timeout=120)


@pytest.fixture
def convert(tmp_path):
    """Run the worker on an image; return (exit code, SVG bytes or None, directory)."""
    def run(image, *arguments, raw=None):
        (tmp_path / "input.png").write_bytes(raw if raw is not None else png_bytes(image))
        result = run_worker(tmp_path, *arguments)
        svg = tmp_path / "output.svg"
        return result.returncode, svg.read_bytes() if result.returncode == 0 else None, tmp_path, result
    return run
