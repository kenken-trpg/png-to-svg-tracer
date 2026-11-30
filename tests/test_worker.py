"""The worker as app.py runs it: arguments, exit codes, and the SVG each mode writes."""
import re
from xml.etree import ElementTree as ET

import numpy as np
import pytest
from PIL import Image

from conftest import line_art, logo, needs_potrace, psnr, ramp, render
from tracer import settings
from tracer.worker import main, parse

SVG = "{http://www.w3.org/2000/svg}"


def fills(svg):
    return set(re.findall(rb'fill="(#[0-9a-f]{6})"', svg))


class TestArguments:
    @pytest.mark.parametrize("argv", [
        ["d", "カラー", "標準", "off"],
        ["d", "白黒", "シンプル", "restore", "palette"],
        ["d", "線画", "高精細", "denoise", "vtracer"],
        ["d", "カラー", "標準", "restore", "colors=8", "background=transparent"],
        ["d", "カラー", "標準", "off", "colors=auto", "background=keep"],
    ])
    def test_accepts_what_the_app_sends(self, argv):
        job, _, options = parse(argv)
        assert job == "convert"
        assert options["color"] == argv[1]

    @pytest.mark.parametrize("argv", [
        [],
        ["d", "カラー", "標準"],
        ["d", "color", "標準", "off"],
        ["d", "カラー", "fine", "off"],
        ["d", "カラー", "標準", "sharpen"],
        ["d", "カラー", "標準", "off", "potrace"],
        ["d", "カラー", "標準", "off", "colors=5"],
        ["d", "カラー", "標準", "off", "colors=999999999"],
        ["d", "カラー", "標準", "off", "background=red"],
        ["d", "カラー", "標準", "off", "preset=高精細"],
        ["d", "カラー", "標準", "off", "colors=8", "colors=4"],
        ["d", "カラー", "標準", "off", "palette", "palette"],
        ["d", "カラー", "標準", "off", "directory=/etc"],
        ["d", "render", "3"],
        ["d", "render", "-1"],
        ["d", "render", "2x"],
    ])
    def test_rejects_anything_else(self, argv):
        with pytest.raises(ValueError):
            parse(argv)
        assert main(argv) == settings.BAD_ARGUMENTS

    def test_render_zoom(self):
        assert parse(["d", "render", "4"]) == ("render", parse(["d", "render", "4"])[1], {"zoom": 4})


class TestInputs:
    def test_unreadable_file(self, convert):
        code, *_ = convert(None, "カラー", "標準", "off", raw=b"not an image")
        assert code == settings.UNREADABLE

    def test_other_format_with_png_name(self, convert):
        import io
        buffer = io.BytesIO()
        logo(32).save(buffer, "GIF")
        code, *_ = convert(None, "カラー", "標準", "off", raw=buffer.getvalue())
        assert code == settings.UNREADABLE

    def test_too_many_pixels(self, convert):
        # Over the pixel limit before decoding: a flat PNG this large is only a few KiB.
        code, *_ = convert(Image.new("L", (4001, 4001)), "カラー", "標準", "off")
        assert code == settings.TOO_LARGE

    def test_jpeg_and_exif_rotation(self, convert):
        import io
        image = logo(96).crop((0, 0, 96, 64))
        exif = Image.Exif()
        exif[0x0112] = 6  # rotated 90 degrees: shown 64 wide, 96 high
        buffer = io.BytesIO()
        image.save(buffer, "JPEG", quality=90, exif=exif)
        code, svg, *_ = convert(None, "カラー", "標準", "off", raw=buffer.getvalue())
        assert code == 0
        root = ET.fromstring(svg)
        assert (root.get("width"), root.get("height")) == ("64", "96")


class TestModes:
    @pytest.mark.parametrize("repair", settings.REPAIRS)
    @pytest.mark.parametrize("preset", settings.PRESETS)
    def test_color_logo(self, convert, preset, repair):
        image = logo()
        code, svg, directory, result = convert(image, "カラー", preset, repair)
        assert code == 0, result.stderr.decode()
        root = ET.fromstring(svg)
        assert (root.get("width"), root.get("height")) == ("192", "192")
        assert (directory / "preview.png").exists()
        assert psnr(svg, image) > 24

    def test_restore_draws_flat_colors_and_shapes(self, convert):
        image = logo()
        code, svg, *_ = convert(image, "カラー", "標準", "restore")
        assert code == 0
        assert len(fills(svg)) <= 6
        assert psnr(svg, image) > 27
        assert len(svg) < 8 * 1024

    def test_black_and_white(self, convert):
        image = line_art()
        code, svg, *_ = convert(image, "白黒", "標準", "restore")
        assert code == 0
        drawn = render(svg, image.size).mean(-1)
        assert set(np.unique(drawn > 128)) == {False, True}
        assert psnr(svg, image) > 18

    def test_line_art_is_strokes(self, convert):
        image = line_art()
        code, svg, *_ = convert(image, "線画", "標準", "off")
        assert code == 0
        root = ET.fromstring(svg)
        widths = sorted(float(p.get("stroke-width")) for p in root.iter(SVG + "path") if p.get("stroke-width"))
        assert widths, "no stroke paths"
        # Lines of about 6 and 12 px at 192 px, traced at 4x and shown at the input's size.
        viewbox = float(root.get("viewBox").split()[2])
        scale = viewbox / float(root.get("width"))
        assert any(abs(w / scale - 6) < 1.5 for w in widths)
        assert any(abs(w / scale - 11.5) < 2.5 for w in widths)

    def test_color_limit(self, convert):
        code, svg, *_ = convert(logo(), "カラー", "標準", "off", "colors=3")
        assert code == 0
        assert len(fills(svg)) <= 3

    def test_transparent_background(self, convert):
        image = logo()
        code, svg, *_ = convert(image, "カラー", "標準", "restore", "background=transparent")
        assert code == 0
        import resvg_py
        png = resvg_py.svg_to_bytes(svg_string=svg.decode(), width=192, height=192)
        import io
        alpha = np.asarray(Image.open(io.BytesIO(bytes(png))).convert("RGBA"))[..., 3]
        assert alpha[:4, :4].max() == 0, "the white paper is still drawn"
        assert alpha[58, 54] == 255  # the middle of the red circle

    def test_gradient(self, convert):
        image = ramp()
        code, svg, *_ = convert(image, "カラー", "標準", "restore")
        assert code == 0
        assert b"linearGradient" in svg
        assert psnr(svg, image) > 30

    @needs_potrace
    @pytest.mark.parametrize("color", settings.COLOR_MODES)
    def test_fallback_engine(self, convert, color):
        image = line_art() if color != "カラー" else logo()
        code, svg, *_ = convert(image, color, "標準", "restore", "palette")
        assert code == 0
        assert psnr(svg, image) > 18

    @pytest.mark.parametrize("zoom", settings.ZOOMS)
    def test_render(self, convert, zoom):
        from conftest import run_worker
        code, _, directory, _ = convert(logo(), "カラー", "標準", "off")
        assert code == 0
        assert run_worker(directory, "render", zoom).returncode == 0
        with Image.open(directory / "output.png") as png:
            assert png.size == (192 * zoom, 192 * zoom)


def test_svg_has_no_active_content(convert):
    """The SVG is shown in the browser and opened in editors: only shapes, no scripts or links."""
    code, svg, *_ = convert(logo(), "カラー", "標準", "restore")
    assert code == 0
    tags = {element.tag.removeprefix(SVG) for element in ET.fromstring(svg).iter()}
    assert tags <= {"svg", "g", "path", "circle", "ellipse", "defs", "linearGradient", "radialGradient", "stop"}
    assert b"href" not in svg and b"<script" not in svg and b" on" not in svg
