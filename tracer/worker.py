"""The conversion worker, run by app.py in a subprocess with memory and file-size limits.

    python -m tracer.worker DIR COLOR PRESET REPAIR [palette] [colors=N] [background=transparent]
    python -m tracer.worker DIR render ZOOM

DIR holds input.png; the worker writes preview.png and output.svg there (output.png for render).
The exit code is 0 or one of the codes in settings.py.
"""
import os

# One thread per library: OpenBLAS (numpy) reserves buffers for every CPU it sees, which
# exceeds the worker's address-space cap on hosts that report more CPUs than the container gets.
for variable in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ.setdefault(variable, "1")

from pathlib import Path  # noqa: E402
import errno  # noqa: E402
import re  # noqa: E402
import sys  # noqa: E402

from .palette import color_labels, on_white, palette_svg  # noqa: E402
from .repair import clear_background, denoise, restore  # noqa: E402
from .settings import (  # noqa: E402
    BACKGROUNDS, BAD_ARGUMENTS, COLOR_LIMITS, COLOR_MODES, ENGINES, MAX_OUTPUT, MAX_PIXELS, MAX_RENDER,
    MAX_UPLOAD, OUTPUT_LIMIT, PRESETS, REPAIRS, TOO_LARGE, UNREADABLE, ZOOMS, palette_colors, palette_edge,
    trace_edge,
)

SVG_TAG = re.compile(r"<svg\b[^>]*>")


def cap(kind, maximum):
    import resource

    soft, hard = resource.getrlimit(kind)
    limit = min(value for value in (soft, hard, maximum) if value != resource.RLIM_INFINITY)
    resource.setrlimit(kind, (limit, limit))


def snap_fills(svg, image):
    colors = image.getcolors(256)
    if not colors:
        return
    palette = [color[:3] for _, color in colors if color[3]]
    if not palette:
        return

    def nearest(match):
        value = match.group(1)
        rgb = tuple(int(value[i:i + 2], 16) for i in (0, 2, 4))
        best = min(palette, key=lambda c: sum((a - b) ** 2 for a, b in zip(c, rgb, strict=True)))
        return 'fill="#{:02x}{:02x}{:02x}"'.format(*best)

    text = svg.read_text(encoding="utf-8")
    svg.write_text(re.sub(r'fill="#([0-9a-fA-F]{6})"', nearest, text), encoding="utf-8")


def svg_size(tag):
    """The width and height attributes of an <svg> start tag, as written."""
    return [re.search(rf'\s{name}="([^"]*)"', tag).group(1) for name in ("width", "height")]


def fit_svg(path, width, height):
    """Show an SVG traced at a higher resolution at the input's size."""
    text = path.read_text(encoding="utf-8")
    tag = SVG_TAG.search(text).group()
    traced = svg_size(tag)
    fitted = re.sub(r'\s(?:width|height|viewBox)="[^"]*"', "", tag)[:-1]
    fitted += f' width="{width}" height="{height}" viewBox="0 0 {traced[0]} {traced[1]}">'
    path.write_text(text.replace(tag, fitted, 1), encoding="utf-8")


def convert(directory, color, preset, repair="off", engine="vtracer", colors="auto", background="keep"):
    from PIL import Image, ImageOps

    source = directory / "input.png"
    if source.stat().st_size > MAX_UPLOAD:
        return TOO_LARGE
    try:
        with Image.open(source, formats=["PNG", "JPEG"]) as image:
            if image.width * image.height > MAX_PIXELS:
                return TOO_LARGE
            image = ImageOps.exif_transpose(image)
            edge = trace_edge(preset)
            image.thumbnail((edge, edge))
            rgba = image.convert("RGBA")
            rgba.info.clear()
    except (OSError, SyntaxError, ValueError, Image.DecompressionBombError):
        return UNREADABLE
    binary = color in ("白黒", "線画")
    display, scale = rgba.size, 1
    limit = None if binary or colors == "auto" else max(2, min(256, int(colors)))
    if background == "transparent" and color != "線画":
        rgba = clear_background(rgba)
    if repair != "off" or color == "線画":
        import cv2
        cv2.setNumThreads(1)
    if repair == "denoise":
        rgba = denoise(rgba)
    if color == "線画":
        return strokes(rgba, directory, preset, engine, display)
    ramps = None
    if repair == "restore":
        rgba, scale = restore(rgba, binary, preset, palette_edge(preset) if engine == "palette" else trace_edge(preset),
                              limit)
        ramps = rgba.info.pop("ramps", None)
    elif limit and engine != "palette":
        rgba = color_labels(rgba, limit, background == "transparent").convert("RGBA")
    preview = directory / "preview.png"
    rgba.save(preview)
    svg = directory / "output.svg"
    if engine == "palette":
        palette_svg(rgba, svg, binary, preset, reach=2 * scale if repair == "restore" else 0, limit=limit,
                    clear=background == "transparent")
    else:
        scale = trace(rgba, preview, svg, binary, preset, scale)
    if scale > 1:
        fit_svg(svg, *display)
    if repair == "restore" and not binary and svg.stat().st_size < 1024**2:
        # Line art regressed in bench/restore_bench.py (crossing strokes lost detail), so only color.
        # Larger SVGs are photo-like detail rather than shapes, and the pure-Python pass gets slow.
        from . import vector
        vector.regularize(svg)
    if ramps and ramps[0]:
        from . import gradient
        gradient.apply(svg, *ramps)
    if limit and not binary and engine != "palette":
        # VTracer fills a region with the mean of the clusters it merged into it, which strays from the
        # requested number of colors; put each fill back on the nearest of them.
        snap_fills(svg, rgba)
    from . import compact
    compact.compact(svg)
    return 0


def strokes(rgba, directory, preset, engine, display):
    """Line art as centerline strokes; ink they do not explain is traced as filled outlines beneath."""
    import numpy as np
    from PIL import Image

    from . import centerline, compact

    # Thinning needs sub-pixel edges, so upscale as the restore mode does for black and white.
    ink_image, scale = restore(rgba, True, preset, palette_edge(preset))
    ink_image.save(directory / "preview.png")
    ink = np.asarray(ink_image.convert("L")) < 128
    paths, leftover = centerline.trace(ink, scale)
    svg = directory / "output.svg"
    under = ""
    if leftover.sum() > 4 * scale * scale:
        mask = Image.fromarray(np.where(leftover, 0, 255).astype(np.uint8)).convert("RGBA")
        shapes = directory / "shapes.svg"
        if engine == "palette":
            palette_svg(mask, shapes, True, preset)
        else:
            mask.save(directory / "shapes.png")
            vtrace(directory / "shapes.png", shapes, True, 8, max(1, 4 * scale // 2), 1, scale)
        text = shapes.read_text(encoding="utf-8")
        # VTracer's binary output draws only the ink; Potrace's draws the paper too, which hides
        # nothing here since it lies beneath the strokes.
        under = text[SVG_TAG.search(text).end():text.rindex("</svg>")]
    centerline.write_svg(paths, ink.shape[::-1], svg, under=under)
    if scale > 1:
        fit_svg(svg, *display)
    compact.compact(svg)
    return 0


def trace(rgba, preview, svg, binary, preset, scale):
    """Trace with VTracer; return the scale of the traced image relative to `rgba`'s display size."""
    if binary:
        mask = on_white(rgba).convert("L").point(lambda value: 255 if value >= 128 else 0)
        preview = preview.with_name("mask.png")
        mask.save(preview)
    precision, speckle, difference = {"シンプル": (5, 8, 16), "標準": (7, 4, 6), "高精細": (8, 1, 2)}[preset]
    if scale > 1:
        # Restored colors are exact, so keep every layer. Half the speck size scaled to the new
        # resolution still removes specks but keeps the strokes of small text.
        vtrace(preview, svg, binary, 8, max(1, speckle * scale // 2), 1, scale)
        return scale
    traced = trace_at_best_size(rgba, preview, svg, binary, preset, precision, speckle, difference)
    budget = palette_colors(preset)
    if binary or rgba.getcolors(budget) is not None:
        return traced
    # Photos and gradients: below full color precision VTracer chains smooth color steps into one
    # region (a photo became a single flat color), and at full precision it keeps every speck of noise.
    # Reduced to the palette the Potrace fallback uses, they trace as bands of color instead; logos
    # traced better without it in bench/restore_bench.py, so keep the clearly closer of the two.
    reduced = color_labels(rgba, budget).convert("RGBA")
    reduced_path = preview.with_name("reduced.png")
    reduced.save(reduced_path)
    other = svg.with_name("reduced.svg")
    banded = trace_at_best_size(reduced, reduced_path, other, binary, preset, 8, speckle, 1)
    if banded and (not traced or error(other, rgba) < 0.7 * error(svg, rgba)):
        other.replace(svg)
        return banded
    if not traced:
        raise OSError(errno.EFBIG, "SVG output limit")
    return traced


def trace_at_best_size(rgba, preview, svg, binary, preset, precision, speckle, difference):
    """Trace at twice the size when it fits, else at the original size; 0 if neither fits the limit."""
    from PIL import Image

    attempts = []
    if not binary and 2 * max(rgba.size) <= trace_edge(preset):
        # VTracer drops strokes about one pixel wide, such as small text and thin lines, whatever its
        # speckle filter; at twice the size it keeps them. Nearest-neighbor upscaling leaves the colors
        # as they were. The SVG grows about threefold, so fall back to the original size at the limit.
        # Specks larger than 4 cut small text apart: letters of 10-24 px text kept 93% of their ink at 4
        # but 85% at 8 (標準) and 29% at 16 (シンプル).
        doubled = preview.with_name(preview.stem + "-2x.png")
        rgba.resize((rgba.width * 2, rgba.height * 2), Image.Resampling.NEAREST).save(doubled)
        attempts.append((doubled, min(4, speckle * 2), 2))
    attempts.append((preview, speckle, 1))
    for image, speck, scale in attempts:
        try:
            vtrace(image, svg, binary, precision, speck, difference, scale)
            return scale
        except OSError as error:
            if error.errno != errno.EFBIG:
                raise
            svg.unlink(missing_ok=True)
    return 0


def error(svg, rgba):
    """Mean squared error of an SVG rendered at the size of `rgba`, both over white."""
    from io import BytesIO

    import numpy as np
    import resvg_py
    from PIL import Image

    png = resvg_py.svg_to_bytes(svg_path=str(svg), width=rgba.width, height=rgba.height, background="#ffffff")
    drawn = np.asarray(Image.open(BytesIO(bytes(png))).convert("RGB"), np.float32)
    return float(((drawn - np.asarray(on_white(rgba).convert("RGB"), np.float32)) ** 2).mean())


def vtrace(image, svg, binary, precision, speckle, difference, scale):
    import vtracer

    # Longer minimum segments smooth the upscaled outline and shrink the SVG without moving edges.
    # Positional arguments: VTracer 0.6.15 on Python 3.14 (Community Cloud) crashes with a segmentation
    # fault when given keyword arguments. None keeps a default: hierarchical, mode, corner_threshold,
    # max_iterations, splice_threshold and path_precision.
    try:
        vtracer.convert_image_to_svg_py(str(image), str(svg), "binary" if binary else "color", None, None,
                                        speckle, precision, difference, None, float(min(10, 2 + 2 * scale)),
                                        None, None, None)
    finally:
        if svg.exists() and svg.stat().st_size >= MAX_OUTPUT:
            raise OSError(errno.EFBIG, "SVG output limit")


def render(directory, zoom):
    """Rasterize the SVG at a multiple of its size, keeping the long edge within MAX_RENDER."""
    import resvg_py

    svg = directory / "output.svg"
    tag = SVG_TAG.search(svg.read_text(encoding="utf-8")).group()
    edge = max(float(re.match(r"[\d.]+", value).group()) for value in svg_size(tag))
    zoom = max(1, min(zoom, int(MAX_RENDER // edge)))
    png = resvg_py.svg_to_bytes(svg_path=str(svg), zoom=zoom, shape_rendering="geometric_precision")
    (directory / "output.png").write_bytes(png)
    return 0


def parse(argv):
    """Check the arguments; return ("render", directory, {"zoom": n}) or ("convert", directory, options).

    Only the values the app offers are accepted, so a mistaken or crafted call fails with an exit code
    instead of reaching the image code with an unexpected value.
    """
    if len(argv) == 3 and argv[1] == "render":
        if argv[2] not in {str(zoom) for zoom in ZOOMS}:
            raise ValueError(f"zoom must be one of {ZOOMS}")
        return "render", Path(argv[0]), {"zoom": int(argv[2])}
    if len(argv) < 4:
        raise ValueError("expected DIR COLOR PRESET REPAIR")
    directory, color, preset, repair, *rest = argv
    options = {"color": color, "preset": preset, "repair": repair}
    allowed = {"color": COLOR_MODES, "preset": PRESETS, "repair": REPAIRS, "engine": ENGINES, "background": BACKGROUNDS,
               "colors": ("auto", *map(str, COLOR_LIMITS))}
    for argument in rest:
        key, value = argument.split("=", 1) if "=" in argument else ("engine", argument)
        if key in options or key not in allowed:
            raise ValueError(f"unexpected argument {argument!r}")
        options[key] = value
    for key, value in options.items():
        if value not in allowed[key]:
            raise ValueError(f"{key} must be one of {allowed[key]}")
    return "convert", Path(directory), options


def main(argv):
    try:
        job, directory, options = parse(argv)
    except ValueError as problem:
        print(f"tracer.worker: {problem}", file=sys.stderr)
        return BAD_ARGUMENTS
    rendering = job == "render"
    if sys.platform != "win32":
        import resource

        cap(resource.RLIMIT_FSIZE, (64 * 1024**2) if rendering else MAX_OUTPUT + 64 * 1024)
        if sys.platform.startswith("linux"):
            # OpenCV and OpenBLAS map about 380 MiB of address space on import while using little of it:
            # repairing a 1,024 px image peaked at 486 MiB mapped but 140 MiB resident on Linux arm64.
            # Line art and a transparent background also need more: VTracer ran out at 448 MiB tracing a
            # 512 px photo with its background cleared.
            repairing = not rendering and (options["repair"] != "off" or options["color"] == "線画"
                                           or options.get("background") == "transparent")
            cap(resource.RLIMIT_AS, (640 if repairing else 448) * 1024**2)
    try:
        if rendering:
            return render(directory, **options)
        return convert(directory, **options)
    except OSError as problem:
        if problem.errno == errno.EFBIG:
            return OUTPUT_LIMIT
        raise


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
