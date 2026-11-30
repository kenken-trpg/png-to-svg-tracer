import os

# One thread per library: OpenBLAS (numpy) reserves buffers for every CPU it sees, which
# exceeds the worker's address-space cap on hosts that report more CPUs than the container gets.
for variable in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ.setdefault(variable, "1")

from pathlib import Path  # noqa: E402
import errno  # noqa: E402
import resource  # noqa: E402
import shutil  # noqa: E402
import subprocess  # noqa: E402
from xml.etree import ElementTree as ET  # noqa: E402
import sys  # noqa: E402

from limits import MAX_OUTPUT, MAX_PIXELS, MAX_RENDER, MAX_UPLOAD, palette_edge, trace_edge  # noqa: E402


def cap(kind, maximum):
    soft, hard = resource.getrlimit(kind)
    limit = min(value for value in (soft, hard, maximum) if value != resource.RLIM_INFINITY)
    resource.setrlimit(kind, (limit, limit))


def color_labels(image, budget, clear=False):
    """Palette image of at most `budget` colors. With `clear`, see-through pixels (the removed paper)
    get a transparent entry of their own and the colors are chosen from the opaque ones only, so a
    light shape is not merged into the background."""
    from PIL import Image

    # Preserve exact swatches, including opacity, when they fit in the palette.
    colors = image.getcolors(budget)
    if colors is not None:
        palette = [color for _, color in colors]
        indices = {color: i for i, color in enumerate(palette)}
        labels = Image.frombytes("P", image.size, bytes(indices[color] for color in image.get_flattened_data()))
        labels.putpalette(bytes(channel for color in palette for channel in color), rawmode="RGBA")
        return labels
    if image.getextrema()[3] == (255, 255):
        return image.convert("RGB").quantize(colors=budget, method=Image.Quantize.MEDIANCUT)
    if clear:
        import numpy as np

        solid = np.asarray(image.getchannel("A")) >= 128
        pixels = np.asarray(image.convert("RGB"))
        if not solid.any():
            return image.quantize(colors=budget, method=Image.Quantize.FASTOCTREE)
        # Choose the colors from the opaque pixels alone, then map every pixel to them.
        swatches = Image.fromarray(np.ascontiguousarray(pixels[solid]).reshape(1, -1, 3))
        swatches = swatches.quantize(colors=max(1, budget - 1), method=Image.Quantize.MEDIANCUT)
        labels = Image.fromarray(pixels).quantize(palette=swatches, dither=Image.Dither.NONE)
        index = np.asarray(labels).copy()
        palette = labels.getpalette("RGBA")[:4 * (int(index.max()) + 1)]
        index[~solid] = len(palette) // 4
        result = Image.fromarray(index.astype(np.uint8), "P")
        result.putpalette(bytes(palette + [0, 0, 0, 0]), rawmode="RGBA")
        return result
    return image.quantize(colors=budget, method=Image.Quantize.FASTOCTREE)


def merge_specks(labels):
    """Give pixels that share their color with none of their 8 neighbors the closest neighboring color.

    They are mostly antialiased edge pixels quantized to a blend color, and Potrace would trace each as
    its own subpath: about 70% of the subpaths of a 64-color palette trace. Strokes one pixel wide keep
    their pixels, since each has neighbors of its own color along the stroke. The closest color rather
    than the commonest one keeps small text, whose dark pixels spread over many palette entries.
    """
    import numpy as np
    from PIL import Image

    index = np.asarray(labels)
    padded = np.pad(index, 1, mode="edge")
    height, width = index.shape
    neighbors = np.stack([padded[1 + dy:1 + dy + height, 1 + dx:1 + dx + width]
                          for dy in (-1, 0, 1) for dx in (-1, 0, 1) if dy or dx])
    alone = (neighbors != index).all(0)
    if not alone.any():
        return labels
    rows, cols = np.nonzero(alone)
    around = neighbors[:, rows, cols]
    colors = np.array(labels.getpalette("RGBA"), np.int32).reshape(-1, 4)
    colors[:, :3] = colors[:, :3] * colors[:, 3:] // 255
    distance = ((colors[around] - colors[index[rows, cols]]) ** 2).sum(-1)
    merged = index.copy()
    merged[rows, cols] = around[distance.argmin(0), np.arange(len(rows))]
    result = Image.fromarray(merged, "P")
    result.putpalette(labels.getpalette("RGBA"), rawmode="RGBA")
    return result


def smooth_palette(labels, destination, preset, reach, overlap=1):
    from io import BytesIO
    from PIL import Image

    width, height = labels.size
    paths_size = 0
    ET.register_namespace("", "http://www.w3.org/2000/svg")
    root = ET.Element("{http://www.w3.org/2000/svg}svg", width=str(width), height=str(height),
                      viewBox=f"0 0 {width} {height}")
    palette = labels.getpalette("RGBA")
    order = [index for _, index in sorted(labels.getcolors(), reverse=True)]
    indices = Image.frombytes("L", labels.size, labels.tobytes())
    for position, index in enumerate(order):
        r, g, b, alpha = palette[4 * index:4 * index + 4]
        if not alpha:
            continue
        if reach:
            # Extend each layer up to `reach` pixels under the opaque layers drawn above it, so
            # neighbors overlap instead of leaving antialiased seams. Reaching only near its own
            # color keeps its outline off the upper layer's edges, which vector.py then moves.
            import cv2
            import numpy as np
            indices = np.asarray(labels)
            own = indices == index
            above = np.isin(indices, [i for i in order[position + 1:] if palette[4 * i + 3] == 255])
            near = cv2.dilate(own.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * reach + 1,) * 2))
            mask = Image.fromarray(np.where(own | (above & near.astype(bool)), 0, 255).astype(np.uint8))
        elif overlap:
            # Without OpenCV (the unrepaired modes run under a tighter memory cap): grow the layer by
            # `overlap` pixels under the opaque layers above it, so Potrace's smoothing leaves no seams.
            from PIL import ImageChops, ImageFilter
            upper = {i for i in order[position + 1:] if palette[4 * i + 3] == 255}
            own = indices.point([255 if i == index else 0 for i in range(256)])
            above = indices.point([255 if i in upper else 0 for i in range(256)])
            near = own.filter(ImageFilter.MaxFilter(2 * overlap + 1))
            mask = ImageChops.invert(ImageChops.lighter(own, ImageChops.darker(above, near)))
        else:
            mask = labels.copy()
            mask.putpalette([v for i in range(256) for v in ([0] * 3 if i == index else [255] * 3)])
            mask.info.clear()
        bitmap = BytesIO()
        mask.convert("1").save(bitmap, format="PPM")
        layer = destination.with_name("layer.svg")
        tolerance = {"シンプル": "0.5", "標準": "0.2", "高精細": "0.1"}[preset]
        # Restored layers have exact colors; a low alphamax keeps their corners sharp (best of 1, 0.6, 0.2).
        subprocess.run(["potrace", "--svg", "--turdsize", "0", "--opttolerance", tolerance,
                        "--alphamax", "0.2" if reach else "1",
                        "--output", str(layer), "-"], input=bitmap.getvalue(), check=True)
        paths_size += layer.stat().st_size
        if paths_size >= MAX_OUTPUT:
            raise OSError(errno.EFBIG, "SVG output limit")
        group = ET.parse(layer).getroot().find("{http://www.w3.org/2000/svg}g")
        if group is not None:
            group.set("fill", f"#{r:02x}{g:02x}{b:02x}")
            group.set("fill-opacity", f"{alpha / 255:.3f}")
            root.append(group)
    ET.ElementTree(root).write(destination, encoding="utf-8")


def palette_svg(image, destination, binary, preset, reach=0, limit=None, clear=False):
    from itertools import groupby
    from PIL import Image

    edge = palette_edge(preset)
    image.thumbnail((edge, edge))
    colors = limit or {"シンプル": 16, "標準": 64, "高精細": 128}[preset]
    if binary:
        white = Image.new("RGBA", image.size, "white")
        white.alpha_composite(image)
        image = white.convert("L").point(lambda value: 255 if value >= 128 else 0).convert("RGBA")
    labels = color_labels(image, 2 if binary else colors, clear)
    labels = merge_specks(labels)
    if shutil.which("potrace"):
        smooth_palette(labels, destination, preset, reach)
        return
    image = labels.convert("RGBA")
    width, height = image.size
    # Join adjacent pixels of equal color into horizontal strips.
    with destination.open("w", encoding="utf-8") as svg:
        svg.write(f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">')
        for y in range(height):
            row = image.crop((0, y, width, y + 1))
            x = 0
            for (r, g, b, a), pixels in groupby(row.get_flattened_data()):
                length = sum(1 for _ in pixels)
                if a:
                    svg.write(f'<path fill="#{r:02x}{g:02x}{b:02x}" fill-opacity="{a / 255:.3f}" d="M{x} {y}h{length}v1h-{length}z"/>')
                x += length
            if svg.tell() >= MAX_OUTPUT:
                raise OSError(errno.EFBIG, "SVG output limit")
        svg.write("</svg>")


def clear_background(image):
    """Make the paper around the artwork transparent: the commonest border color, where it reaches
    the border. Edge pixels blended with it keep only their own color, with partial opacity."""
    import numpy as np
    from PIL import Image, ImageDraw, ImageFilter

    pixels = np.asarray(image).astype(np.float32)
    rgb, alpha = pixels[..., :3], pixels[..., 3]
    ring = np.concatenate([rgb[0], rgb[-1], rgb[:, 0], rgb[:, -1]])
    opaque = np.concatenate([alpha[0], alpha[-1], alpha[:, 0], alpha[:, -1]]) > 0
    if opaque.mean() < 0.5:
        return image  # already transparent around the artwork
    levels, counts = np.unique((ring[opaque] // 16).astype(np.int32), axis=0, return_counts=True)
    if counts.max() < 0.5 * opaque.sum():
        return image  # no single paper color
    paper = np.median(ring[opaque][((ring[opaque] // 16).astype(np.int32) == levels[counts.argmax()]).all(1)], 0)
    near = Image.fromarray(np.where(np.abs(rgb - paper).max(-1) <= 24, 255, 0).astype(np.uint8))
    height, width = alpha.shape
    draw = ImageDraw.Draw(near)
    for x, y in ([(x, 0) for x in range(width)] + [(x, height - 1) for x in range(width)]
                 + [(0, y) for y in range(height)] + [(width - 1, y) for y in range(height)]):
        if near.getpixel((x, y)) == 255:
            ImageDraw.floodfill(near, (x, y), 128)
    background = np.asarray(near) == 128
    if not background.any():
        return image
    # Pixels next to the paper blend it with the shape they border. They take that shape's color, found
    # a few pixels inward, with the opacity that mixes it with the paper into their own color.
    edge = np.asarray(Image.fromarray(background.astype(np.uint8) * 255).filter(ImageFilter.MaxFilter(5))) > 0
    edge &= ~background
    source = ~background & ~edge
    shape = np.where(source[..., None], rgb, 0)
    known = source.copy()
    for _ in range(4):
        pending = edge & ~known
        if not pending.any():
            break
        for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1), (-1, -1), (-1, 1), (1, -1), (1, 1)):
            moved = np.roll(np.roll(known, dy, 0), dx, 1) & pending
            shape[moved] = np.roll(np.roll(shape, dy, 0), dx, 1)[moved]
            known |= moved
            pending &= ~moved
    blend = edge & known
    toward = shape[blend] - paper
    opacity = ((rgb[blend] - paper) * toward).sum(-1) / np.maximum((toward ** 2).sum(-1), 1)
    out = pixels.copy()
    out[background, 3] = 0
    out[blend, :3] = shape[blend]
    out[blend, 3] = alpha[blend] * opacity.clip(0, 1)
    return Image.fromarray(out.round().astype(np.uint8), "RGBA")


def denoise(image):
    """Suppress compression noise and specks while keeping color edges sharp."""
    import cv2
    import numpy as np
    from PIL import Image

    pixels = np.asarray(image)
    alpha = pixels[..., 3:].astype(np.float32) / 255
    # Filter premultiplied color so hidden RGB under transparent pixels cannot bleed into edges.
    rgb = np.ascontiguousarray((pixels[..., :3] * alpha).round().astype(np.uint8))
    rgb = cv2.bilateralFilter(rgb, 7, 30, 5)
    covered = cv2.medianBlur(np.ascontiguousarray(pixels[..., 3]), 3)
    opacity = np.maximum(covered[..., None].astype(np.float32) / 255, 1e-6)
    rgb = (rgb / opacity).clip(0, 255).round().astype(np.uint8)
    return Image.fromarray(np.dstack([rgb, covered]), "RGBA")


def palette_centers(samples, preset, limit=None):
    """Find the flat colors of the artwork, leaving out antialiasing blends between them."""
    import cv2
    import numpy as np

    rng = np.random.default_rng(0)
    fit = samples[rng.choice(len(samples), 40000, replace=False)] if len(samples) > 40000 else samples
    k = min(limit or {"シンプル": 8, "標準": 16, "高精細": 32}[preset], len(np.unique(fit, axis=0)))
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 20, 0.5)
    cv2.setRNGSeed(0)
    _, labels, centers = cv2.kmeans(fit, k, None, criteria, 2, cv2.KMEANS_PP_CENTERS)
    counts = np.bincount(labels.ravel(), minlength=k).astype(np.float64)
    centers = centers.astype(np.float64)
    merge = {"シンプル": 40, "標準": 28, "高精細": 18}[preset]
    while len(centers) > 1:
        distance = np.linalg.norm(centers[:, None] - centers[None], axis=-1) + np.eye(len(centers)) * 1e9
        a, b = np.unravel_index(distance.argmin(), distance.shape)
        if distance[a, b] >= merge:
            break
        centers[a] = (centers[a] * counts[a] + centers[b] * counts[b]) / (counts[a] + counts[b])
        counts[a] += counts[b]
        centers, counts = np.delete(centers, b, 0), np.delete(counts, b)
    return centers[counts > 0]


def nearest_center(pixels, centers):
    import numpy as np

    best = np.full(pixels.shape[:2], np.inf, np.float32)
    index = np.zeros(pixels.shape[:2], np.uint8)
    for i, center in enumerate(centers.astype(np.float32)):
        distance = ((pixels - center) ** 2).sum(-1)
        closer = distance < best
        best[closer], index[closer] = distance[closer], i
    return index


def drop_blends(pixels, centers):
    """Remove clusters that only form thin strips colored between two other clusters."""
    import cv2
    import numpy as np

    index = nearest_center(pixels, centers)
    keep = []
    for i, center in enumerate(centers):
        region = (index == i).astype(np.uint8)
        interior = cv2.erode(region, np.ones((3, 3), np.uint8)).sum() / max(region.sum(), 1)
        between = False
        for a in range(len(centers)):
            for b in range(a + 1, len(centers)):
                if i in (a, b):
                    continue
                span = centers[b] - centers[a]
                t = np.dot(center - centers[a], span) / max(np.dot(span, span), 1e-9)
                between |= 0.1 < t < 0.9 and np.linalg.norm(centers[a] + t * span - center) < 24
        keep.append(interior >= 0.25 or not between)
    return centers[np.array(keep)] if any(keep) else centers


def drop_fringes(index, count, scale):
    """Refill bands thinner than one source pixel that lie between two other colors.

    Such a band is the blend at the edge between those colors. A thin band with a single other color
    around it is a stroke, such as a letter of small text on its background, and stays.
    """
    import cv2
    import numpy as np

    width = max(2, scale - 1)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (width, width))
    window = (scale + 1) | 1
    near = np.ones((window, window), np.uint8)
    unknown = np.zeros(index.shape, bool)
    others = np.zeros(index.shape, np.uint8)
    present = [cv2.dilate((index == i).astype(np.uint8), near) for i in range(count)]
    for i in range(count):
        others += present[i]
    for i in range(count):
        region = (index == i).astype(np.uint8)
        thin = (region & ~cv2.morphologyEx(region, cv2.MORPH_OPEN, kernel)).astype(bool)
        unknown |= thin & (others - present[i] >= 2)
    for _ in range(8):
        if not unknown.any():
            break
        votes = np.zeros(index.shape, np.float32)
        winner = index.copy()
        for i in range(count):
            share = cv2.boxFilter(((index == i) & ~unknown).astype(np.float32), -1, (window, window), normalize=False)
            more = unknown & (share > votes)
            winner[more], votes[more] = i, share[more]
        index, unknown = winner, unknown & (votes == 0)
    return index


def smooth_labels(index, count, scale):
    """Round off pixel stair-steps by letting each pixel take the locally dominant color."""
    import cv2
    import numpy as np

    sigma = 0.5 * scale
    best = np.zeros(index.shape, np.float32)
    winner = index.copy()
    for i in range(count):
        share = cv2.GaussianBlur((index == i).astype(np.float32), (0, 0), sigma)
        more = share > best
        winner[more], best[more] = i, share[more]
    return winner


def restore(image, binary, preset, target, limit=None):
    """Rebuild flat colors and sub-pixel edges of antialiased artwork at a higher resolution."""
    import cv2
    import numpy as np
    from PIL import Image

    scale = max(1, min(4, target // max(image.size)))
    size = (image.width * scale, image.height * scale)
    if binary:
        white = Image.new("RGBA", image.size, "white")
        white.alpha_composite(image)
        gray = cv2.resize(np.asarray(white.convert("L")), size, interpolation=cv2.INTER_CUBIC)
        split, _ = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        if (gray > split).any() and (gray <= split).any():
            # Otsu's split leans toward the paper, which covers most of the image, and thickened
            # strokes; an edge lies halfway between the ink's and the paper's typical levels.
            split = (np.median(gray[gray <= split]) + np.median(gray[gray > split])) / 2
        ink = np.where(gray > split, 255, 0).astype(np.uint8)
        return Image.fromarray(ink).convert("RGBA"), scale
    pixels = np.asarray(image).astype(np.float32)
    # Premultiplied RGBA blends linearly toward transparency, so edges to the background resolve too.
    pixels[..., :3] *= pixels[..., 3:] / 255
    pixels[..., :3] = cv2.bilateralFilter(pixels[..., :3], 5, 40, 3)
    centers = drop_blends(pixels, palette_centers(pixels.reshape(-1, 4), preset, limit))
    # Flat artwork almost always uses pure white, pure black and full opacity.
    opaque = centers[:, 3] > 243
    centers[opaque & (centers[:, :3].min(-1) > 235), :3] = 255
    centers[opaque & (centers[:, :3].max(-1) < 20), :3] = 0
    centers[:, 3] = np.where(centers[:, 3] > 243, 255, np.where(centers[:, 3] < 12, 0, centers[:, 3]))
    index = nearest_center(cv2.resize(pixels, size, interpolation=cv2.INTER_CUBIC), centers)
    if scale > 1:
        index = smooth_labels(drop_fringes(index, len(centers), scale), len(centers), scale)
    colors = np.column_stack([centers[:, :3] * 255 / np.maximum(centers[:, 3:], 1), centers[:, 3]])
    colors = colors.clip(0, 255).round().astype(np.uint8)
    # Smooth ramps split into bands of flat color are drawn as gradients; the Potrace fallback keeps
    # up to its palette size of exact colors, so the placeholders stay within it.
    import gradient
    upscaled = cv2.resize(pixels, size, interpolation=cv2.INTER_CUBIC)
    budget = limit or {"シンプル": 16, "標準": 64, "高精細": 128}[preset]
    index, colors, ramps = gradient.find(index, colors, upscaled[..., :3], scale, limit=budget)
    restored = Image.fromarray(colors[index], "RGBA")
    restored.info["ramps"] = (ramps, colors)
    return restored, scale


def snap_fills(svg, image):
    import re

    colors = image.getcolors(256)
    if not colors:
        return
    palette = [color[:3] for _, color in colors if color[3]]
    if not palette:
        return

    def nearest(match):
        value = match.group(1)
        rgb = tuple(int(value[i:i + 2], 16) for i in (0, 2, 4))
        best = min(palette, key=lambda c: sum((a - b) ** 2 for a, b in zip(c, rgb)))
        return 'fill="#%02x%02x%02x"' % best

    text = svg.read_text(encoding="utf-8")
    svg.write_text(re.sub(r'fill="#([0-9a-fA-F]{6})"', nearest, text), encoding="utf-8")


def fit_svg(path, width, height):
    """Show an SVG traced at a higher resolution at the input's size."""
    import re

    text = path.read_text(encoding="utf-8")
    tag = re.search(r"<svg\b[^>]*>", text).group()
    traced = [re.search(rf'\s{name}="([^"]*)"', tag).group(1) for name in ("width", "height")]
    fitted = re.sub(r'\s(?:width|height|viewBox)="[^"]*"', "", tag)[:-1]
    fitted += f' width="{width}" height="{height}" viewBox="0 0 {traced[0]} {traced[1]}">'
    path.write_text(text.replace(tag, fitted, 1), encoding="utf-8")


def convert(directory, color, preset, repair="off", engine="vtracer", colors="auto", background="keep"):
    from PIL import Image, ImageOps

    source = directory / "input.png"
    if source.stat().st_size > MAX_UPLOAD:
        return 2
    try:
        with Image.open(source, formats=["PNG", "JPEG"]) as image:
            if image.width * image.height > MAX_PIXELS:
                return 2
            image = ImageOps.exif_transpose(image)
            edge = trace_edge(preset)
            image.thumbnail((edge, edge))
            rgba = image.convert("RGBA")
            rgba.info.clear()
    except (OSError, SyntaxError, ValueError, Image.DecompressionBombError):
        return 3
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
        import vector
        vector.regularize(svg)
    if ramps and ramps[0]:
        import gradient
        gradient.apply(svg, *ramps)
    if limit and not binary and engine != "palette":
        # VTracer fills a region with the mean of the clusters it merged into it, which strays from the
        # requested number of colors; put each fill back on the nearest of them.
        snap_fills(svg, rgba)
    import compact
    compact.compact(svg)
    return 0


def strokes(rgba, directory, preset, engine, display):
    """Line art as centerline strokes; ink they do not explain is traced as filled outlines beneath."""
    import numpy as np
    from PIL import Image
    import centerline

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
        start, end = text.index(">", text.index("<svg")) + 1, text.rindex("</svg>")
        under = text[start:end]
        # VTracer's binary output draws only the ink; Potrace's draws the paper too, which would hide
        # nothing here since it lies beneath the strokes.
    centerline.write_svg(paths, ink.shape[::-1], svg, under=under)
    if scale > 1:
        fit_svg(svg, *display)
    import compact
    compact.compact(svg)
    return 0


def trace(rgba, preview, svg, binary, preset, scale):
    """Trace with VTracer; return the scale of the traced image relative to `rgba`'s display size."""
    from PIL import Image

    if binary:
        white = Image.new("RGBA", rgba.size, "white")
        white.alpha_composite(rgba)
        mask = white.convert("L").point(lambda value: 255 if value >= 128 else 0)
        preview = preview.with_name("mask.png")
        mask.save(preview)
    precision, speckle, difference = {"シンプル": (5, 8, 16), "標準": (7, 4, 6), "高精細": (8, 1, 2)}[preset]
    if scale > 1:
        # Restored colors are exact, so keep every layer. Half the speck size scaled to the new
        # resolution still removes specks but keeps the strokes of small text.
        vtrace(preview, svg, binary, 8, max(1, speckle * scale // 2), 1, scale)
        return scale
    traced = trace_at_best_size(rgba, preview, svg, binary, preset, precision, speckle, difference)
    budget = {"シンプル": 16, "標準": 64, "高精細": 128}[preset]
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
    import numpy as np
    import resvg_py
    from io import BytesIO
    from PIL import Image

    png = resvg_py.svg_to_bytes(svg_path=str(svg), width=rgba.width, height=rgba.height, background="#ffffff")
    white = Image.new("RGBA", rgba.size, "white")
    white.alpha_composite(rgba)
    drawn = np.asarray(Image.open(BytesIO(bytes(png))).convert("RGB"), np.float32)
    return float(((drawn - np.asarray(white.convert("RGB"), np.float32)) ** 2).mean())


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
    import re
    import resvg_py

    svg = directory / "output.svg"
    tag = re.search(r"<svg\b[^>]*>", svg.read_text(encoding="utf-8")).group()
    edge = max(float(re.search(rf'\s{name}="([\d.]+)', tag).group(1)) for name in ("width", "height"))
    zoom = max(1, min(int(zoom), int(MAX_RENDER // edge)))
    png = resvg_py.svg_to_bytes(svg_path=str(svg), zoom=zoom, shape_rendering="geometric_precision")
    (directory / "output.png").write_bytes(png)
    return 0


if __name__ == "__main__":
    rendering = sys.argv[2] == "render"
    cap(resource.RLIMIT_FSIZE, (64 * 1024**2) if rendering else MAX_OUTPUT + 64 * 1024)
    if sys.platform.startswith("linux"):
        # OpenCV and OpenBLAS map about 380 MiB of address space on import while using little of it:
        # repairing a 1,024 px image peaked at 486 MiB mapped but 140 MiB resident on Linux arm64.
        # Line art and a transparent background also need more: VTracer ran out at 448 MiB tracing a
        # 512 px photo with its background cleared.
        repairing = not rendering and len(sys.argv) > 4 and (sys.argv[4] != "off" or sys.argv[2] == "線画"
                                                             or "background=transparent" in sys.argv)
        cap(resource.RLIMIT_AS, (640 if repairing else 448) * 1024**2)
    try:
        if rendering:
            sys.exit(render(Path(sys.argv[1]), sys.argv[3]))
        # Positional: color, preset, repair and engine; then options such as colors=8.
        arguments = sys.argv[2:]
        options = dict(argument.split("=", 1) for argument in arguments if "=" in argument)
        sys.exit(convert(Path(sys.argv[1]), *[a for a in arguments if "=" not in a], **options))
    except OSError as error:
        if error.errno == errno.EFBIG:
            sys.exit(4)
        raise
