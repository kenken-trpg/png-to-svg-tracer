"""The fallback tracer: reduce the colors, then trace each color with Potrace, or join same-colored
pixels into horizontal strips when Potrace is not installed."""
import errno
import shutil
import subprocess
from xml.etree import ElementTree as ET

from .settings import MAX_OUTPUT, palette_colors, palette_edge


def on_white(image):
    """The RGBA image composited over white paper."""
    from PIL import Image

    white = Image.new("RGBA", image.size, "white")
    white.alpha_composite(image)
    return white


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

    edge = palette_edge(preset)
    image.thumbnail((edge, edge))
    colors = limit or palette_colors(preset)
    if binary:
        image = on_white(image).convert("L").point(lambda value: 255 if value >= 128 else 0).convert("RGBA")
    labels = color_labels(image, 2 if binary else colors, clear)
    labels = merge_specks(labels)
    if shutil.which("potrace"):
        smooth_palette(labels, destination, preset, reach)
        return
    image = labels.convert("RGBA")
    width, height = image.size
    # Join adjacent pixels of equal color into horizontal strips.
    with destination.open("w", encoding="utf-8") as svg:
        svg.write(f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
                  f'viewBox="0 0 {width} {height}">')
        for y in range(height):
            row = image.crop((0, y, width, y + 1))
            x = 0
            for (r, g, b, a), pixels in groupby(row.get_flattened_data()):
                length = sum(1 for _ in pixels)
                if a:
                    svg.write(f'<path fill="#{r:02x}{g:02x}{b:02x}" fill-opacity="{a / 255:.3f}" '
                              f'd="M{x} {y}h{length}v1h-{length}z"/>')
                x += length
            if svg.tell() >= MAX_OUTPUT:
                raise OSError(errno.EFBIG, "SVG output limit")
        svg.write("</svg>")
