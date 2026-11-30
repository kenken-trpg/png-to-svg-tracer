"""Repairs applied before tracing: transparent background, denoising and the restore mode, which
rebuilds flat colors and sub-pixel edges at up to four times the size."""
from .palette import on_white
from .settings import palette_colors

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
    # fromarray shares the array's memory read-only: floodfill needs a writable copy of its own.
    near = Image.fromarray(np.where(np.abs(rgb - paper).max(-1) <= 24, 255, 0).astype(np.uint8)).copy()
    height, width = alpha.shape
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
    """Index of the closest center for each pixel. Channel by channel on contiguous planes: summing
    over the short last axis of the pixel array took most of the time, with the same sums in the
    same order."""
    import numpy as np

    planes = [np.ascontiguousarray(pixels[..., c]) for c in range(pixels.shape[-1])]
    best = np.full(pixels.shape[:2], np.inf, np.float32)
    index = np.zeros(pixels.shape[:2], np.uint8)
    for i, center in enumerate(centers.astype(np.float32)):
        distance = (planes[0] - center[0]) ** 2
        for plane, value in zip(planes[1:], center[1:], strict=True):
            distance += (plane - value) ** 2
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
        gray = cv2.resize(np.asarray(on_white(image).convert("L")), size, interpolation=cv2.INTER_CUBIC)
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
    upscaled = cv2.resize(pixels, size, interpolation=cv2.INTER_CUBIC)
    index = nearest_center(upscaled, centers)
    if scale > 1:
        index = smooth_labels(drop_fringes(index, len(centers), scale), len(centers), scale)
    colors = np.column_stack([centers[:, :3] * 255 / np.maximum(centers[:, 3:], 1), centers[:, 3]])
    colors = colors.clip(0, 255).round().astype(np.uint8)
    # Smooth ramps split into bands of flat color are drawn as gradients; the Potrace fallback keeps
    # up to its palette size of exact colors, so the placeholders stay within it.
    from . import gradient
    budget = limit or palette_colors(preset)
    index, colors, ramps = gradient.find(index, colors, upscaled[..., :3], scale, limit=budget)
    restored = Image.fromarray(colors[index], "RGBA")
    restored.info["ramps"] = (ramps, colors)
    return restored, scale
