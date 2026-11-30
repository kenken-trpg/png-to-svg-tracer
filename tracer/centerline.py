"""Trace line art as strokes along the middle of each line, with the line's width.

The ink is thinned to a one-pixel skeleton (Zhang-Suen), the skeleton is walked into polylines
between its ends and junctions, and each polyline becomes a smooth path with round caps whose
stroke width comes from the distance to the paper along it. Ink that strokes do not explain, such as
filled shapes, is returned as a mask for the outline tracer.
"""
import math

import numpy as np

NEIGHBORS = [(-1, 0), (-1, 1), (0, 1), (1, 1), (1, 0), (1, -1), (0, -1), (-1, -1)]


def thin(ink):
    """Zhang-Suen thinning of a boolean image."""
    image = np.pad(ink.astype(np.uint8), 1)
    while True:
        changed = False
        for step in (0, 1):
            p = [np.roll(np.roll(image, -dy, 0), -dx, 1) for dy, dx in NEIGHBORS]
            count = sum(p)
            transitions = sum(((p[k] == 0) & (p[(k + 1) % 8] == 1)).astype(np.uint8) for k in range(8))
            if step == 0:
                a, b = p[0] * p[2] * p[4], p[2] * p[4] * p[6]
            else:
                a, b = p[0] * p[2] * p[6], p[0] * p[4] * p[6]
            remove = (image == 1) & (count >= 2) & (count <= 6) & (transitions == 1) & (a == 0) & (b == 0)
            if remove.any():
                image[remove] = 0
                changed = True
        if not changed:
            return image[1:-1, 1:-1].astype(bool)


def walk(skeleton):
    """Split a skeleton into polylines of (row, col) running between ends and junctions, and loops.

    A pixel's branches are the runs of skeleton among its 8 neighbors (the crossing number), so the
    stair-steps thinning leaves along diagonals do not count as junctions.
    """
    pixels = set(zip(*np.nonzero(skeleton)))

    def around(p):
        return [(p[0] + dy, p[1] + dx) for dy, dx in NEIGHBORS if (p[0] + dy, p[1] + dx) in pixels]

    def branches(p):
        ring = [(p[0] + dy, p[1] + dx) in pixels for dy, dx in NEIGHBORS]
        return sum(1 for k in range(8) if ring[k] and not ring[k - 1]) if any(ring) else 0

    nodes = {p for p in pixels if branches(p) != 2}
    visited = set()
    lines = []

    def follow(start, first):
        line, previous, current = [start], start, first
        while True:
            line.append(current)
            if current in nodes:
                return line
            visited.add(current)
            near = around(current)
            stop = [q for q in near if q in nodes and q != previous and not (q == start and len(line) < 3)]
            if stop:
                line.append(stop[0])
                return line
            ahead = [q for q in near if q not in visited and q not in nodes]
            if not ahead:
                return line
            # Prefer a 4-connected step, so a corner pixel is not skipped and left behind.
            ahead.sort(key=lambda q: abs(q[0] - current[0]) + abs(q[1] - current[1]))
            previous, current = current, ahead[0]

    joined = set()
    for node in nodes:
        if not around(node):
            lines.append([node, node])  # a dot, such as the dot of an i
        for first in around(node):
            if first in nodes:
                if (first, node) not in joined:
                    joined.add((node, first))
                    lines.append([node, first])
            elif first not in visited:
                lines.append(follow(node, first))
    for start in pixels:
        if start not in visited and start not in nodes:
            visited.add(start)
            near = [q for q in around(start) if q not in visited]
            if near:
                line = follow(start, near[0])
                if start in around(line[-1]):
                    line.append(start)
                lines.append(line)
    return lines, {p: (1 if branches(p) == 1 else 3) for p in nodes}


def simplify(points, tolerance):
    if len(points) < 3:
        return points
    keep = [False] * len(points)
    keep[0] = keep[-1] = True
    stack = [(0, len(points) - 1)]
    while stack:
        a, b = stack.pop()
        pa, pb = points[a], points[b]
        chord = pb - pa
        length = abs(chord)
        worst, index = -1.0, None
        for k in range(a + 1, b):
            d = abs(((points[k] - pa) * chord.conjugate()).imag) / length if length > 1e-9 else abs(points[k] - pa)
            if d > worst:
                worst, index = d, k
        if index is not None and worst > tolerance:
            keep[index] = True
            stack += [(a, index), (index, b)]
    return [p for p, k in zip(points, keep) if k]


def smooth_path(points, closed):
    """Catmull-Rom through the points as cubic Bézier segments; sharp turns keep their corner."""
    if len(points) == 2:
        end = points[1] if abs(points[1] - points[0]) >= 0.1 else points[0] + 0.1
        return [("L", points[0], end)]
    n = len(points)

    def sharp(a, b, c):
        u, v = b - a, c - b
        if abs(u) < 1e-9 or abs(v) < 1e-9:
            return True
        return (v * u.conjugate()).real / (abs(u) * abs(v)) < 0.5  # turns of more than 60 degrees

    segments = []
    for i in range(n - 1):
        p0 = points[i - 1] if i > 0 else (points[-2] if closed else points[0])
        p1, p2 = points[i], points[i + 1]
        p3 = points[i + 2] if i + 2 < n else (points[1] if closed else p2)
        c1 = p1 if sharp(p0, p1, p2) else p1 + (p2 - p0) / 6
        c2 = p2 if sharp(p1, p2, p3) else p2 - (p3 - p1) / 6
        segments.append(("L", p1, p2) if c1 == p1 and c2 == p2 else ("C", p1, c1, c2, p2))
    return segments


def sample(blurred, points):
    """Bilinear values of `blurred` at points given as complex x + iy in pixel units (pixel centers at
    .5), 0 outside. The float32 products match NumPy scalar arithmetic on the same values."""
    height, width = blurred.shape
    x, y = points.real - 0.5, points.imag - 0.5
    x0, y0 = np.floor(x), np.floor(y)
    inside = (x0 >= 0) & (x0 < width - 1) & (y0 >= 0) & (y0 < height - 1)
    fx, fy = x - x0, y - y0
    c, r = np.where(inside, x0, 0).astype(np.intp), np.where(inside, y0, 0).astype(np.intp)
    gx, hx = (1 - fx).astype(np.float32), fx.astype(np.float32)
    a = blurred[r, c] * gx + blurred[r, c + 1] * hx
    b = blurred[r + 1, c] * gx + blurred[r + 1, c + 1] * hx
    values = a * (1 - fy).astype(np.float32) + b * fy.astype(np.float32)
    return np.where(inside, values.astype(np.float64), 0.0)


def edges(blurred, points, directions, estimate):
    """Distance from each point along its direction to where the ink falls below half, interpolated
    between samples a quarter pixel apart; NaN when it does not within estimate + 2."""
    steps, t = [], 0.0
    while t < estimate + 2:
        t += 0.25
        steps.append(t)
    if not steps:
        return np.full(len(points), np.nan)
    steps = np.array(steps)
    values = sample(blurred, points[:, None] + directions[:, None] * steps[None, :])
    previous = np.concatenate([sample(blurred, points)[:, None], values[:, :-1]], 1)
    below = values < 0.5
    first = below.argmax(1)
    rows = np.arange(len(points))
    current, before = values[rows, first], previous[rows, first]
    distance = steps[first] - 0.25 * (0.5 - current) / np.maximum(before - current, 1e-6)
    return np.where(below.any(1), distance, np.nan)


def center(points, blurred, estimate):
    """Move each point midway between the ink's edges across the line; return the points and the
    widths measured there. Thinning leaves the skeleton up to half a pixel off-center. `blurred` is the
    ink as float32, slightly blurred so edges fall between pixels."""
    n = len(points)
    if not n:
        return [], []
    inked = sample(blurred, np.array(points)) >= 0.5
    measure, normals = [], []
    for k in range(n):
        a, b = points[max(0, k - 2)], points[min(n - 1, k + 2)]
        if abs(b - a) < 1e-9 or not inked[k]:
            continue
        measure.append(k)
        normals.append((b - a) / abs(b - a) * 1j)
    found = {}
    if measure:
        at, across = np.array([points[k] for k in measure]), np.array(normals)
        plus = edges(blurred, at, across, estimate).tolist()
        minus = edges(blurred, at, -across, estimate).tolist()
        found = dict(zip(measure, zip(plus, minus, normals, strict=True), strict=True))
    moved, widths = [], []
    for k, p in enumerate(points):
        if k not in found:
            moved.append(p)
            continue
        plus, minus, normal = found[k]
        if math.isnan(plus) or math.isnan(minus):
            moved.append(p)
            continue
        # Across a crossing or a fork the edges belong to other lines: keep the skeleton there.
        if abs(plus + minus - estimate) > 0.3 * estimate + 1 or abs(plus - minus) > 2:
            moved.append(p)
            continue
        moved.append(p + normal * (plus - minus) / 2)
        widths.append(plus + minus)
    return moved, widths


def trace(ink, unit):
    """Return (paths, leftover) where paths are (d, width) in pixel units of `ink` and leftover is the
    ink the strokes do not cover. `unit` is the size of one source pixel in pixels of `ink`."""
    import cv2

    distance = cv2.distanceTransform(ink.astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
    # Edges at half the ink's value, interpolated between pixels.
    blurred = cv2.GaussianBlur(ink.astype(np.float32), (3, 3), 0.6)
    skeleton = thin(ink)
    lines, degree = walk(skeleton)
    # Drop short spurs: thinning leaves them at corners and blobs of the line.
    kept = []
    for line in lines:
        radius = float(np.median([distance[p] for p in line]))
        ends = sorted(degree.get(p, 2) for p in (line[0], line[-1]))
        if ends == [1, 3] and len(line) < 2 * radius + 1:
            continue  # a short branch off a junction
        kept.append(line)
    measured = []
    for line in kept:
        radii = np.array([distance[p] for p in line], np.float32)
        # Junctions widen the ink around them; measure the width away from the ends.
        trim = int(np.median(radii)) + 1
        inner = radii[trim:len(radii) - trim] if len(radii) > 2 * trim + 2 else radii
        points = [complex(c + 0.5, r + 0.5) for r, c in line]
        length = sum(abs(b - a) for a, b in zip(points, points[1:]))
        # On ruled lines of width 3-15 px at 0-45 degrees, twice the distance to the paper was 0.3-1.0
        # px more than the width.
        estimate = 2 * float(np.median(inner)) - 0.6
        points, widths = center(points, blurred, estimate)
        if len(widths) > 2 * trim + 2:
            widths = sorted(widths)[:len(widths) * 3 // 4]
        if widths:
            estimate = float(np.median(widths))
        measured.append((line, points, estimate, length))
    paths = []
    drawn = np.zeros(ink.shape, np.uint8)
    for line, points, width, _ in measured:
        width = max(1.0, width)
        closed = line[0] == line[-1] and len(line) > 3
        if len(points) > 4:
            # Average out the pixel staircase before simplifying.
            points = [points[0]] + [(points[k - 1] + 2 * points[k] + points[k + 1]) / 4
                                    for k in range(1, len(points) - 1)] + [points[-1]]
        points = simplify(points, 0.3 * unit)
        paths.append((smooth_path(points, closed), closed, width))
        polyline = np.array([[round(p.real - 0.5), round(p.imag - 0.5)] for p in points], np.int32)
        cv2.polylines(drawn, [polyline], closed, 1, max(1, round(width)), cv2.LINE_8)
    leftover = ink & ~cv2.dilate(drawn, np.ones((3, 3), np.uint8)).astype(bool)
    # Specks of leftover along the strokes are their rough edges, not shapes of their own.
    opened = cv2.morphologyEx(leftover.astype(np.uint8), cv2.MORPH_OPEN,
                              cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (max(3, round(2 * unit)) | 1,) * 2))
    return paths, opened.astype(bool)


def write_svg(paths, size, destination, color="#000000", under=None):
    """Write strokes grouped by width; `under` is SVG markup drawn beneath them (filled shapes)."""
    from . import compact

    width, height = size
    groups = {}
    for segments, closed, w in paths:
        groups.setdefault(round(w * 2) / 2, []).append((segments, closed))
    body = "".join(f'<path fill="none" stroke="{color}" stroke-width="{w:g}" stroke-linecap="round" '
                   f'stroke-linejoin="round" '
                   f'd="{compact.format_subpaths([s for s, _ in items], 0.1, [c for _, c in items])}"/>'
                   for w, items in sorted(groups.items()))
    destination.write_text(f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
                           f'viewBox="0 0 {width} {height}">{under or ""}{body}</svg>', encoding="utf-8")
