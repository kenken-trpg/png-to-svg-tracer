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


def center(points, ink, estimate):
    """Move each point midway between the ink's edges across the line; return the points and the
    widths measured there. Thinning leaves the skeleton up to half a pixel off-center."""
    height, width = ink.shape
    blurred = None
    try:
        import cv2
        # Edges at half the ink's value, interpolated between pixels.
        blurred = cv2.GaussianBlur(ink.astype(np.float32), (3, 3), 0.6)
    except ImportError:
        blurred = ink.astype(np.float32)

    def value(p):
        x, y = p.real - 0.5, p.imag - 0.5
        x0, y0 = int(math.floor(x)), int(math.floor(y))
        if not (0 <= x0 < width - 1 and 0 <= y0 < height - 1):
            return 0.0
        fx, fy = x - x0, y - y0
        a = blurred[y0, x0] * (1 - fx) + blurred[y0, x0 + 1] * fx
        b = blurred[y0 + 1, x0] * (1 - fx) + blurred[y0 + 1, x0 + 1] * fx
        return float(a * (1 - fy) + b * fy)

    def edge(p, direction):
        previous = value(p)
        t = 0.0
        while t < estimate + 2:
            t += 0.25
            current = value(p + direction * t)
            if current < 0.5:
                return t - 0.25 * (0.5 - current) / max(previous - current, 1e-6)
            previous = current
        return None

    moved, widths = [], []
    for k, p in enumerate(points):
        a, b = points[max(0, k - 2)], points[min(len(points) - 1, k + 2)]
        if abs(b - a) < 1e-9 or value(p) < 0.5:
            moved.append(p)
            continue
        normal = (b - a) / abs(b - a) * 1j
        plus, minus = edge(p, normal), edge(p, -normal)
        if plus is None or minus is None:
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
        points, widths = center(points, ink, estimate)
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
    import compact

    width, height = size
    groups = {}
    for segments, closed, w in paths:
        groups.setdefault(round(w * 2) / 2, []).append((segments, closed))
    body = "".join(f'<path fill="none" stroke="{color}" stroke-width="{w:g}" stroke-linecap="round" '
                   f'stroke-linejoin="round" d="{compact.format_subpaths([s for s, _ in items], 0.1, [c for _, c in items])}"/>'
                   for w, items in sorted(groups.items()))
    destination.write_text(f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
                           f'viewBox="0 0 {width} {height}">{under or ""}{body}</svg>', encoding="utf-8")
