"""Regularize traced SVG outlines toward the geometry they were drawn with.

Straight runs become least-squares lines that meet at sharp corners, lines within
1.5 degrees of 0/45/90 degrees snap to those angles, and outlines that fit a circle
or an ellipse become one. An outline that follows one circle over at least half a turn and leaves it only where
another shape meets it gets exact arcs of that circle, or the whole circle when the rest is covered.
Other curves keep the tracer's own segments. Edits stay within a fraction of a source pixel, so the
stacked layers of VTracer and the Potrace fallback still overlap without gaps.
"""
import cmath
import math
import re
from xml.etree import ElementTree as ET

NS = "http://www.w3.org/2000/svg"
# Distances are in source pixels: the size of one pixel of the uploaded image.
# Looser fits (0.3 RMS, 1.0 worst) simplified more but moved Potrace's accurate outlines off the truth.
TOLERANCE, WORST = 0.2, 0.6    # RMS and largest scatter allowed around a straight edge
CIRCLE_WORST, CIRCLE_RMS = 0.6, 0.25
# An ellipse has two more parameters to bend toward a smooth blob: at 0.25 RMS blobs lost 0.05 dB.
ELLIPSE_RMS = 0.15
# An outline that leaves its circle only where something covers it or cuts it off: the slack allows a few
# bumps of the tracer on the visible arcs, and at most LOOSE_SHARE of the outline may use it.
HIDDEN_SLACK, LOOSE_SHARE = 1.0, 0.05
# Where an occluding edge meets the circle at a shallow angle, JPEG smears a sliver of the circle's color
# past both outlines. Up to this depth along a few rays it may stay uncovered when the whole circle is drawn.
EXPOSED_DEPTH, EXPOSED_SHARE = 1.0, 0.02
# Random-angle test shapes lost accuracy when snapping 3 degrees; 1.5 only catches edges drawn on axis.
SNAP = math.radians(1.5)
KAPPA = 0.5522847498


class Unsupported(Exception):
    pass


def parse_transform(text):
    matrix = (1, 0, 0, 1, 0, 0)
    for name, args in re.findall(r"(\w+)\s*\(([^)]*)\)", text or ""):
        values = [float(v) for v in re.findall(r"-?\d*\.?\d+(?:[eE][-+]?\d+)?", args)]
        if name == "translate":
            step = (1, 0, 0, 1, values[0], values[1] if len(values) > 1 else 0)
        elif name == "scale":
            step = (values[0], 0, 0, values[1] if len(values) > 1 else values[0], 0, 0)
        elif name == "matrix" and len(values) == 6:
            step = tuple(values)
        else:
            raise Unsupported(name)
        matrix = compose(matrix, step)
    return matrix


def compose(m, n):
    a, b, c, d, e, f = m
    p, q, r, s, t, u = n
    return (a * p + c * q, b * p + d * q, a * r + c * s, b * r + d * s, a * t + c * u + e, b * t + d * u + f)


def apply(m, point):
    a, b, c, d, e, f = m
    return complex(a * point.real + c * point.imag + e, b * point.real + d * point.imag + f)


def parse_path(d, matrix):
    """Split path data into closed subpaths of ('L', p0, p1) and ('C', p0, c1, c2, p1) segments."""
    tokens = re.findall(r"[A-Za-z]|-?\d*\.?\d+(?:[eE][-+]?\d+)?", d)
    subpaths, segments = [], []
    position = start = 0j
    command = None
    i = 0

    def number():
        nonlocal i
        i += 1
        return float(tokens[i - 1])

    while i < len(tokens):
        if tokens[i].isalpha():
            command = tokens[i]
            i += 1
            if command in "Zz":
                if segments:
                    if abs(position - start) > 1e-9:
                        segments.append(("L", position, start))
                    subpaths.append(segments)
                segments, position = [], start
                continue
        if command is None or command not in "MmLlHhVvCc":
            raise Unsupported(command)
        relative = command.islower()
        base = position if relative else 0j
        kind = command.upper()
        if kind == "M":
            if segments:
                raise Unsupported("open subpath")
            position = start = base + complex(number(), number())
            command = "l" if relative else "L"
        elif kind in "LHV":
            if kind == "L":
                target = base + complex(number(), number())
            elif kind == "H":
                target = complex((position.real if relative else 0) + number(), position.imag)
            else:
                target = complex(position.real, (position.imag if relative else 0) + number())
            segments.append(("L", position, target))
            position = target
        else:
            c1 = base + complex(number(), number())
            c2 = base + complex(number(), number())
            target = base + complex(number(), number())
            segments.append(("C", position, c1, c2, target))
            position = target
    if segments:
        raise Unsupported("open subpath")
    return [[(s[0], *(apply(matrix, p) for p in s[1:])) for s in path] for path in subpaths]


def point_at(segment, t):
    if segment[0] == "L":
        return segment[1] + (segment[2] - segment[1]) * t
    _, p0, c1, c2, p1 = segment
    u = 1 - t
    return u**3 * p0 + 3 * u * u * t * c1 + 3 * u * t * t * c2 + t**3 * p1


def chord_length(segment):
    points = [point_at(segment, k / 6) for k in range(7)]
    return sum(abs(q - p) for p, q in zip(points, points[1:]))


def dense(segments, unit):
    """Sample the outline about every half source pixel, remembering each sample's segment and t."""
    points, where = [], []
    for k, segment in enumerate(segments):
        n = max(2, math.ceil(chord_length(segment) / (0.5 * unit)))
        for j in range(n):
            points.append(point_at(segment, j / n))
            where.append((k, j / n))
    return points, where


def distance_to_segment(p, a, b):
    if abs(b - a) < 1e-9:
        return abs(p - a)
    t = min(1, max(0, ((p - a) / (b - a)).real))
    return abs(p - (a + (b - a) * t))


def breakpoints(points, eps):
    """Douglas-Peucker vertices of a closed polyline."""
    n = len(points)
    far = max(range(n), key=lambda i: abs(points[i] - points[0]))
    keep, stack = {0, far}, [(0, far), (far, n)]
    while stack:
        a, b = stack.pop()
        best, index = eps, None
        for i in range(a + 1, b):
            distance = distance_to_segment(points[i], points[a], points[b % n])
            if distance > best:
                best, index = distance, i
        if index is not None:
            keep.add(index)
            stack += [(a, index), (index, b)]
    return sorted(keep)


def fit_line(points):
    """Least-squares line through points: (center, unit direction, largest distance, RMS distance)."""
    center = sum(points) / len(points)
    xx = sum((p - center).real ** 2 for p in points)
    yy = sum((p - center).imag ** 2 for p in points)
    xy = sum((p - center).real * (p - center).imag for p in points)
    direction = cmath.exp(0.5j * math.atan2(2 * xy, xx - yy))
    offsets = [((p - center) / direction).imag for p in points]
    return center, direction, max(map(abs, offsets)), math.sqrt(sum(o * o for o in offsets) / len(offsets))


def fit_circle(points):
    """Algebraic circle fit: (center, radius, largest distance, RMS distance), or None."""
    n = len(points)
    sx = sum(p.real for p in points)
    sy = sum(p.imag for p in points)
    sxx = sum(p.real ** 2 for p in points)
    syy = sum(p.imag ** 2 for p in points)
    sxy = sum(p.real * p.imag for p in points)
    sz = [abs(p) ** 2 for p in points]
    b = [sum(z * p.real for z, p in zip(sz, points)), sum(z * p.imag for z, p in zip(sz, points)), sum(sz)]
    try:
        x = solve3([[sxx, sxy, sx], [sxy, syy, sy], [sx, sy, n]], b)
    except ZeroDivisionError:
        return None
    center = complex(x[0] / 2, x[1] / 2)
    radius = math.sqrt(max(x[2] + abs(center) ** 2, 0))
    offsets = [abs(p - center) - radius for p in points]
    return center, radius, max(map(abs, offsets)), math.sqrt(sum(o * o for o in offsets) / n)


def eigenvectors3(m):
    """Real eigenvectors of a 3x3 matrix, from the roots of its characteristic cubic."""
    a, b, c = m[0]
    d, e, f = m[1]
    g, h, i = m[2]
    # det(m - x I) = -x^3 + p x^2 - q x + r
    p = a + e + i
    q = a * e + a * i + e * i - b * d - c * g - f * h
    r = a * (e * i - f * h) - b * (d * i - f * g) + c * (d * h - e * g)
    roots = []
    # Depressed cubic t^3 + P t + Q = 0 with x = t + p / 3.
    shift = p / 3
    big_p = q - p * p / 3
    big_q = -(2 * p ** 3 / 27 - p * q / 3 + r)
    disc = (big_q / 2) ** 2 + (big_p / 3) ** 3
    if disc > 0:
        root = math.sqrt(disc)
        u = math.copysign(abs(-big_q / 2 + root) ** (1 / 3), -big_q / 2 + root)
        v = math.copysign(abs(-big_q / 2 - root) ** (1 / 3), -big_q / 2 - root)
        roots = [u + v + shift]
    elif big_p < 0:
        radius = 2 * math.sqrt(-big_p / 3)
        angle = math.acos(max(-1, min(1, 3 * big_q / (big_p * radius))))
        roots = [radius * math.cos(angle / 3 - 2 * math.pi * k / 3) + shift for k in range(3)]
    else:
        roots = [shift]
    vectors = []
    for x in roots:
        rows = [[a - x, b, c], [d, e - x, f], [g, h, i - x]]
        best = None
        for j, k in ((0, 1), (0, 2), (1, 2)):
            u, w = rows[j], rows[k]
            cross = [u[1] * w[2] - u[2] * w[1], u[2] * w[0] - u[0] * w[2], u[0] * w[1] - u[1] * w[0]]
            norm = math.sqrt(sum(t * t for t in cross))
            if best is None or norm > best[0]:
                best = (norm, cross)
        if best and best[0] > 1e-12:
            vectors.append([t / best[0] for t in best[1]])
    return vectors


def fit_ellipse(points):
    """Direct least-squares ellipse (Halir-Flusser): (center, semi-axes a >= b, rotation, worst, RMS)
    with distances to the curve approximated to first order, or None.

    Written without LAPACK, BLAS or OpenCV: under the worker's address-space cap their buffers failed to
    allocate, and OpenCV's fitEllipseDirect crashed the worker with a segmentation fault."""
    import numpy as np

    if len(points) < 6:
        return None
    z = np.array(points)
    mean = z.mean()
    size = float(np.abs(z - mean).max())
    if size < 1e-9:
        return None
    x, y = ((z - mean) / size).real, ((z - mean) / size).imag
    d1 = [x * x, x * y, y * y]
    d2 = [x, y, np.ones_like(x)]
    dot = lambda u, w: float((u * w).sum())
    s1 = [[dot(u, w) for w in d1] for u in d1]
    s2 = [[dot(u, w) for w in d2] for u in d1]
    s3 = [[dot(u, w) for w in d2] for u in d2]

    def inverse3(m):
        det = (m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1]) - m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0])
               + m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0]))
        if abs(det) < 1e-18:
            return None
        cof = [[(m[(r + 1) % 3][(c + 1) % 3] * m[(r + 2) % 3][(c + 2) % 3]
                 - m[(r + 1) % 3][(c + 2) % 3] * m[(r + 2) % 3][(c + 1) % 3]) for c in range(3)] for r in range(3)]
        return [[cof[c][r] / det for c in range(3)] for r in range(3)]

    mul = lambda p, q: [[sum(p[r][k] * q[k][c] for k in range(3)) for c in range(3)] for r in range(3)]
    transpose = lambda m: [list(row) for row in zip(*m)]
    inv = inverse3(s3)
    if inv is None:
        return None
    t = [[-v for v in row] for row in mul(inv, transpose(s2))]
    m = [[s1[r][c] + sum(s2[r][k] * t[k][c] for k in range(3)) for c in range(3)] for r in range(3)]
    m = [[v / 2 for v in m[2]], [-v for v in m[1]], [v / 2 for v in m[0]]]
    candidates = [v for v in eigenvectors3(m) if 4 * v[0] * v[2] - v[1] ** 2 > 0]
    if not candidates:
        return None
    a1 = candidates[0]
    a, b, c = a1
    d, e, f = (sum(t[r][k] * a1[k] for k in range(3)) for r in range(3))
    det = 4 * a * c - b * b
    if det <= 0:
        return None
    cx, cy = (b * e - 2 * c * d) / det, (b * d - 2 * a * e) / det
    angle = 0.5 * math.atan2(b, a - c)
    cos, sin = math.cos(angle), math.sin(angle)
    big_a = a * cos * cos + b * cos * sin + c * sin * sin
    big_c = a * sin * sin - b * cos * sin + c * cos * cos
    big_f = a * cx * cx + b * cx * cy + c * cy * cy + d * cx + e * cy + f
    if big_a * big_f >= 0 or big_c * big_f >= 0:
        return None
    rx, ry = math.sqrt(-big_f / big_a) * size, math.sqrt(-big_f / big_c) * size
    center = mean + complex(cx, cy) * size
    rotation = cmath.exp(1j * angle)
    if ry > rx:
        rx, ry, rotation = ry, rx, rotation * 1j
    offsets = []
    for p in points:
        q = (p - center) / rotation
        u, w = q.real / rx, q.imag / ry
        grad = math.hypot(u / rx, w / ry)
        offsets.append((u * u + w * w - 1) / (2 * grad) if grad > 1e-12 else 0.0)
    return center, rx, ry, rotation, max(map(abs, offsets)), math.sqrt(sum(o * o for o in offsets) / len(offsets))


def ellipse(center, rx, ry, rotation, clockwise):
    """Four cubic arcs of an ellipse, in the original winding."""
    sign = 1 if clockwise else -1
    at = lambda t: center + rotation * complex(rx * math.cos(t), ry * math.sin(t))
    tangent = lambda t: rotation * complex(-rx * math.sin(t), ry * math.cos(t)) * sign
    angles = [sign * k * math.pi / 2 for k in range(5)]
    return [("C", at(t0), at(t0) + KAPPA * tangent(t0), at(t1) - KAPPA * tangent(t1), at(t1))
            for t0, t1 in zip(angles, angles[1:])]


def straight(points, unit):
    """A line through points, or None when they bend or scatter too much to be one straight edge."""
    if len(points) < 3:
        return None
    center, direction, worst, rms = fit_line(points)
    if worst > WORST * unit or rms > TOLERANCE * unit:
        return None
    arc = fit_circle(points)
    # Noise scatters to both sides of a line; a gentle arc bends consistently and fits a circle far better.
    chord = abs(points[-1] - points[0])
    if arc and arc[1] < 3 * chord and arc[3] < 0.6 * rms:
        return None
    if ((points[-1] - points[0]) / direction).real < 0:
        direction = -direction
    return center, direction


def split(segment, a, b):
    """The part of a segment between parameters a < b."""
    if segment[0] == "L":
        return ("L", point_at(segment, a), point_at(segment, b))
    _, p0, p1, p2, p3 = segment

    def left(p0, p1, p2, p3, t):
        q0, q1, q2 = p0 + (p1 - p0) * t, p1 + (p2 - p1) * t, p2 + (p3 - p2) * t
        r0, r1 = q0 + (q1 - q0) * t, q1 + (q2 - q1) * t
        return p0, q0, r0, r0 + (r1 - r0) * t

    def right(p0, p1, p2, p3, t):
        q0, q1, q2 = p0 + (p1 - p0) * t, p1 + (p2 - p1) * t, p2 + (p3 - p2) * t
        r0, r1 = q0 + (q1 - q0) * t, q1 + (q2 - q1) * t
        return r0 + (r1 - r0) * t, r1, q2, p3

    head = left(p0, p1, p2, p3, b)
    return ("C", *right(*head, a / b if b else 0))


def stretch(segments, where, i, j):
    """Original segments between samples i and j, cut at their parameters."""
    (k0, t0), (k1, t1) = where[i % len(where)], where[j % len(where)]
    if k0 == k1 and t1 > t0 and j - i < len(where):
        return [split(segments[k0], t0, t1)]
    run = [split(segments[k0], t0, 1)]
    k = (k0 + 1) % len(segments)
    while k != k1:
        run.append(segments[k])
        k = (k + 1) % len(segments)
    if t1 > 0:
        run.append(split(segments[k1], 0, t1))
    return run


def solve3(a, b):
    m = [row[:] + [v] for row, v in zip(a, b)]
    for col in range(3):
        pivot = max(range(col, 3), key=lambda r: abs(m[r][col]))
        if abs(m[pivot][col]) < 1e-12:
            raise ZeroDivisionError
        m[col], m[pivot] = m[pivot], m[col]
        for r in range(3):
            if r != col:
                factor = m[r][col] / m[col][col]
                m[r] = [x - factor * y for x, y in zip(m[r], m[col])]
    return [m[r][3] / m[r][r] for r in range(3)]


def signed_area(points):
    return sum((p.conjugate() * q).imag for p, q in zip(points, points[1:] + points[:1])) / 2


def circle(center, radius, clockwise):
    """Four cubic arcs starting at the rightmost point, in the original winding."""
    sign = 1 if clockwise else -1
    points = [center + radius * cmath.exp(1j * sign * k * math.pi / 2) for k in range(5)]
    return [("C", p, p + KAPPA * radius * 1j * sign * (p - center) / radius,
             q - KAPPA * radius * 1j * sign * (q - center) / radius, q) for p, q in zip(points, points[1:])]


def intersect(a, b):
    """Intersection of two lines given as (point, unit direction)."""
    (p, d), (q, e) = a, b
    det = (d.conjugate() * e).imag
    if abs(det) < 1e-9:
        return None
    return p + d * ((q - p).conjugate() * e).imag / det


def snap(direction):
    angle = cmath.phase(direction)
    target = round(angle / (math.pi / 4)) * math.pi / 4
    return cmath.exp(1j * target) if abs(angle - target) <= SNAP else direction


def keep_curves_round(pieces, points, unit):
    """Turn back into curve a line that bends gently into a neighbor and lies on a circle larger than
    itself together with that neighbor: a flattened stretch of a curve, such as the facets around a
    circle, rather than an edge. Checking one side at a time catches facets that end at a real corner
    where another shape covers the curve. Polygon corners turn 45 degrees or more, and a rounded
    rectangle's side with its corner does not fit one circle, so those stay lines."""
    n = len(points)
    span = lambda i, j: [points[k % n] for k in range(i, j + 1)]
    steps = 4  # samples in about two source pixels

    def heading(piece, at_end):
        if piece[0] == "line":
            return piece[4]
        i, j = piece[1], piece[2]
        if at_end:
            return points[j % n] - points[(j - min(steps, j - i)) % n]
        return points[(i + min(steps, j - i)) % n] - points[i % n]

    def gentle(a, b):
        return abs(a) > 1e-9 and abs(b) > 1e-9 and abs(cmath.phase(b / a)) < math.radians(30)

    def on_circle(i, j):
        fit = fit_circle(span(i, j))
        return fit and fit[1] > abs(points[j % n] - points[i % n]) / 2 and fit[3] <= 0.2 * unit and fit[2] <= 0.6 * unit

    flattened = []
    for k, piece in enumerate(pieces):
        before, after = pieces[k - 1], pieces[(k + 1) % len(pieces)]
        if piece[0] != "line" or len(pieces) < 3:
            continue
        i, j = piece[1], piece[2]
        if ((gentle(heading(before, True), piece[4]) and on_circle(i - (j - i), j))
                or (gentle(piece[4], heading(after, False)) and on_circle(i, j + (j - i)))):
            flattened.append(k)
    if not flattened:
        return pieces
    for k in flattened:
        pieces[k][0] = "curve"
    merged = []
    for piece in pieces:
        if merged and piece[0] == merged[-1][0] == "curve":
            merged[-1][2] = piece[2]
        else:
            merged.append(piece)
    if len(merged) > 1 and merged[0][0] == merged[-1][0] == "curve":
        merged[-1][2] = merged.pop(0)[2] + n
    return merged


def winding(point, polygon):
    """Winding number of a closed polygon of complex points around `point`."""
    count = 0
    for a, b in zip(polygon, polygon[1:] + polygon[:1]):
        side = ((b - a).conjugate() * (point - a)).imag
        if a.imag <= point.imag < b.imag and side > 0:
            count += 1
        elif b.imag <= point.imag < a.imag and side < 0:
            count -= 1
    return count


def outline(subpaths, unit):
    """Sampled polygons with bounding boxes for point-in-shape tests."""
    result = []
    for segments in subpaths:
        polygon = dense(segments, unit)[0]
        xs, ys = [q.real for q in polygon], [q.imag for q in polygon]
        result.append(((min(xs), min(ys), max(xs), max(ys)), polygon))
    return result


def covers(shape, point, margin=0):
    """True when the nonzero fill of a sampled shape contains the point or lies within `margin` of it."""
    near = [polygon for (x0, y0, x1, y1), polygon in shape
            if x0 - margin <= point.real <= x1 + margin and y0 - margin <= point.imag <= y1 + margin]
    if sum(winding(point, polygon) for polygon in near) != 0:
        return True
    return margin > 0 and any(distance_to_segment(point, a, b) <= margin
                              for polygon in near for a, b in zip(polygon, polygon[1:] + polygon[:1]))


def partial_circle(points, unit, canvas):
    """(center, radius, offsets) when most of an outline lies on one circle and the rest leaves it."""
    fit = fit_circle(points)
    if fit is None:
        return None
    center, radius = fit[0], fit[1]
    for limit in (0.2 * radius, 0.08 * radius, 2 * unit, CIRCLE_WORST * unit):
        inliers = [p for p in points if abs(abs(p - center) - radius) <= limit]
        # Half a turn of visible arc is at least 40% of any outline it can belong to here.
        fit = fit_circle(inliers) if len(inliers) >= max(12, 0.4 * len(points)) else None
        if fit is None:
            return None
        center, radius = fit[0], fit[1]
    if radius < 4 * unit or radius > max(canvas):
        return None
    offsets = [abs(p - center) - radius for p in points]
    away = sum(abs(o) > HIDDEN_SLACK * unit for o in offsets)
    loose = sum(CIRCLE_WORST * unit < abs(o) <= HIDDEN_SLACK * unit for o in offsets)
    # Without a stretch off the circle, regular_subpath decides with its stricter whole-circle test. A few
    # bumps up to the slack are allowed on the circle, but not a shape that is round only roughly.
    if away < 4 or loose > LOOSE_SHARE * len(points):
        return None
    on = [o for o in offsets if abs(o) <= CIRCLE_WORST * unit]
    if math.sqrt(sum(o * o for o in on) / len(on)) > CIRCLE_RMS * unit:
        return None
    # The arcs on the circle must cover at least half of the turn, in 5-degree bins.
    turns = {int((cmath.phase(p - center) + math.pi) / math.radians(5)) for p, o in zip(points, offsets)
             if abs(o) <= CIRCLE_WORST * unit}
    if len(turns) < 36:
        return None
    return center, radius, offsets


def coverage(shapes, box, step, margin):
    """A test for points of `box` that lie in the nonzero fill of any of the shapes, or within `margin`
    of it, on a raster of `step`. Testing each point against every edge took 28 s on a large outline."""
    import numpy as np
    from PIL import Image, ImageDraw, ImageFilter

    x0, y0, x1, y1 = box
    width, height = int((x1 - x0) / step) + 2, int((y1 - y0) / step) + 2
    covered = np.zeros((height, width), bool)
    for shape in shapes:
        # Each subpath adds its winding: +1 inside a counterclockwise one, -1 inside a clockwise one.
        total = np.zeros((height, width), np.int16)
        for _, polygon in shape:
            if len(polygon) < 3:
                continue
            mask = Image.new("L", (width, height), 0)
            ImageDraw.Draw(mask).polygon([((p.real - x0) / step, (p.imag - y0) / step) for p in polygon], fill=1)
            total += np.asarray(mask, np.int16) * (1 if signed_area(polygon) > 0 else -1)
        covered |= total != 0
    reach = 2 * math.ceil(margin / step) + 1
    grown = Image.fromarray(covered.astype(np.uint8) * 255).filter(ImageFilter.MaxFilter(reach))
    grown = np.asarray(grown) > 0

    def test(point):
        col, row = round((point.real - x0) / step), round((point.imag - y0) / step)
        return 0 <= row < height and 0 <= col < width and bool(grown[row, col])
    return test


def hidden(points, unit, above, canvas, center, offsets):
    """True when the gap between the outline and its circle is under shapes drawn above, or off the canvas,
    apart from slivers up to EXPOSED_DEPTH source pixels deep along at most EXPOSED_SHARE of the outline.

    Drawing the whole circle then changes the visible outline by no more than the slack, and removes the
    facets and bumps the tracer leaves along a curve that ends at an occluding edge."""
    reach = max(map(abs, offsets)) + unit
    x0, y0, x1, y1 = (center.real - abs(center - points[0]) - reach, center.imag - abs(center - points[0]) - reach,
                      center.real + abs(center - points[0]) + reach, center.imag + abs(center - points[0]) + reach)
    above = [[entry for entry in shape
              if entry[0][0] <= x1 and entry[0][2] >= x0 and entry[0][1] <= y1 and entry[0][3] >= y0]
             for shape in above]
    above = [shape for shape in above if shape]
    covered = coverage(above, (x0, y0, x1, y1), 0.5 * unit, unit)
    exposed = 0
    # The farthest points are the likeliest to be uncovered, so test them first.
    for o, p in sorted(zip(offsets, points), key=lambda pair: -abs(pair[0])):
        if abs(o) <= HIDDEN_SLACK * unit:
            break
        direction = (p - center) / abs(p - center)
        steps = max(1, math.ceil((abs(o) - 0.5 * unit) / (0.5 * unit)))
        uncovered = 0
        for k in range(steps + 1):
            q = p - direction * math.copysign(min(k * 0.5 * unit, abs(o) - 0.5 * unit), o)
            if 0 <= q.real <= canvas[0] and 0 <= q.imag <= canvas[1] and not covered(q):
                uncovered += 1
                if uncovered * 0.5 > EXPOSED_DEPTH:
                    return False
        exposed += uncovered > 0
        if exposed > EXPOSED_SHARE * len(points):
            return False
    return True


def arc(center, radius, start, sweep):
    """Cubic Bezier arcs of at most 90 degrees from angle `start` through `sweep` radians."""
    count = max(1, math.ceil(abs(sweep) / (math.pi / 2) - 1e-9))
    step = sweep / count
    k = 4 / 3 * math.tan(step / 4)
    result = []
    for n in range(count):
        p = center + radius * cmath.exp(1j * (start + n * step))
        q = center + radius * cmath.exp(1j * (start + (n + 1) * step))
        result.append(("C", p, p + k * 1j * (p - center), q - k * 1j * (q - center), q))
    return result


def splice_arcs(segments, points, where, center, radius, offsets, unit):
    """Replace the stretches of an outline that lie on its circle with exact arcs of that circle.

    The circle comes from the whole outline, so a short stretch cannot bend it the way a local fit
    did (local arcs lost accuracy on blobs and crossed junctions as crescents)."""
    n = len(points)
    on = [abs(o) <= CIRCLE_WORST * unit for o in offsets]
    # Bridge short bumps that stay within the slack.
    for i in range(n):
        if not on[i] and abs(offsets[i]) <= HIDDEN_SLACK * unit:
            gap = 1
            while gap <= 3 and not on[(i + gap) % n] and abs(offsets[(i + gap) % n]) <= HIDDEN_SLACK * unit:
                gap += 1
            if on[(i - 1) % n] and on[(i + gap) % n] and gap <= 3:
                for g in range(gap):
                    on[(i + g) % n] = True
    first = next((i for i in range(n) if not on[i]), None)
    if first is None:
        return None
    runs, i = [], first
    while i < first + n:
        j = i
        while j + 1 < first + n and on[(j + 1) % n] == on[i % n]:
            j += 1
        runs.append([on[i % n], i, j])
        i = j + 1
    # Arcs too short to matter stay as traced.
    for run in runs:
        if run[0]:
            sweep = sum(cmath.phase((points[(k + 1) % n] - center) / (points[k % n] - center))
                        for k in range(run[1], run[2]))
            if abs(sweep) < math.radians(15) or run[2] - run[1] < 6:
                run[0] = False
            run.append(sweep)
    if not any(run[0] for run in runs):
        return None
    merged = []
    for run in runs:
        if merged and not run[0] and not merged[-1][0]:
            merged[-1][2] = run[2]
        else:
            merged.append(run)
    arcs, ends = {}, {}
    for k, run in enumerate(merged):
        if run[0]:
            arcs[k] = arc(center, radius, cmath.phase(points[run[1] % n] - center), run[3])
            ends[run[1]], ends[run[2]] = arcs[k][0][1], arcs[k][-1][4]
    output = []
    for k, run in enumerate(merged):
        if run[0]:
            output.extend(arcs[k])
            continue
        # The traced stretch runs from the end of the previous arc to the start of the next one.
        before, after = merged[k - 1], merged[(k + 1) % len(merged)]
        a = before[2] if before[0] else run[1]
        b = after[1] if after[0] else run[2] + 1
        piece = stretch(segments, where, a, b if b > a else b + n)
        if before[0]:
            piece[0] = move_start(piece[0], ends[a])
        if after[0]:
            piece[-1] = move_end(piece[-1], ends[b])
        output.extend(piece)
    return output


def regular_subpath(segments, unit, stats, sampled=None):
    points, where = sampled or dense(segments, unit)
    if len(points) < 12:
        return segments
    whole = fit_circle(points)
    if (whole and whole[1] >= 2 * unit and whole[2] <= CIRCLE_WORST * unit and whole[3] <= CIRCLE_RMS * unit
            and abs(abs(signed_area(points)) / (math.pi * whole[1] ** 2) - 1) < 0.15):
        stats["circles"] += 1
        return circle(whole[0], whole[1], signed_area(points) > 0)
    oval = fit_ellipse(points)
    if (oval and oval[2] >= 2 * unit and oval[1] / oval[2] < 8 and oval[4] <= CIRCLE_WORST * unit
            and oval[5] <= ELLIPSE_RMS * unit
            and abs(abs(signed_area(points)) / (math.pi * oval[1] * oval[2]) - 1) < 0.15):
        stats["ellipses"] += 1
        return ellipse(*oval[:4], signed_area(points) > 0)
    n = len(points)
    vertices = breakpoints(points, 0.8 * unit)
    if len(vertices) < 3:
        return segments
    # Start at the sharpest vertex so no straight edge wraps around the start of the list.
    def bend(k):
        a, b, c = points[vertices[k - 1]], points[vertices[k]], points[vertices[(k + 1) % len(vertices)]]
        return abs(cmath.phase((c - b) / (b - a))) if abs(b - a) > 1e-9 and abs(c - b) > 1e-9 else 0
    first = max(range(len(vertices)), key=bend)
    vertices = [v if v >= vertices[first] else v + n for v in vertices[first:] + vertices[:first]]
    vertices.append(vertices[0] + n)
    span = lambda i, j: [points[k % n] for k in range(i, j + 1)]

    def on_arc(i, j):
        """True when the run and its surroundings lie on one circle: part of a curve, not a polygon edge."""
        margin = (j - i) // 2
        fit = fit_circle(span(i - margin, j + margin))
        return fit is not None and fit[1] <= 150 * unit and fit[3] <= 0.15 * unit and fit[2] <= 0.6 * unit

    pieces, k = [], 0
    while k < len(vertices) - 1:
        line, j = straight(span(vertices[k], vertices[k + 1]), unit), k + 1
        while line and j < len(vertices) - 1:
            longer = straight(span(vertices[k], vertices[j + 1]), unit)
            if not longer:
                break
            line, j = longer, j + 1
        if (line and abs(points[vertices[j] % n] - points[vertices[k] % n]) >= 3 * unit
                and not on_arc(vertices[k], vertices[j])):
            stats["lines"] += 1
            pieces.append(["line", vertices[k], vertices[j], *line])
        elif pieces and pieces[-1][0] == "curve":
            pieces[-1][2] = vertices[j]
        else:
            pieces.append(["curve", vertices[k], vertices[j]])
        k = j
    if len(pieces) > 1 and pieces[0][0] == pieces[-1][0] == "curve":
        pieces[-1][2] = pieces.pop(0)[2] + n
    pieces = keep_curves_round(pieces, points, unit)
    if not any(piece[0] == "line" for piece in pieces):
        return segments
    for piece in pieces:
        if piece[0] == "line" and abs(points[piece[2] % n] - points[piece[1] % n]) >= 4 * unit:
            snapped = snap(piece[4])
            if snapped != piece[4]:
                stats["snapped"] += 1
                piece[4] = snapped
    # Lines meet at the intersections of their neighbors; curves are moved onto adjacent lines.
    joints = []
    for k in range(len(pieces)):
        a, b = pieces[k - 1], pieces[k]
        x = old = points[b[1] % n]
        if a[0] == "line" and b[0] == "line":
            x = intersect((a[3], a[4]), (b[3], b[4]))
            if x is None or abs(x - old) > 4 * unit:
                x = None
        if x is None or not (a[0] == b[0] == "line"):
            x = old
            for piece in (a, b):
                if piece[0] == "line":
                    x = piece[3] + piece[4] * ((x - piece[3]) / piece[4]).real
        joints.append(x)
    result = []
    for k, piece in enumerate(pieces):
        start, end = joints[k], joints[(k + 1) % len(pieces)]
        if piece[0] == "line":
            result.append(("L", start, end))
            continue
        run = stretch(segments, where, piece[1], piece[2])
        run[0] = move_start(run[0], start)
        run[-1] = move_end(run[-1], end)
        result.extend(run)
    return result


def move_start(segment, point):
    """Move a segment's start, carrying the nearest control point along to keep the tangent."""
    if segment[0] == "L":
        return ("L", point, segment[2])
    return ("C", point, segment[2] + point - segment[1], segment[3], segment[4])


def move_end(segment, point):
    if segment[0] == "L":
        return ("L", segment[1], point)
    return ("C", segment[1], segment[2], segment[3] + point - segment[4], point)


def format_path(subpaths):
    def xy(p):
        return f"{p.real:.2f} {p.imag:.2f}"
    parts = []
    for segments in subpaths:
        parts.append(f"M{xy(segments[0][1])}")
        for s in segments:
            parts.append(f"L{xy(s[2])}" if s[0] == "L" else f"C{xy(s[2])} {xy(s[3])} {xy(s[4])}")
        parts.append("Z")
    return "".join(parts)


def regularize(path):
    """Rewrite an SVG file in place; leave it untouched if it uses anything unsupported."""
    ET.register_namespace("", NS)
    tree = ET.parse(path)
    root = tree.getroot()
    width = float(re.match(r"[\d.]+", root.get("width", "1")).group())
    box = root.get("viewBox")
    unit = float(box.split()[2]) / width if box else 1.0
    stats = {"circles": 0, "ellipses": 0, "hidden": 0, "arcs": 0, "lines": 0, "snapped": 0}
    try:
        rewrites = []

        def visit(element, matrix):
            matrix = compose(matrix, parse_transform(element.get("transform")))
            tag = element.tag.split("}")[-1]
            if tag == "path":
                rewrites.append((element, parse_path(element.get("d", ""), matrix)))
            elif tag not in ("svg", "g"):
                raise Unsupported(tag)
            for child in element:
                visit(child, matrix)

        for child in root:
            visit(child, (1, 0, 0, 1, 0, 0))
    except (Unsupported, ValueError, IndexError):
        return None
    if box:
        canvas = tuple(float(v) for v in box.split()[2:])
    else:
        canvas = (width, float(re.match(r"[\d.]+", root.get("height", "1")).group()))
    rewrites = [(element, [s for s in subpaths if len(s) >= 2]) for element, subpaths in rewrites]
    shapes = {}

    def shape(index):
        if index not in shapes:
            shapes[index] = outline(rewrites[index][1], unit)
        return shapes[index]

    for index, (element, subpaths) in enumerate(rewrites):
        result = []
        for k, segments in enumerate(subpaths):
            sampled = dense(segments, unit)
            points = sampled[0]
            found = len(points) >= 12 and partial_circle(points, unit, canvas)
            if found:
                center, radius, offsets = found
                # Only an outer boundary, not a hole, may become a whole disk.
                if (not covers(shape(index)[:k] + shape(index)[k + 1:], points[0])
                        and hidden(points, unit, [shape(i) for i in range(index + 1, len(rewrites))], canvas,
                                   center, offsets)):
                    stats["hidden"] += 1
                    result.append(circle(center, radius, signed_area(points) > 0))
                    continue
                spliced = splice_arcs(segments, *sampled, center, radius, offsets, unit)
                if spliced:
                    stats["arcs"] += 1
                    result.append(spliced)
                    continue
            result.append(regular_subpath(segments, unit, stats, sampled))
        element.set("d", format_path(result))
        element.attrib.pop("transform", None)
    for element in root.iter():
        if element is not root:
            element.attrib.pop("transform", None)
    tree.write(path, encoding="utf-8")
    return stats
