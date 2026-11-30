"""Regularize traced SVG outlines toward the geometry they were drawn with.

Straight runs become least-squares lines that meet at sharp corners, lines within
1.5 degrees of 0/45/90 degrees snap to those angles, and outlines that fit a circle
become one; curves keep the tracer's own segments. Edits stay within a fraction of a source pixel, so the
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


def regular_subpath(segments, unit, stats):
    points, where = dense(segments, unit)
    if len(points) < 12:
        return segments
    whole = fit_circle(points)
    if (whole and whole[1] >= 2 * unit and whole[2] <= CIRCLE_WORST * unit and whole[3] <= CIRCLE_RMS * unit
            and abs(abs(signed_area(points)) / (math.pi * whole[1] ** 2) - 1) < 0.15):
        stats["circles"] += 1
        return circle(whole[0], whole[1], signed_area(points) > 0)
    n = len(points)
    vertices = breakpoints(points, 0.8 * unit)
    if len(vertices) < 3:
        return segments
    # Start at the sharpest vertex so no straight edge wraps around the start of the list.
    def bend(k):
        a, b, c = points[vertices[k - 1]], points[vertices[k]], points[vertices[(k + 1) % len(vertices)]]
        return abs(cmath.phase((c - b) / (b - a))) if abs(b - a) > 1e-9 and abs(c - b) > 1e-9 else 0
    first = max(range(len(vertices)), key=bend)
    vertices = [v if v >= vertices[first] else v + n for v in vertices[first:] + vertices[:first]] + [vertices[first] + n]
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
    stats = {"circles": 0, "lines": 0, "snapped": 0}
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
    for element, subpaths in rewrites:
        element.set("d", format_path([regular_subpath(s, unit, stats) for s in subpaths if len(s) >= 2]))
        element.attrib.pop("transform", None)
    for element in root.iter():
        if element is not root:
            element.attrib.pop("transform", None)
    tree.write(path, encoding="utf-8")
    return stats
