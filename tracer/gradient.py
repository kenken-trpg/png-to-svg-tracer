"""Find smooth color ramps that the flat-color restore split into bands, and fill them with gradients.

The restored label image is split into connected regions. Neighboring regions whose shared border
has only a small color step in the original, and whose pixels together follow one linear ramp of
color, are merged. A merged region that changes color noticeably gets a placeholder color of its own
for tracing; `apply` then swaps that fill for a linearGradient along the ramp.
"""
import heapq
import math

import numpy as np

RAMP_RMS = 7.0     # largest RMS (0-255) of the original around the fitted ramp of a merged region
BORDER_STEP = 5.0  # largest mean color step between neighboring pixels across a merged border
MIN_RANGE = 16.0   # smallest color change across a region for it to be drawn as a gradient


def moments(region, count, x, y, colors):
    """Per-region sums for least-squares fits of color against position."""
    def total(weights=None):
        return np.bincount(region, weights, minlength=count)
    stats = [total(), total(x), total(y), total(x * x), total(x * y), total(y * y)]
    for c in colors:
        stats += [total(c), total(c * x), total(c * y), total(c * c)]
    return np.stack(stats, 1)


def solve(a, b):
    """3x3 linear system by Cramer's rule. Closed forms here, because NumPy's LAPACK calls make
    OpenBLAS reserve buffers that failed under the worker's address-space cap."""
    def det(m):
        return (m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1]) - m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0])
                + m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0]))
    d = det(a)
    if abs(d) < 1e-12:
        return None
    result = []
    for col in range(3):
        m = [[b[r] if c == col else a[r][c] for c in range(3)] for r in range(3)]
        result.append(det(m) / d)
    return result


def fit(stat):
    """RMS of the linear ramp through a region's pixels, and its coefficients per channel (3x3)."""
    n, sx, sy, sxx, sxy, syy = (float(v) for v in stat[:6])
    a = [[n, sx, sy], [sx, sxx, sxy], [sy, sxy, syy]]
    error, coefficients = 0.0, []
    for k in range(3):
        b = [float(v) for v in stat[6 + 4 * k:9 + 4 * k]]
        beta = solve(a, b) or [b[0] / n, 0.0, 0.0]
        error += float(stat[9 + 4 * k]) - sum(p * q for p, q in zip(beta, b))
        coefficients.append(beta)
    return math.sqrt(max(error, 0) / (3 * n)), np.array(coefficients)


def distinct(color, used):
    """A placeholder color at least 3 levels from every used one: tracers may merge colors a level or
    two apart, and VTracer moves them that much when it averages its clusters."""
    placeholder = [int(v) for v in color]
    while any(max(abs(placeholder[k] - c[k]) for k in range(3)) < 3 for c in used):
        placeholder[0] = (placeholder[0] + 3) % 256
    placeholder = tuple(placeholder) + (255,)
    used.add(placeholder)
    return placeholder


def radial(region, flat_region, count, x, y, channels, neighbors, pairs, steps, height, width):
    """Chains of nested regions (a disk inside rings, each enclosed by the next) whose colors follow
    the distance from the disk's center: the bands of a radial gradient."""
    order = np.argsort(flat_region, kind="stable")
    bounds = np.searchsorted(flat_region[order], np.arange(count + 1))
    pixels = lambda i: order[bounds[i]:bounds[i + 1]]
    edge = set(np.unique(np.concatenate([region[0], region[-1], region[:, 0], region[:, -1]])).tolist())
    border = np.bincount(pairs.ravel(), minlength=count)
    shared = {}
    for a, b in pairs:
        key = (int(a), int(b))
        shared[key] = shared.get(key, 0) + 1
    length = lambda a, b: shared.get((min(a, b), max(a, b)), 0)
    taken, found = set(), []
    for seed in range(count):
        # Enclosed by one region it blends into; strokes crossing it have hard edges and are ignored.
        soft = neighbors.get(seed, {})
        if seed in taken or seed in edge or len(soft) != 1 or length(seed, next(iter(soft))) < 0.6 * border[seed]:
            continue
        chain, inside = [seed], {seed}
        index = pixels(seed)
        cx, cy = x[index].mean(), y[index].mean()
        best = None
        while True:
            outer = set(neighbors.get(chain[-1], {})) - inside
            if len(outer) != 1:
                break
            (next_region,) = outer
            if next_region in taken:
                break
            trial = np.concatenate([index, pixels(next_region)])
            distance = np.hypot(x[trial] - cx, y[trial] - cy)
            # Color = intercept + slope * distance, per channel.
            mean_d, spread = distance.mean(), distance.var()
            error, coefficients = 0.0, []
            for c in channels:
                values = c[trial]
                covariance = ((distance - mean_d) * (values - values.mean())).mean()
                slope = float(covariance / spread) if spread > 1e-9 else 0.0
                intercept = float(values.mean() - slope * mean_d)
                error += float(((intercept + slope * distance - values) ** 2).sum())
                coefficients.append((intercept, slope))
            if math.sqrt(error / (3 * len(trial))) > RAMP_RMS:
                break
            chain.append(next_region)
            inside.add(next_region)
            index = trial
            reach = float(np.percentile(distance, 99))
            coefficients = np.array(coefficients)
            best = (list(chain), complex(cx, cy), reach, coefficients[:, 0].clip(0, 255),
                    (coefficients[:, 0] + coefficients[:, 1] * reach).clip(0, 255))
        if best and len(best[0]) >= 2 and np.abs(best[4] - best[3]).max() >= MIN_RANGE:
            found.append(best)
            taken.update(best[0])
    return {"radial": found}, taken


def find(index, colors, original, scale, limit=256):
    """Merge banded ramps in the restored labels.

    index: label image; colors: (K, 4) RGBA uint8 per label; original: float RGB (0-255) at the
    same size. Returns the new label image, its colors and {label: (kind, start, end, color0, color1)} in
    pixel coordinates."""
    import cv2

    height, width = index.shape
    region = np.zeros(index.shape, np.int32)
    count = 0
    for label in range(len(colors)):
        mask = (index == label).astype(np.uint8)
        if not mask.any():
            continue
        n, parts = cv2.connectedComponents(mask, connectivity=4)
        region[mask.astype(bool)] = parts[mask.astype(bool)] + count - 1
        count += n - 1
    owner = np.zeros(count, np.int32)
    owner[region.ravel()] = index.ravel()
    flat_region = region.ravel()
    y, x = np.mgrid[:height, :width]
    x, y = (x.ravel() + 0.5) / scale, (y.ravel() + 0.5) / scale
    channels = [original[..., k].ravel().astype(np.float64) for k in range(3)]
    stats = moments(flat_region, count, x, y, channels)
    # Borders between regions: pixel pairs across them, with the color step there in the original.
    pairs, steps = [], []
    for a, b, oa, ob in ((region[:, :-1], region[:, 1:], original[:, :-1], original[:, 1:]),
                         (region[:-1], region[1:], original[:-1], original[1:])):
        cross = a != b
        pairs.append(np.stack([a[cross], b[cross]], 1))
        steps.append(np.sqrt(((oa[cross] - ob[cross]) ** 2).sum(-1)))
    pairs, steps = np.concatenate(pairs), np.concatenate(steps)
    if not len(pairs):
        return index, colors, {}
    pairs.sort(1)
    keys = pairs[:, 0].astype(np.int64) * count + pairs[:, 1]
    unique, inverse = np.unique(keys, return_inverse=True)
    lengths = np.bincount(inverse)
    mean_step = np.bincount(inverse, steps) / lengths
    opaque = colors[:, 3] == 255
    parent = list(range(count))

    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    neighbors = {}
    for key, length, step in zip(unique, lengths, mean_step):
        a, b = divmod(int(key), count)
        if step <= BORDER_STEP * 2 and length >= 2 and opaque[owner[a]] and opaque[owner[b]] and owner[a] != owner[b]:
            neighbors.setdefault(a, {})[b] = step
            neighbors.setdefault(b, {})[a] = step
    ramps, taken = radial(region, flat_region, count, x, y, channels, neighbors, pairs, steps, height, width)
    for i in taken:
        neighbors.pop(i, None)
    for around in neighbors.values():
        for i in taken & set(around):
            around.pop(i)
    total = {i: stats[i].copy() for i in neighbors}
    members = {i: 1 for i in neighbors}
    queue = []
    for a, around in neighbors.items():
        for b, step in around.items():
            if a < b and step <= BORDER_STEP:
                queue.append((fit(total[a] + total[b])[0], a, b))
    heapq.heapify(queue)
    while queue:
        cost, a, b = heapq.heappop(queue)
        a, b = root(a), root(b)
        if a == b:
            continue
        rms, _ = fit(total[a] + total[b])
        if rms > RAMP_RMS:
            continue
        if rms > cost + 1e-6:
            heapq.heappush(queue, (rms, a, b))
            continue
        parent[b] = a
        total[a] = total[a] + total.pop(b)
        members[a] += members.pop(b)
        merged = {}
        for side in (a, b):
            for other, step in neighbors.pop(side, {}).items():
                other = root(other)
                if other != a:
                    merged[other] = min(step, merged.get(other, step))
        neighbors[a] = merged
        for other, step in merged.items():
            neighbors[other] = {root(k): v for k, v in neighbors.get(other, {}).items() if root(k) != a}
            neighbors[other][a] = step
            if step <= BORDER_STEP:
                heapq.heappush(queue, (fit(total[a] + total[other])[0], a, other))
    groups = {}
    for i in range(count):
        if i not in taken:
            groups.setdefault(root(i), []).append(i)
    for parts, center, radius, color0, color1 in ramps.pop("radial", []):
        groups[("radial", parts[0])] = (parts, center, radius, color0, color1)
    used = {tuple(int(v) for v in c) for c in colors}
    new_index = index.copy()
    new_colors = [tuple(int(v) for v in c) for c in colors]
    for top, parts in groups.items():
        if isinstance(top, tuple):
            parts, center, radius, color0, color1 = parts
            label = len(new_colors)
            if label >= min(limit, 256):
                break
            placeholder = distinct(((color0 + color1) / 2).round(), used)
            new_colors.append(placeholder)
            new_index.reshape(-1)[np.isin(flat_region, parts)] = label
            ramps[label] = ("radial", center * scale, radius * scale, color0, color1)
            continue
        if len(parts) < 2:
            continue
        stat = total[top]
        n = stat[0]
        _, beta = fit(stat)
        gradient = beta[:, 1:]  # color change per source pixel, (3, 2)
        # The ramp runs along the leading eigenvector of G^T G (closed form for 2x2).
        g = gradient.tolist()  # plain arithmetic: NumPy's matrix product would call BLAS
        m = [[sum(g[k][i] * g[k][j] for k in range(3)) for j in range(2)] for i in range(2)]
        m = np.array(m)
        angle = 0.5 * math.atan2(2 * m[0, 1], m[0, 0] - m[1, 1])
        direction = complex(math.cos(angle), math.sin(angle))
        strength = math.sqrt(max(0.0, (m[0, 0] + m[1, 1]) / 2 + math.hypot((m[0, 0] - m[1, 1]) / 2, m[0, 1])))
        mean = complex(stat[1] / n, stat[2] / n)
        # Extent of the region along the ramp: from its pixels' projections.
        inside = np.isin(flat_region, parts)
        along = (x[inside] - mean.real) * direction.real + (y[inside] - mean.imag) * direction.imag
        low, high = np.percentile(along, 1), np.percentile(along, 99)
        if (high - low) * strength < MIN_RANGE:
            continue
        center = np.array([beta[k, 0] + beta[k, 1] * mean.real + beta[k, 2] * mean.imag for k in range(3)])
        slope = np.array([g[k][0] * direction.real + g[k][1] * direction.imag for k in range(3)])
        start, end = mean + direction * low, mean + direction * high
        color0, color1 = (center + slope * low).clip(0, 255), (center + slope * high).clip(0, 255)
        label = len(new_colors)
        if label >= min(limit, 256):
            break
        new_colors.append(distinct(((color0 + color1) / 2).round(), used))
        new_index.reshape(-1)[inside] = label
        ramps[label] = ("linear", start * scale, end * scale, color0, color1)
    return new_index, np.array(new_colors, np.uint8), ramps


def apply(svg_path, ramps, colors):
    """Swap the placeholder fills in a traced SVG for gradients (coordinates in viewBox units)."""
    import re

    text = svg_path.read_text(encoding="utf-8")
    fills = {f.lower() for f in re.findall(r'fill="(#[0-9a-fA-F]{6})"', text)}
    defs = []
    for k, (label, (kind, start, end, color0, color1)) in enumerate(ramps.items()):
        placeholder = [int(v) for v in colors[label][:3]]
        hex0 = "#" + "".join(f"{int(round(v)):02x}" for v in color0)
        hex1 = "#" + "".join(f"{int(round(v)):02x}" for v in color1)
        name = f"ramp{k}"
        # VTracer averages its clusters, which moves a color by a level or two; placeholders are 3 apart.
        matches = [f for f in fills
                   if max(abs(int(f[1 + 2 * i:3 + 2 * i], 16) - placeholder[i]) for i in range(3)) <= 2]
        if not matches:
            continue
        for fill in matches:
            text = re.sub(rf'fill="{fill}"', f'fill="url(#{name})"', text, flags=re.IGNORECASE)
            fills.discard(fill)
        stops = f'<stop offset="0" stop-color="{hex0}"/><stop offset="1" stop-color="{hex1}"/>'
        if kind == "radial":
            defs.append(f'<radialGradient id="{name}" gradientUnits="userSpaceOnUse" cx="{start.real:.1f}" '
                        f'cy="{start.imag:.1f}" r="{end:.1f}">{stops}</radialGradient>')
        else:
            defs.append(f'<linearGradient id="{name}" gradientUnits="userSpaceOnUse" x1="{start.real:.1f}" '
                        f'y1="{start.imag:.1f}" x2="{end.real:.1f}" y2="{end.imag:.1f}">{stops}</linearGradient>')
    if defs:
        tag = re.search(r"<svg\b[^>]*>", text).group()
        text = text.replace(tag, tag + "<defs>" + "".join(defs) + "</defs>", 1)
        svg_path.write_text(text, encoding="utf-8")
    return len(defs)
