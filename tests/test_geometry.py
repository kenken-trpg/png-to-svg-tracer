"""Unit tests of the pure-Python geometry: path compaction, shape fits, centerlines and gradients."""
import cmath
import math

import numpy as np
import pytest

from conftest import render
from tracer import centerline, compact, gradient, vector


class TestCompact:
    @pytest.mark.parametrize("value, step, text", [
        (0.0, 0.1, "0"), (-0.04, 0.1, "0"), (0.5, 0.1, ".5"), (-0.5, 0.1, "-.5"), (12.0, 0.1, "12"),
        (686.0799999999999, 0.1, "686.1"), (3.0, 1, "3"), (-2.6, 1, "-3"),
    ])
    def test_number(self, value, step, text):
        assert compact.number(value, step) == text

    def test_join_needs_no_space_before_minus_or_second_decimal_point(self):
        assert compact.join(["1", "-2", ".5", ".5", "3"]) == "1-2 .5.5 3"

    def test_flat_curve_becomes_line(self):
        segments = [("C", 0j, 1 + 0.01j, 2 - 0.01j, 3 + 0j), ("L", 3 + 0j, 6 + 0j)]
        assert compact.reduce(segments, 0.05) == [("L", 0j, 6 + 0j)]

    def test_curved_curve_stays(self):
        segment = ("C", 0j, 1 + 2j, 2 + 2j, 3 + 0j)
        assert compact.reduce([segment], 0.05) == [segment]

    def test_rewrite_draws_the_same_and_is_smaller(self, tmp_path):
        path = tmp_path / "a.svg"
        d = ("M10.000000 10.000000 C 10.0 10.0 50.00000001 10.0 50.0 10.0 L 90.0 10.0 L 90.0 90.0 "
             "C 70 120 30 120 10 90 Z")
        original = (f'<svg xmlns="http://www.w3.org/2000/svg" width="100" height="100" viewBox="0 0 100 100">'
                    f'<path d="{d}" fill="#336699" fill-opacity="1" stroke="none" transform="translate(0,0)"/></svg>')
        path.write_text(original)
        assert compact.compact(path)
        rewritten = path.read_text()
        assert len(rewritten) < len(original)
        assert np.abs(render(rewritten, (100, 100)) - render(original, (100, 100))).max() <= 8

    def test_unsupported_element_is_left_alone(self, tmp_path):
        path = tmp_path / "a.svg"
        text = '<svg xmlns="http://www.w3.org/2000/svg" width="10" height="10"><text>a</text></svg>'
        path.write_text(text)
        assert not compact.compact(path)
        assert path.read_text() == text


def on_ellipse(center, a, b, rotation, count=80):
    turn = cmath.exp(1j * rotation)
    return [center + turn * complex(a * math.cos(t), b * math.sin(t))
            for t in (2 * math.pi * k / count for k in range(count))]


class TestVector:
    def test_fit_circle(self):
        center, radius, worst, rms = vector.fit_circle(on_ellipse(5 + 7j, 3, 3, 0))
        assert abs(center - (5 + 7j)) < 1e-6 and abs(radius - 3) < 1e-6 and worst < 1e-6

    def test_fit_line(self):
        center, direction, worst, rms = vector.fit_line([complex(t, 2 * t + 1) for t in range(10)])
        assert abs(abs((direction / complex(1, 2)).imag)) < 1e-9 and worst < 1e-9

    def test_fit_ellipse(self):
        center, a, b, rotation, worst, rms = vector.fit_ellipse(on_ellipse(40 + 30j, 20, 8, 0.4))
        assert abs(center - (40 + 30j)) < 1e-3
        assert abs(a - 20) < 1e-3 and abs(b - 8) < 1e-3
        assert abs((rotation / cmath.exp(0.4j)).imag) < 1e-3  # the major axis, either way along it
        assert rms < 1e-3

    def test_fit_ellipse_needs_six_points(self):
        assert vector.fit_ellipse([0j, 1 + 0j, 1j]) is None

    def test_eigenvectors3(self):
        m = [[2.0, 0.0, 0.0], [0.0, 3.0, 0.0], [0.0, 0.0, 5.0]]
        for vector3 in vector.eigenvectors3(m):
            product = [sum(m[r][c] * vector3[c] for c in range(3)) for r in range(3)]
            ratio = [p / v for p, v in zip(product, vector3, strict=True) if abs(v) > 1e-9]
            assert max(ratio) - min(ratio) < 1e-9

    def test_regularize_turns_a_wobbly_circle_into_a_circle(self, tmp_path):
        points = [p + 0.15 * cmath.exp(1j * 7 * k) for k, p in enumerate(on_ellipse(50 + 50j, 30, 30, 0, 48))]
        d = "M" + " L".join(f"{p.real:.2f} {p.imag:.2f}" for p in points) + " Z"
        path = tmp_path / "c.svg"
        path.write_text('<svg xmlns="http://www.w3.org/2000/svg" width="100" height="100" viewBox="0 0 100 100">'
                        f'<path d="{d}" fill="#000"/></svg>')
        stats = vector.regularize(path)
        assert stats["circles"] == 1


class TestCenterline:
    def test_thin_leaves_a_one_pixel_line(self):
        ink = np.zeros((20, 40), bool)
        ink[8:13, 5:35] = True
        skeleton = centerline.thin(ink)
        assert skeleton[:, 10:30].sum(0).max() == 1
        assert skeleton[:, 10:30].any(0).all()

    def test_trace_measures_width(self):
        import cv2
        ink = np.zeros((120, 160), np.uint8)
        cv2.line(ink, (20, 30), (140, 90), 1, 9, cv2.LINE_8)
        paths, leftover = centerline.trace(ink.astype(bool), 1)
        assert len(paths) == 1
        assert abs(paths[0][2] - 9) < 1.5
        assert leftover.sum() < 0.05 * ink.sum()

    def test_dot_is_kept(self):
        ink = np.zeros((30, 30), bool)
        ink[14:17, 14:17] = True
        paths, _ = centerline.trace(ink, 1)
        assert len(paths) == 1


class TestGradient:
    def test_solve(self):
        assert gradient.solve([[2, 0, 0], [0, 4, 0], [0, 0, 8]], [2, 8, 32]) == pytest.approx([1, 2, 4])
        assert gradient.solve([[1, 2, 3], [2, 4, 6], [0, 0, 1]], [1, 2, 3]) is None

    def test_bands_of_a_ramp_become_one_linear_gradient(self):
        height, width, bands = 40, 120, 8
        x = np.tile(np.arange(width, dtype=np.float32), (height, 1))
        original = np.stack([40 + 1.5 * x, 200 - x, np.full_like(x, 90)], -1)
        index = np.minimum((x * bands / width).astype(np.int64), bands - 1)
        colors = np.array([[*original[0, int((k + 0.5) * width / bands)].round(), 255] for k in range(bands)],
                          np.uint8)
        index, colors, ramps = gradient.find(index, colors, original, 1)
        kinds = [ramp[0] for ramp in ramps.values()]
        assert kinds == ["linear"]
        assert len(np.unique(index)) == 1
