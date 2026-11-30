"""Limits and choices shared by the app and the conversion worker."""
import os

MAX_UPLOAD = 10 * 1024**2
MAX_PIXELS = 16_000_000
MAX_OUTPUT = 4 * 1024**2
MAX_RENDER = 4096
TIMEOUT = 30

COLOR_MODES = ("カラー", "白黒", "線画")
PRESETS = ("シンプル", "標準", "高精細")
REPAIRS = ("off", "denoise", "restore")
ENGINES = ("vtracer", "palette")
COLOR_LIMITS = (2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64)
BACKGROUNDS = ("keep", "transparent")
ZOOMS = (1, 2, 4)

# Exit codes of the worker; app.py shows a message for each.
TOO_LARGE = 2
UNREADABLE = 3
OUTPUT_LIMIT = 4
BAD_ARGUMENTS = 5


def trace_edge(preset):
    if preset == "高精細" and os.environ.get("PNG_TRACER_PROFILE") == "local":
        return 2048
    return 1024


def palette_edge(preset):
    return 768 if preset == "高精細" else 512


def palette_colors(preset):
    """Colors of the fallback tracer and of the reduced trace of photos."""
    return {"シンプル": 16, "標準": 64, "高精細": 128}[preset]
