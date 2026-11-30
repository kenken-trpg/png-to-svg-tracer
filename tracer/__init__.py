"""PNG/JPEG to SVG tracing: the worker (worker.py) and the steps it runs.

    settings    limits and choices shared with app.py
    repair      transparent background, denoising, restoring flat colors at a higher resolution
    palette     the fallback tracer (Potrace per color, or pixel strips)
    gradient    linear and radial gradients for smooth color ramps
    vector      straight lines, corners, circles and ellipses in traced outlines
    centerline  line art as strokes along the middle of each line
    compact     shorter path data
"""
