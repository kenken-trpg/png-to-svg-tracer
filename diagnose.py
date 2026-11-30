"""Temporary probe: why does the VTracer worker die on Community Cloud? Prints a plain-text report."""
import os
import platform
import resource
import subprocess
import sys
import tempfile
from pathlib import Path

PROBE = r"""
import os, resource, sys
for v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ.setdefault(v, "1")
mode, size, cap_mib, stack_mib = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])
if cap_mib:
    resource.setrlimit(resource.RLIMIT_AS, (cap_mib << 20, cap_mib << 20))
if stack_mib:
    resource.setrlimit(resource.RLIMIT_STACK, (stack_mib << 20, stack_mib << 20))
from PIL import Image, ImageDraw
image = Image.new("RGB", (size, size), "white")
draw = ImageDraw.Draw(image)
for i in range(12):
    draw.ellipse((i * size // 16, i * size // 20, i * size // 16 + size // 3, i * size // 20 + size // 4),
                 fill=(40 * i % 256, 90, 200 - 10 * i))
path = os.path.join(sys.argv[5], "probe.png")
image.save(path)
def status(tag):
    fields = dict(line.split(":", 1) for line in open("/proc/self/status") if ":" in line)
    print(tag, "VmPeak", fields.get("VmPeak", "?").strip(), "VmSize", fields.get("VmSize", "?").strip(),
          "VmRSS", fields.get("VmRSS", "?").strip(), "Threads", fields.get("Threads", "?").strip(), flush=True)
status("before-import")
import vtracer
status("after-import")
if mode == "import":
    sys.exit(0)
vtracer.convert_image_to_svg_py(path, path + ".svg", colormode="color", color_precision=7,
                                filter_speckle=4, layer_difference=6, length_threshold=4)
status("after-trace")
print("svg bytes", os.path.getsize(path + ".svg"), flush=True)
"""


def read(path, limit=4000):
    try:
        return Path(path).read_text(errors="replace")[:limit]
    except OSError as error:
        return f"<{error}>"


def main():
    out = []
    out.append(f"python {sys.version}")
    out.append(f"platform {platform.platform()} machine {platform.machine()} libc {platform.libc_ver()}")
    out.append(f"uname {os.uname()}")
    out.append(f"cpu_count {os.cpu_count()} affinity {len(os.sched_getaffinity(0)) if hasattr(os, 'sched_getaffinity') else '?'}")
    for name in ("RLIMIT_AS", "RLIMIT_STACK", "RLIMIT_DATA", "RLIMIT_NPROC", "RLIMIT_NOFILE", "RLIMIT_FSIZE"):
        out.append(f"{name} {resource.getrlimit(getattr(resource, name))}")
    cpuinfo = read("/proc/cpuinfo", 200000)
    for key in ("model name", "flags", "Features", "CPU part"):
        line = next((line for line in cpuinfo.splitlines() if line.startswith(key)), None)
        if line:
            out.append(line[:1500])
    out.append("meminfo " + " | ".join(read("/proc/meminfo").splitlines()[:4]))
    for path in ("/sys/fs/cgroup/memory.max", "/sys/fs/cgroup/memory/memory.limit_in_bytes", "/proc/version",
                 "/proc/sys/vm/overcommit_memory", "/proc/sys/kernel/randomize_va_space"):
        out.append(f"{path}: {read(path, 300).strip()}")
    try:
        import vtracer
        out.append(f"vtracer {getattr(vtracer, '__file__', '?')}")
    except Exception as error:  # noqa: BLE001
        out.append(f"vtracer import error {error!r}")
    with tempfile.TemporaryDirectory() as temp:
        for mode, size, cap, stack in [("import", 64, 0, 0), ("trace", 64, 0, 0), ("trace", 64, 448, 0),
                                       ("trace", 512, 0, 0), ("trace", 512, 448, 0), ("trace", 512, 0, 64),
                                       ("trace", 512, 2048, 0)]:
            try:
                result = subprocess.run([sys.executable, "-c", PROBE, mode, str(size), str(cap), str(stack), temp],
                                        capture_output=True, text=True, timeout=25)
                tail = (result.stdout + result.stderr).strip().splitlines()[-8:]
                out.append(f"--- {mode} {size}px cap={cap}MiB stack={stack}MiB -> {result.returncode}")
                out.extend("    " + line[:300] for line in tail)
            except subprocess.TimeoutExpired:
                out.append(f"--- {mode} {size}px cap={cap}MiB stack={stack}MiB -> timeout")
    return "\n".join(out)


if __name__ == "__main__":
    print(main())
