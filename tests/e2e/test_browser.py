"""End-to-end: the app served by `streamlit run`, driven in Chromium by Playwright.

    .venv/bin/playwright install chromium
    .venv/bin/pytest -m e2e
"""
import socket
import subprocess
import sys
import time
import urllib.request
from xml.etree import ElementTree as ET

import pytest

from conftest import ROOT, line_art, logo, png_bytes

pytestmark = pytest.mark.e2e


@pytest.fixture(scope="module")
def server():
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    process = subprocess.Popen(
        [sys.executable, "-m", "streamlit", "run", "app.py", "--server.headless", "true",
         "--server.address", "127.0.0.1", "--server.port", str(port), "--browser.gatherUsageStats", "false"],
        cwd=ROOT, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    url = f"http://127.0.0.1:{port}"
    try:
        for _ in range(120):
            try:
                with urllib.request.urlopen(f"{url}/_stcore/health", timeout=1) as response:  # noqa: S310
                    if response.read() == b"ok":
                        break
            except OSError:
                time.sleep(0.5)
        else:
            pytest.fail("streamlit did not start")
        yield url
    finally:
        process.terminate()
        process.wait(10)


@pytest.fixture
def app(page, server):
    page.set_default_timeout(60_000)
    page.goto(server)
    page.get_by_text("PNG・JPEG画像を選択").wait_for()
    return page


def upload(page, tmp_path, image, name="logo.png"):
    path = tmp_path / name
    path.write_bytes(png_bytes(image) if not isinstance(image, bytes) else image)
    page.locator("input[type=file]").set_input_files(path)
    page.get_by_role("button", name="SVGに変換").wait_for()


def test_convert_download_and_compare(app, tmp_path):
    upload(app, tmp_path, logo(128))
    app.get_by_role("button", name="SVGに変換").click()
    download_button = app.get_by_role("button", name="SVGをダウンロード")
    download_button.wait_for()
    with app.expect_download() as download:
        download_button.click()
    assert download.value.suggested_filename == "logo.svg"
    root = ET.parse(download.value.path()).getroot()
    assert root.tag == "{http://www.w3.org/2000/svg}svg"
    assert (root.get("width"), root.get("height")) == ("128", "128")

    # The comparison view: the slider moves the edge between the original and the SVG.
    frame = next(f for f in app.frames if f.locator("#view").count())
    frame.locator("input[type=range]").fill("20")
    assert frame.locator("#view").evaluate("e => e.style.getPropertyValue('--x')") == "20%"
    assert frame.locator("img[alt=SVG]").evaluate("e => e.naturalWidth") > 0


def test_line_art_with_options(app, tmp_path):
    upload(app, tmp_path, line_art(128), "lines.png")
    app.get_by_text("線画", exact=True).click()
    app.get_by_text("ロゴ・図形を復元").click()
    app.get_by_role("button", name="SVGに変換").click()
    app.get_by_role("button", name="SVGをダウンロード").wait_for()
    with app.expect_download() as download:
        app.get_by_role("button", name="SVGをダウンロード").click()
    assert b"stroke-width" in download.value.path().read_bytes()


def test_help_tooltip(app, tmp_path):
    upload(app, tmp_path, logo(64))
    app.get_by_label("Help for カラーモード").hover()
    app.get_by_text("線の中心をなぞる太さ付きの線にします").wait_for()


def test_unreadable_image(app, tmp_path):
    upload(app, tmp_path, b"\x89PNG\r\n\x1a\nbroken", "broken.png")
    app.get_by_role("button", name="SVGに変換").click()
    app.get_by_text("画像を読み込めませんでした").wait_for()
