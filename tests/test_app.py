"""The Streamlit page, run headless with AppTest: widgets, help texts, conversion and errors."""
import pytest
from streamlit.testing.v1 import AppTest

from conftest import ROOT, logo, png_bytes


@pytest.fixture
def app():
    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=120)
    at.run()
    return at


def upload(at, data, name="logo.png", mime="image/png"):
    at.file_uploader[0].upload(name, data, mime).run()
    return at


def test_waits_for_an_upload(app):
    assert not app.exception
    assert len(app.file_uploader) == 1
    assert not app.button


def test_every_control_has_help(app):
    upload(app, png_bytes(logo(64)))
    widgets = [*app.file_uploader, *app.radio, *app.select_slider, *app.checkbox, *app.button]
    assert len(widgets) == 8
    missing = [widget.label for widget in widgets if not widget.help]
    assert not missing


def test_converts_and_offers_downloads(app):
    upload(app, png_bytes(logo(96)))
    app.button[0].click().run()
    assert not app.exception and not app.error
    labels = [button.proto.label for button in app.get("download_button")]
    assert any(label.startswith("SVGをダウンロード") for label in labels)
    assert any(label.startswith("PNGをダウンロード") for label in labels)


def test_options_reach_the_worker(app):
    upload(app, png_bytes(logo(96)))
    app.radio[1].set_value("ロゴ・図形を復元")
    app.select_slider[1].set_value(4)
    app.checkbox[0].check()
    app.button[0].click().run()
    assert not app.exception and not app.error


def test_color_limit_is_only_for_color_mode(app):
    upload(app, png_bytes(logo(64)))
    app.radio[0].set_value("線画").run()
    limit = next(slider for slider in app.select_slider if slider.label == "色数の上限")
    assert limit.disabled
    assert app.checkbox[0].disabled


def test_broken_upload_shows_an_error(app):
    upload(app, b"\x89PNG\r\n\x1a\nbroken", "broken.png")
    app.button[0].click().run()
    assert not app.exception
    assert [e.value for e in app.error] == ["画像を読み込めませんでした。PNGまたはJPEG形式で保存し直してください。"]
