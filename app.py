import logging
from pathlib import Path
from subprocess import TimeoutExpired, run
from time import monotonic
import sys
from tempfile import TemporaryDirectory
from threading import BoundedSemaphore

import streamlit as st

from limits import MAX_OUTPUT, MAX_RENDER, MAX_UPLOAD, TIMEOUT, palette_edge, trace_edge


@st.cache_resource
def conversion_slot():
    return BoundedSemaphore(1)


REPAIRS = {"しない": "off", "ノイズ除去": "denoise", "ロゴ・図形を復元": "restore"}


def render_png(directory, zoom):
    """Rasterize the finished SVG; the SVG is still offered if this native step fails."""
    command = [sys.executable, str(Path(__file__).resolve().with_name("trace.py")), str(directory), "render", str(zoom)]
    try:
        result = run(command, timeout=TIMEOUT)
    except TimeoutExpired:
        return None
    if result.returncode:
        logging.warning("PNG render worker exit code: %s", result.returncode)
        return None
    return (directory / "output.png").read_bytes()


def convert(upload, color, preset, repair, zoom):
    slot = conversion_slot()
    if not slot.acquire(blocking=False):
        st.warning("別の画像を変換中です。少し待ってから再度お試しください。")
        return
    try:
        with TemporaryDirectory() as temp:
            directory = Path(temp)
            (directory / "input.png").write_bytes(upload.getbuffer())
            started = monotonic()
            command = [sys.executable, str(Path(__file__).resolve().with_name("trace.py")),
                          temp, color, preset, repair]
            result = run(command, timeout=TIMEOUT)
            fallback = result.returncode in (-11, -4)
            if fallback:
                logging.warning("Native conversion exited with %s; retrying palette conversion", result.returncode)
                (directory / "input.png").write_bytes(upload.getbuffer())
                result = run(command + ["palette"], timeout=max(0, TIMEOUT - (monotonic() - started)))
            errors = {
                2: "入力は10 MiB・1,600万画素以下にしてください。",
                3: "画像を読み込めませんでした。PNGまたはJPEG形式で保存し直してください。",
                4: "SVGが4 MiBの出力上限に達しました。シンプル設定か小さい画像をお試しください。",
            }
            if result.returncode:
                logging.warning("Conversion worker exit code: %s", result.returncode)
                st.error(errors.get(result.returncode, f"変換処理が停止しました（終了コード {result.returncode}）。管理者はCloud logsをご確認ください。"))
                return
            svg = directory / "output.svg"
            if svg.stat().st_size >= MAX_OUTPUT:
                st.error(errors[4])
                return
            return (directory / "preview.png").read_bytes(), svg.read_bytes(), fallback, render_png(directory, zoom)
    except TimeoutExpired:
        st.warning("30秒で処理を停止しました。長辺512 px以下でお試しください。")
    finally:
        slot.release()


st.set_page_config(page_title="PNG → SVG")
st.title("PNG → SVG")
st.write("ロゴやイラストの輪郭をトレースし、拡大できるSVGに変換します。"
         "小さい画像や圧縮で荒れた画像は、輪郭を整えたSVGと高解像度PNGとして修復できます。")
st.markdown("[ソースコード（GitHub）](https://github.com/kenken-trpg/png-to-svg-tracer)")
if trace_edge("高精細") == 2048:
    st.caption("ローカル変換では、高精細は長辺2,048 px、シンプル・標準は1,024 pxまでトレースします。")
else:
    st.caption("Community Cloudでは、まず少色のロゴで長辺256〜512 px・標準をお試しください。長辺1,024 pxを超える入力は縮小します。")
upload = st.file_uploader("PNG・JPEG画像を選択（10 MiB以下）", type=["png", "jpg", "jpeg"])
if upload is None:
    st.stop()
if upload.size > MAX_UPLOAD:
    st.error("10 MiB以下の画像を選んでください。")
    st.stop()
color = st.radio("カラーモード", ["カラー", "白黒"], horizontal=True)
preset = st.select_slider("描き込みの細かさ", ["シンプル", "標準", "高精細"], value="標準",
                          help="淡い色の差を残したい場合は高精細を選んでください。カラーの代替変換ではシンプル16色、標準64色、高精細128色まで使用します。")
repair = st.radio("画像の修復", list(REPAIRS), horizontal=True,
                  help="ノイズ除去は圧縮ノイズや点状のゴミを減らします。ロゴ・図形を復元は色を少数の平坦な色にまとめ、"
                       "小さい画像を最大4倍に拡大してから輪郭を推定し、カラーでは直線・円・角を整えます。グラデーションや写真には向きません。")
zoom = st.select_slider("PNGの倍率", [1, 2, 4], value=2, format_func=lambda value: f"{value}倍",
                        help=f"SVGを再描画したPNGの倍率です。長辺は最大{MAX_RENDER:,} pxです。")
if st.button("SVGに変換", type="primary"):
    with st.spinner("画像を確認して輪郭をトレースしています…"):
        output = convert(upload, color, preset, REPAIRS[repair], zoom)
    if output:
        preview, svg, fallback, png = output
        if fallback:
            import shutil
            if shutil.which("potrace"):
                st.info(f"輪郭を曲線で整えました（長辺{palette_edge(preset)} pxまで）。")
            else:
                st.info(f"簡易変換で生成しました（長辺{palette_edge(preset)} pxまで）。同色の画素を水平のパスにまとめるため、曲線に段差が出る場合があります。")
        st.image(preview, caption="トレースに使用した画像（修復後）" if repair != "しない" else "トレースに使用した入力画像")
        st.image(svg.decode("utf-8"), caption="SVGプレビュー")
        st.download_button(f"SVGをダウンロード（{len(svg)/1024:.1f} KiB）", svg,
                           Path(upload.name).stem + ".svg", "image/svg+xml", on_click="ignore")
        if png:
            st.download_button(f"PNGをダウンロード（{len(png)/1024:.1f} KiB）", png,
                               Path(upload.name).stem + "_traced.png", "image/png", on_click="ignore")
        else:
            st.warning("PNGの書き出しに失敗しました。SVGはダウンロードできます。")
