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


def comparison(before, svg):
    """Original and SVG overlaid with a slider: the original shows left of the slider."""
    import base64
    from io import BytesIO
    from PIL import Image, ImageOps
    import streamlit.components.v1 as components

    with Image.open(BytesIO(before)) as image:
        image = ImageOps.exif_transpose(image)
        image.thumbnail((1024, 1024))
        width, height = image.size
        buffer = BytesIO()
        image.save(buffer, "PNG")
    original = base64.b64encode(buffer.getvalue()).decode()
    traced = base64.b64encode(svg).decode()
    components.html(f"""
<style>
body {{ margin: 0; font-family: sans-serif; color: #808495; }}
.view {{ position: relative; width: 100%; aspect-ratio: {width} / {height}; max-height: 640px;
  background: repeating-conic-gradient(#e6e6e6 0% 25%, #fff 0% 50%) 0 0 / 16px 16px; }}
.view img {{ position: absolute; inset: 0; width: 100%; height: 100%; object-fit: contain; }}
.view .before {{ clip-path: inset(0 calc(100% - var(--x)) 0 0); }}
.view .line {{ position: absolute; top: 0; bottom: 0; left: var(--x); width: 2px; background: #ff4b4b; }}
input {{ width: 100%; margin: 8px 0 0; accent-color: #ff4b4b; }}
.labels {{ display: flex; justify-content: space-between; font-size: 14px; }}
</style>
<div class="view" id="view" style="--x: 50%">
  <img src="data:image/svg+xml;base64,{traced}" alt="SVG">
  <img class="before" src="data:image/png;base64,{original}" alt="元画像">
  <div class="line"></div>
</div>
<input type="range" min="0" max="100" value="50" aria-label="比較する位置"
  oninput="document.getElementById('view').style.setProperty('--x', this.value + '%')">
<div class="labels"><span>← 元画像</span><span>SVG →</span></div>
""", height=min(640, round(704 * height / width)) + 64)


def convert(upload, color, preset, repair, zoom, options):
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
                          temp, color, preset, repair, *options]
            result = run(command, timeout=TIMEOUT)
            # Signals 11 and 4 are the native crashes on Community Cloud; 6 is a failed allocation in VTracer.
            fallback = result.returncode in (-11, -6, -4)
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
if st.query_params.get("diagnose") == "vtracer":
    import diagnose
    st.code(diagnose.main())
    st.stop()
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
color = st.radio("カラーモード", ["カラー", "白黒", "線画"], horizontal=True,
                 help="線画は、線の中心をなぞる線（太さ付き）として書き出します。編集ソフトで線の太さを変えられます。"
                      "塗りつぶした部分は輪郭のまま残します。")
preset = st.select_slider("描き込みの細かさ", ["シンプル", "標準", "高精細"], value="標準",
                          help="淡い色の差を残したい場合は高精細を選んでください。カラーの代替変換ではシンプル16色、標準64色、高精細128色まで使用します。")
repair = st.radio("画像の修復", list(REPAIRS), horizontal=True,
                  help="ノイズ除去は圧縮ノイズや点状のゴミを減らします。ロゴ・図形を復元は色を少数の平坦な色にまとめ、"
                       "小さい画像を最大4倍に拡大してから輪郭を推定し、カラーでは直線・円・楕円・角を整え、"
                       "なめらかな色の変化はグラデーションで塗ります。写真には向きません。")
zoom = st.select_slider("PNGの倍率", [1, 2, 4], value=2, format_func=lambda value: f"{value}倍",
                        help=f"SVGを再描画したPNGの倍率です。長辺は最大{MAX_RENDER:,} pxです。")
with st.expander("詳細設定"):
    colors = st.select_slider("色数の上限", ["自動", 2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64], value="自動",
                              disabled=color != "カラー",
                              help="ロゴの色数がわかっている場合に指定すると、境目の中間色や圧縮ノイズの色が残りにくくなります。")
    transparent = st.checkbox("背景を透明にする", disabled=color == "線画",
                              help="画像の縁に最も多い色を背景とみなし、縁からつながる部分を透明にします。")
options = []
if color == "カラー" and colors != "自動":
    options.append(f"colors={colors}")
if transparent and color != "線画":
    options.append("background=transparent")
if st.button("SVGに変換", type="primary"):
    with st.spinner("画像を確認して輪郭をトレースしています…"):
        output = convert(upload, color, preset, REPAIRS[repair], zoom, options)
    if output:
        preview, svg, fallback, png = output
        if fallback:
            import shutil
            if shutil.which("potrace"):
                st.info(f"輪郭を曲線で整えました（長辺{palette_edge(preset)} pxまで）。")
            else:
                st.info(f"簡易変換で生成しました（長辺{palette_edge(preset)} pxまで）。同色の画素を水平のパスにまとめるため、曲線に段差が出る場合があります。")
        st.image(preview, caption="トレースに使用した画像（修復後）" if repair != "しない" else "トレースに使用した入力画像")
        st.caption("SVGプレビュー（スライダーで元画像と比べられます）")
        comparison(upload.getvalue(), svg)
        st.download_button(f"SVGをダウンロード（{len(svg)/1024:.1f} KiB）", svg,
                           Path(upload.name).stem + ".svg", "image/svg+xml", on_click="ignore")
        if png:
            st.download_button(f"PNGをダウンロード（{len(png)/1024:.1f} KiB）", png,
                               Path(upload.name).stem + "_traced.png", "image/png", on_click="ignore")
        else:
            st.warning("PNGの書き出しに失敗しました。SVGはダウンロードできます。")
