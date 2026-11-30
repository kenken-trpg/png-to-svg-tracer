import logging
from pathlib import Path
from subprocess import TimeoutExpired, run
from time import monotonic
import sys
from tempfile import TemporaryDirectory
from threading import BoundedSemaphore

import streamlit as st

from tracer.settings import (
    BAD_ARGUMENTS, COLOR_LIMITS, COLOR_MODES, MAX_OUTPUT, MAX_RENDER, MAX_UPLOAD, OUTPUT_LIMIT, PRESETS, REPAIRS,
    TIMEOUT, TOO_LARGE, UNREADABLE, ZOOMS, palette_edge, trace_edge,
)

ROOT = Path(__file__).resolve().parent
MANUAL = "https://github.com/kenken-trpg/png-to-svg-tracer/blob/main/docs/manual.md"


@st.cache_resource
def conversion_slot():
    return BoundedSemaphore(1)


REPAIR_LABELS = dict(zip(("しない", "ノイズ除去", "ロゴ・図形を復元"), REPAIRS, strict=True))
ERRORS = {
    TOO_LARGE: "入力は10 MiB・1,600万画素以下にしてください。",
    UNREADABLE: "画像を読み込めませんでした。PNGまたはJPEG形式で保存し直してください。",
    OUTPUT_LIMIT: "SVGが4 MiBの出力上限に達しました。シンプル設定か小さい画像をお試しください。",
    BAD_ARGUMENTS: "設定の値が正しくありません。ページを再読み込みしてからお試しください。",
}


def worker(*arguments, timeout):
    """Run the conversion worker in its own process, where it caps its memory and output size."""
    return run([sys.executable, "-m", "tracer.worker", *map(str, arguments)], cwd=ROOT, timeout=timeout)  # noqa: S603


def render_png(directory, zoom):
    """Rasterize the finished SVG; the SVG is still offered if this native step fails."""
    try:
        result = worker(directory, "render", zoom, timeout=TIMEOUT)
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
            arguments = [directory, color, preset, repair, *options]
            result = worker(*arguments, timeout=TIMEOUT)
            # Signals 11 and 4 are the native crashes on Community Cloud; 6 is a failed allocation in VTracer.
            fallback = result.returncode in (-11, -6, -4)
            if fallback:
                logging.warning("Native conversion exited with %s; retrying palette conversion", result.returncode)
                (directory / "input.png").write_bytes(upload.getbuffer())
                result = worker(*arguments, "palette", timeout=max(0, TIMEOUT - (monotonic() - started)))
            if result.returncode:
                logging.warning("Conversion worker exit code: %s", result.returncode)
                st.error(ERRORS.get(result.returncode, f"変換処理が停止しました（終了コード {result.returncode}）。"
                                                       "管理者はCloud logsをご確認ください。"))
                return
            svg = directory / "output.svg"
            if svg.stat().st_size >= MAX_OUTPUT:
                st.error(ERRORS[OUTPUT_LIMIT])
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
st.markdown(f"[使い方（マニュアル）]({MANUAL})・[ソースコード（GitHub）](https://github.com/kenken-trpg/png-to-svg-tracer)")
if trace_edge("高精細") == 2048:
    st.caption("ローカル変換では、高精細は長辺2,048 px、シンプル・標準は1,024 pxまでトレースします。")
else:
    st.caption("Community Cloudでは、まず少色のロゴで長辺256〜512 px・標準をお試しください。"
               "長辺1,024 pxを超える入力は縮小します。")
upload = st.file_uploader("PNG・JPEG画像を選択（10 MiB以下）", type=["png", "jpg", "jpeg"],
                          help="ロゴ・アイコン・イラスト・線画に向いています。透明部分を含むPNGも使えます。"
                               "画像はこの変換のためだけに一時的に保存し、変換後に削除します。")
if upload is None:
    st.stop()
if upload.size > MAX_UPLOAD:
    st.error("10 MiB以下の画像を選んでください。")
    st.stop()
color = st.radio("カラーモード", COLOR_MODES, horizontal=True,
                 help="**カラー**：色ごとの塗りの形にします。\n\n"
                      "**白黒**：透明部分を白として二値化し、黒い部分を形にします。\n\n"
                      "**線画**：線の中心をなぞる太さ付きの線にします。編集ソフトで線の太さを変えられます。"
                      "塗りつぶした部分は輪郭のまま残します。")
preset = st.select_slider("描き込みの細かさ", PRESETS, value="標準",
                          help="**シンプル**：小さな点や近い色をまとめます。SVGが小さく、編集しやすくなります。\n\n"
                               "**標準**：多くのロゴ・イラスト向けです。\n\n"
                               "**高精細**：細部と淡い色の差を残します。SVGは大きくなります。")
repair = st.radio("画像の修復", list(REPAIR_LABELS), horizontal=True,
                  help="**しない**：入力をそのままトレースします。きれいな画像向けです。\n\n"
                       "**ノイズ除去**：JPEGの圧縮ノイズや点状のゴミを減らします。\n\n"
                       "**ロゴ・図形を復元**：色を少数の平坦な色にまとめ、小さい画像は最大4倍に拡大してから輪郭を推定します。"
                       "カラーでは直線・円・楕円・角を整え、なめらかな色の変化はグラデーションで塗ります。写真には向きません。")
zoom = st.select_slider("PNGの倍率", ZOOMS, value=2, format_func=lambda value: f"{value}倍",
                        help="SVGと一緒に書き出すPNGの倍率です（元画像の寸法に対して）。"
                             f"長辺は最大{MAX_RENDER:,} pxです。")
with st.expander("詳細設定"):
    colors = st.select_slider("色数の上限", ["自動", *COLOR_LIMITS], value="自動", disabled=color != "カラー",
                              help="ロゴの色数がわかっている場合に指定すると、境目の中間色や圧縮ノイズの色が残りにくくなります。"
                                   "背景色も1色に数えます。カラーモードでだけ指定できます。")
    transparent = st.checkbox("背景を透明にする", disabled=color == "線画",
                              help="画像の縁に最も多い色を背景とみなし、縁からつながる部分を透明にします。"
                                   "図形に囲まれた背景色の部分は残ります。線画モードでは使えません。")
options = []
if color == "カラー" and colors != "自動":
    options.append(f"colors={colors}")
if transparent and color != "線画":
    options.append("background=transparent")
if st.button("SVGに変換", type="primary",
             help="変換には数秒から最大30秒かかります。設定を変えたら、もう一度押してください。"):
    with st.spinner("画像を確認して輪郭をトレースしています…"):
        output = convert(upload, color, preset, REPAIR_LABELS[repair], zoom, options)
    if output:
        preview, svg, fallback, png = output
        if fallback:
            import shutil
            if shutil.which("potrace"):
                st.info(f"代替の方法（Potrace）で輪郭を曲線にしました（長辺{palette_edge(preset)} pxまで）。")
            else:
                st.info(f"簡易変換で生成しました（長辺{palette_edge(preset)} pxまで）。"
                        "同色の画素を水平のパスにまとめるため、曲線に段差が出る場合があります。")
        repaired = repair != "しない"
        st.image(preview, caption="トレースに使用した画像（修復後）" if repaired else "トレースに使用した入力画像")
        st.caption("SVGプレビュー（スライダーで元画像と比べられます）")
        comparison(upload.getvalue(), svg)
        st.download_button(f"SVGをダウンロード（{len(svg) / 1024:.1f} KiB）", svg,
                           Path(upload.name).stem + ".svg", "image/svg+xml", on_click="ignore",
                           help="Inkscape・Illustrator・Figmaなどで開いて編集できます。")
        if png:
            st.download_button(f"PNGをダウンロード（{len(png) / 1024:.1f} KiB）", png,
                               Path(upload.name).stem + "_traced.png", "image/png", on_click="ignore",
                               help=f"SVGを{zoom}倍で描画したPNGです。")
        else:
            st.warning("PNGの書き出しに失敗しました。SVGはダウンロードできます。")
