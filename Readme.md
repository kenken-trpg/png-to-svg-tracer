# PNG to SVG Tracer

[![CI](https://github.com/kenken-trpg/png-to-svg-tracer/actions/workflows/ci.yml/badge.svg)](https://github.com/kenken-trpg/png-to-svg-tracer/actions/workflows/ci.yml)

PNG・JPEGのロゴやイラストを、拡大表示できるSVGに変換する日本語のStreamlitアプリです。VTracerが画像の輪郭をパスに変換します。小さい画像や圧縮で荒れた画像は、色と輪郭を推定し直してから変換し、SVGを高解像度PNGに再描画して保存できます。線画は、太さを持つ線（中心線）としても書き出せます。

公開版（Streamlit Community Cloud）: https://png-to-svg-tracer-hwvhfcxrbqgg5clcusx4s4.streamlit.app/

## できること

- **カラー・白黒・線画**：色ごとの塗り、白黒の形、または線の中心をなぞる太さ付きの線として書き出します。
- **画像の修復**：JPEGのノイズを減らすほか、小さい・ぼやけたロゴを、平坦な色と整った直線・円・楕円・角、グラデーションで描き直します。
- **詳細設定**：色数の上限、背景の透明化。
- **比較とダウンロード**：スライダーで元画像と重ねて比べ、SVGと1・2・4倍のPNGを保存できます。

## ドキュメント

| 文書 | 内容 |
| --- | --- |
| [使い方マニュアル](docs/manual.md) | 設定の選び方、目的別のおすすめ設定、うまくいかないときの対処、公開版の制限 |
| [仕組み](docs/how-it-works.md) | 修復、グラデーション、輪郭の補正、線画、SVGの縮小、代替の変換 |
| [評価](docs/evaluation.md) | 精度・速さ・Community Cloudと同じ条件での測定結果 |
| [開発ガイド](docs/development.md) | ファイル構成、変換ワーカー、テスト、CI、依存関係の更新、デプロイ |
| [セキュリティ](SECURITY.md) | 脆弱性の報告方法と、アップロードされた画像の扱い |

## ローカルで起動する

Python 3.12と3.14で動作を確認しています。リポジトリをクローンしたら、そのディレクトリで次のコマンドを実行します（macOS / Linux）。

```sh
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
PNG_TRACER_PROFILE=local .venv/bin/streamlit run app.py
```

ブラウザでターミナルに表示されたURLを開きます。通常は `http://localhost:8501` です。終了するにはターミナルで Ctrl+C を押します。

ローカル設定でのVTracer変換では、「高精細」の長辺は最大2,048 px、「シンプル」「標準」は最大1,024 pxです。原画が上限より小さい場合は原寸を使用します。環境変数を省略するとCloudと同じ設定になります。代替の変換（Potrace）も使う場合は、Potraceをインストールしてください（macOSでは `brew install potrace`）。

テストの実行方法は [開発ガイド](docs/development.md#テスト) にあります。

## ライセンス

[MIT No Attribution（MIT-0）](LICENSE) です。著作権表示やこのリポジトリへの言及なしに、複製・改変・再配布・商用利用ができます。

依存ライブラリにはそれぞれのライセンスが適用されます（Streamlit・OpenCVはApache-2.0、VTracer・resvg-pyはMIT など）。代替の変換で使うPotraceはGPLです。このリポジトリには含めず、別のコマンドとして呼び出しています。
