# 開発ガイド

## ファイル構成

| パス | 役割 |
| --- | --- |
| `app.py` | Streamlitの画面。アップロード、設定、変換ワーカーの起動、結果の表示 |
| `tracer/worker.py` | 変換ワーカー。引数の検査、メモリ・ファイルサイズの上限、変換の流れ、VTracerの呼び出し、PNGへの描画 |
| `tracer/settings.py` | 画面とワーカーで共有する上限値・選択肢・終了コード |
| `tracer/repair.py` | 背景の透明化、ノイズ除去、「ロゴ・図形を復元」の色と輪郭の推定 |
| `tracer/palette.py` | 代替の変換（減色してPotrace、またはPotraceなしの簡易変換） |
| `tracer/gradient.py` | 線形・放射状グラデーションの検出とSVGへの書き込み |
| `tracer/vector.py` | 直線・角・円・楕円への輪郭の補正 |
| `tracer/centerline.py` | 線画の中心線と線の太さ |
| `tracer/compact.py` | SVGのパスの縮小 |
| `bench/restore_bench.py` | 修復の精度の評価（[評価](evaluation.md)） |
| `tests/` | テスト（下記） |

処理の流れは [仕組み](how-it-works.md) にあります。

## 変換ワーカー

`app.py` は変換ごとに `python -m tracer.worker` を別プロセスで起動します。ネイティブライブラリ（VTracer・OpenCV・Potrace）が異常終了しても画面のプロセスは止まらず、メモリの上限もワーカーだけにかかります。

```sh
python -m tracer.worker DIR COLOR PRESET REPAIR [palette] [colors=N] [background=transparent]
python -m tracer.worker DIR render ZOOM
```

- `DIR` には `input.png` を置きます。ワーカーは `preview.png`・`output.svg`（`render` では `output.png`）を書き出します。
- `COLOR` は `カラー`・`白黒`・`線画`、`PRESET` は `シンプル`・`標準`・`高精細`、`REPAIR` は `off`・`denoise`・`restore` です。
- `palette` は代替の変換、`colors=` は `auto` か `tracer/settings.py` の `COLOR_LIMITS` の値、`ZOOM` は1・2・4です。これ以外の値は処理せずに終了コード5で終了します。

| 終了コード | 意味 |
| ---: | --- |
| 0 | 成功 |
| 2 | 入力が10 MiBまたは1,600万画素を超える |
| 3 | PNG・JPEGとして読み込めない |
| 4 | SVGが4 MiBの出力上限に達した |
| 5 | 引数が正しくない |
| 負の値 | シグナルで停止（-11・-6・-4のときは代替の変換を試します） |

## ローカルでの起動

[README](../Readme.md#ローカルで起動する) の手順で起動します。環境変数 `PNG_TRACER_PROFILE=local` を付けると、「高精細」で長辺2,048 pxまでトレースします。省略すると公開版と同じ設定になります。

## テスト

```sh
.venv/bin/python -m pip install -r requirements-dev.txt
.venv/bin/pytest                       # 単体テスト・ワーカー・画面（AppTest）
.venv/bin/playwright install chromium  # 初回のみ
.venv/bin/pytest -m e2e                # ブラウザでのE2Eテスト
.venv/bin/ruff check .                 # lint（セキュリティの検査を含む）
```

| ファイル | 内容 |
| --- | --- |
| `tests/test_geometry.py` | パスの縮小、円・楕円・直線の当てはめ、中心線、グラデーションの単体テスト |
| `tests/test_worker.py` | ワーカーを画面と同じ方法で起動し、引数の検査、終了コード、各モードのSVG（元画像との一致、色数、透明、線の太さ、グラデーション）を確かめます |
| `tests/test_app.py` | StreamlitのAppTestで画面を動かし、すべての項目の説明（ツールチップ）、変換、ダウンロード、エラー表示を確かめます |
| `tests/e2e/test_browser.py` | `streamlit run` で起動したアプリをPlaywright（Chromium）で操作し、アップロード、変換、SVGのダウンロード、比較スライダー、ツールチップ、エラー表示を確かめます |

Potraceのない環境では、代替の変換のテストは省略します。Linuxではワーカーのメモリ上限がかかるため、Community Cloudに近い条件で確かめられます。

## CI

`.github/workflows/ci.yml` が、`main` へのpushとプルリクエストで次のジョブを実行します。

| ジョブ | 内容 |
| --- | --- |
| lint | ruff（pycodestyle・pyflakes・bugbear・bandit・pyupgrade） |
| test | Python 3.12と3.14（公開版と同じ）で `pytest`。Potraceを入れて代替の変換も試します |
| e2e | Python 3.14で `pytest -m e2e`。失敗したときはPlaywrightのトレースを成果物として保存します |
| audit | `pip-audit` で `requirements.txt` の既知の脆弱性を調べます |

ワークフローは読み取り専用の権限で実行し、Actionsはコミットのハッシュで固定しています。

## 依存関係の更新

`.github/dependabot.yml` により、Dependabotが毎週月曜に `requirements*.txt` とGitHub Actionsの更新をプルリクエストにします。テスト用の道具はまとめて1件にします。VTracerのようなネイティブライブラリはPythonのバージョンによって異常終了することがあるため、CIのテストが通ってからマージしてください。

## Community Cloudへのデプロイ

GitHubリポジトリのブランチに `main`、エントリーポイントに `app.py` を指定します。`requirements.txt` と `packages.txt`（Potrace）はリポジトリ直下に置きます。修復にはOpenCV（`opencv-python-headless`）、PNGの再描画にはresvg（`resvg-py`）を使用します。どちらもシステムライブラリを必要としません。変換処理では標準ライブラリの `resource` を使用するため、実行環境はLinuxまたはmacOSを使用してください。

2026年11月時点の公開版はPython 3.14で動作しています。この環境ではVTracer 0.6.15をキーワード引数で呼ぶとセグメンテーション違反（シグナル11）で停止しました。`tracer/worker.py` は位置引数で呼び出すため、Python 3.12・3.14のどちらでも同じSVGを出力します。

### メモリの上限

変換ワーカーの仮想メモリ上限は448 MiBです。「ノイズ除去」「ロゴ・図形を復元」「線画」ではOpenCVを読み込むため、「背景を透明にする」ではVTracerがメモリ不足で停止したため、640 MiBにしています。この上限の下ではNumPyの行列計算（BLAS・LAPACK）とOpenCVの楕円当てはめがメモリを確保できずに停止したため、`tracer/vector.py` と `tracer/gradient.py` の小さな行列計算は自前で計算しています。OpenCVは読み込み時に約380 MiBのアドレス空間を確保しますが、実際に使うメモリは少量です。Dockerのpython:3.12-slim（1 CPU・690 MiB）で1,024 pxのJPEGを「ロゴ・図形を復元」で変換したところ、Linux arm64で確保したアドレス空間は最大486 MiB、実使用メモリは最大140 MiBでした。4倍（4,096 px）のPNG書き出しの実使用メモリは最大148 MiBです。

### 停止したとき

小さいロゴでも「変換処理が停止しました」と表示される場合は、表示された終了コードと、管理者画面の **Manage app → Cloud logs** の同じ時刻のエラーを確認してください。
