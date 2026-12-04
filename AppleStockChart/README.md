# Apple Stock Chart Bad Apple!! Generator

Apple社（AAPL）の日足株価データ（[chart.csv](chart.csv)）から切り出した実際のローソク足チャートのみで、**Bad Apple!!** の線画動画を生成するプログラムです。

## 特徴

- **H × W の長方形セル分割**: 画面を縦 `H` × 横 `W`（デフォルト `24 × 18`、出力 `1440×1080` で1セル `80×45px`）に分割し、各セルに実際のAAPL日足ローソク足チャートを切り取って描画します。
- **最安値〜最高値の正規化**: 各セルの縦軸は、切り取った日付範囲の最安値（`安値.min()`）から最高値（`高値.max()`）までに正確にスケーリングしています。
- **縦・横・斜めの連結線画**: 全フレームの輪郭エッジ（Canny）に対する距離場マッチングと、隣接セル（上下左右・斜め）の境界接続スコア最適化により、セルをまたいで連続した線画を構成します。
- **隅の切り取り範囲表示**: 各アクティブセルのローソク足と重なりにくい隅に、薄い文字で切り取り期間（例: `26/01/05 ~ 26/02/15`）を表示します。
- **真っ黒セルの完全非表示・グリッド表示**: セル境界が分かるように画面全体に1pxの薄いグリッド線を表示し、輪郭線が存在しない真っ黒なセルにはチャートも日付文字も一切描画しません。
- **元動画の音声をそのまま統合**: `imageio-ffmpeg` 経由で `badapple.webm` の音声トラックをMP4へ結合します。

## セットアップ

```bash
pip install -r AppleStockChart/requirements.txt
```

## 使い方

リポジトリのルートディレクトリから実行します。

```bash
# デフォルト設定でフル動画を生成（AppleStockChart/bad_apple_aapl.mp4）
python AppleStockChart/generate_bad_apple.py

# プレビュー画像のみ生成（高速確認用）
python AppleStockChart/generate_bad_apple.py --preview-only --preview-frames 0,400,1200,2400,3600

# 分割数や配色を変更して生成（日本株風: 陽線=赤 / 陰線=青）
python AppleStockChart/generate_bad_apple.py -H 30 -W 24 --color-mode jp --output AppleStockChart/bad_apple_jp.mp4
```

## 主なCLIオプション

| オプション | デフォルト | 説明 |
| --- | --- | --- |
| `--input` | `../badapple.webm` | 入力動画パス |
| `--csv` | `chart.csv` | 日足株価CSVパス（UTF-8 / Shift-JIS対応） |
| `--output` | `bad_apple_aapl.mp4` | 出力MP4パス |
| `-H`, `--rows` | `24` | 縦方向の分割数 |
| `-W`, `--cols` | `18` | 横方向の分割数 |
| `--width`, `--height` | `1440`, `1080` | 目標出力解像度 |
| `--min-days`, `--max-days` | `5`, `160` | 切り取るローソク足の日数範囲 |
| `--color-mode` | `stock` | 配色（`stock`: 緑/赤, `jp`: 赤/青, `mono`: 白/灰） |
| `--grid-border` | `44` | 画面全体のセル境界グリッド線（1px）の明るさ（`0`で非表示） |
| `--canny-low`, `--canny-high` | `45`, `130` | Cannyエッジ検出の閾値 |
| `--min-edge-pixels` | `2` | セルを描画対象とする最小エッジ画素数 |
| `--hysteresis` | `0.025` | フレーム間のちらつき抑制ボーナス |
| `--seam-weight` | `0.20` | 隣接セル境界・斜め接続の重視度 |
| `--fps` | `0` | 出力FPS（`0`で入力動画のFPSを継承） |
| `--max-frames` | `0` | 処理する最大フレーム数（`0`で全フレーム） |
| `--preview-frames` | `""` | PNG保存するフレーム番号（カンマ区切り） |
| `--preview-dir` | `<output_dir>/preview` | プレビューPNG保存先 |
| `--preview-only` | `False` | プレビューPNGのみ生成し動画エンコードをスキップ |
