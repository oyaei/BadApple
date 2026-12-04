# PinsOnGoogleMaps

PC Web版 Google マップの検索結果ピンの分布を使って **Bad Apple!!** のMVを再現する自動探索・撮影・動画生成スクリプト群です。

## 仕組み（4ステージ・ハイブリッド方式）

1. **`prepare-frames`**: `badapple.webm` を指定 FPS（デフォルト `10fps`）で `32x24` グリッドに抽出し、白領域（`--polarity white`、デフォルト）または黒領域（`--polarity black`）をターゲット化。完全一致／ほぼ同一フレームをグローバル重複排除します。
2. **`fetch-osm` + `search`**: Geofabrik の OpenStreetMap (`.osm.pbf`) から 33 種類の日本語検索クエリ（コンビニ、神社、公園、学校、駅、郵便局など）に対応する POI 座標（Node + Way 重心）を抽出し、GPU (CUDA) によるマルチスケール・スライディングウィンドウ探索で各フレームに最も一致する `(地域, ズーム, 検索クエリ)` の Top-K 候補を求めます。
3. **`capture`**: Playwright 経由で実 Chrome を開き、PC Web 版 Google マップの検索ボックス UI にクエリを直接入力して検索を実行し、左検索バー＆検索結果サイドバー（幅 `488px`）と右側の 4:3 マップ領域（`960x720`）を含む `1448x720` 画面全体を撮影します（`--collapse-sidebar` でサイドパネルを閉じた `960x720` 表示にも切替可）。右側マップ領域内の赤いピン分布を自動検出し、一致度が低い場合は Top-K の次候補へ自動フォールバックします（全フレーム中断・再開対応、CAPTCHA 検出時は手動解除待ちで安全に一時停止）。
4. **`render`**: 撮影した全フレームをタイムライン順に並べ、`ffmpeg` で元動画の音声付き MP4 動画（および比較用の `--side-by-side` 動画）へ結合します。

## セットアップ

```powershell
cd e:\Development\source\repos\web\BadApple\PinsOnGoogleMaps
python -m pip install -r requirements.txt
```

※ Windows 環境で Anaconda + PyTorch を使用する場合の OpenMP 重複エラー対策（`KMP_DUPLICATE_LIB_OK=TRUE`）はスクリプト内で自動設定されます。

## クイックテスト（関東データ・数秒の切り出し）

まずは軽量な関東データ（約 528 MB）と 3 秒区間（`--start-sec 44 --duration 3`）で動作確認できます。

```powershell
# 1. フレーム抽出〜探索〜オフラインプレビュー生成（数秒〜数十秒）
python main.py prepare-frames --fps 5 --start-sec 44 --duration 3 --work-dir work_test
python main.py fetch-osm --region kanto
python main.py search --region kanto --work-dir work_test
python main.py preview --region kanto --work-dir work_test

# 2. 実Googleマップ撮影と動画化
python main.py capture --work-dir work_test
python main.py render --work-dir work_test --side-by-side
```

## 本番実行（日本全国・デフォルト 10fps）

```powershell
# 一括実行（全ステージ順次実行）
python main.py all

# または段階実行（撮影が長時間になるため推奨）
python main.py prepare-frames --fps 10
python main.py fetch-osm --region japan
python main.py search --region japan
python main.py preview --region japan --side-by-side
python main.py capture
python main.py render --side-by-side
```

### 中断・再開（レジューム）

`capture` は 1 フレーム撮影ごとに `work/capture_manifest.json` へ保存します。`Ctrl+C` や `--limit 200` で中断しても、再度 `python main.py capture` を実行すれば未撮影フレームから自動再開します。

## 主なオプション

- `--region`: `japan`（デフォルト・約 2.6GB）/ `kanto` / `kansai` / `chubu` / `kyushu` / `hokkaido`
- `--pbf <path>`: 任意の `.osm.pbf` ファイルを指定
- `--fps <float>`: フレームレート（デフォルト `10`）
- `--polarity white|black`: ピンを白部分に配置するか黒部分に配置するか（デフォルト `white`）
- `--zooms 11,12,13,14,15`: 探索するズームレベル
- `--max-retries <int>`: 実画面検証不一致時に試す Top-K 候補数（デフォルト `3`）
- `--delay <float>`: 撮影間の待機秒数（デフォルト `1.2`）
- `--collapse-sidebar`: 撮影時に左側の検索バー＆結果パネルを閉じてマップ全面（`960x720`）にする
- `--side-by-side`: 元動画と Google マップ版を左右に並べた比較動画を出力
