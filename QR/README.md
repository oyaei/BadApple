# QR Bad Apple!! Generator & Live Player

Bad Apple!! の各フレーム（1フレーム = 1枚のQRコード）を、**実際にカメラで読み取り可能なQRコードのドット配列**として再生・動画化するプログラムです。

## 主な特徴

1. **1フレームにつき1枚の有効なQRコード（0 Reed-Solomonエラー）**
   - ISO/IEC 18004 準拠の QRコード（デフォルト `Version 18-L`、`89×89` モジュール、選択範囲 `V10-L`〜`V20-L`）を生成します。
   - **QArt 方式（GF(2) ガロア体上の逆行列計算）** により、テキスト終端子（`0000`）より後ろの未使用領域と誤り訂正パリティ（Reed-Solomon）の数学的自由度を使ってドット配置をシルエットへ一致させます。
   - 誤り訂正能力を一切消費しない（シンドローム = 0）ため、スマートフォンカメラや標準QRリーダーで安定して読み取れます。

2. **1行目に同期歌詞・2行目以降に点字（Unicode Braille）フレームアートを格納**
   - Byte モード（16-bit 文字数ヘッダ）＋ UTF-8 文字列 ＋ `0000` 終端子の直後に余白ビットを配置しているため、スキャナが読み取る文字列に不要なゴミは混入しません。
   - 4種類のペイロードモードを選択できます：
     - `lyrics_aa`（デフォルト）: 1行目に再生時刻同期の歌詞（`Bad Apple!! [mm:ss]` 接頭辞なし、間奏 `1:52.1`〜`2:06.0`、2:06 から2番開始）、2行目以降に **Unicode 点字文字（`U+2800`〜`U+28FF`）** によるフレームアートを格納します。1文字に `2×4 = 8` ドットを詰め込めるうえ全256文字が固定幅かつ空白トリミングされないため、プロポーショナル/日本語/英字フォントの違いを問わず高精細な絵が表示されます（`V18-L` デフォルトで `14×5` 文字 = `28×20` 画素）。
     - `lyrics`: 同期歌詞のみ（1行）
     - `url`: 該当秒数付き YouTube リンク（例: `https://youtu.be/FtutLA63Cp8?t=126`）
     - `title`: 曲タイトル＋タイムスタンプ＋フレーム番号（例: `Bad Apple!! feat. nomico [02:06.00] #3780`）

3. **8種類のQRマスク最適化**
   - 毎フレーム全8種類のQRマスク（`0..7`）について GF(2) 解を求め、Bad Apple のキャンバス領域と外周部の輝度一致度が最も高いマスクを自動選択します。

---

## ファイル構成

| ファイル | 役割 |
| --- | --- |
| [index.html](index.html), [style.css](style.css), [player.js](player.js) | ブラウザ上で `badapple.webm` をリアルタイムにQRコード化して音声付きで再生するWebプレイヤー |
| [qr_art.js](qr_art.js), [lyrics.js](lyrics.js) | ブラウザ / Node.js 向けの高速 GF(2) QArt ソルバー＆同期歌詞・点字アートプロバイダ |
| [qart_core.py](qart_core.py), [lyrics.py](lyrics.py) | Python 版 GF(2) QArt ソルバー＆同期歌詞・点字アートプロバイダ |
| [generate_bad_apple.py](generate_bad_apple.py) | `ffmpeg` 経由で全フレームを処理し、音声付き MP4 動画やプレビュー PNG を生成する CLI |
| [verify_qr.py](verify_qr.py) | `zxing-cpp` による Python / JS 両エンジンの自動デコード・カメラ耐性検証スクリプト |

---

## 使い方

### 1. ライブ Web プレイヤーで再生する（推奨）

リポジトリのルートディレクトリ（`badapple.webm` があるフォルダ）でローカルHTTPサーバーを起動し、ブラウザで開きます：

```bash
python -m http.server 8000
```

ブラウザで `http://localhost:8000/QR/` にアクセスすると、音声付きでリアルタイム再生されます。
（`0.1x` / `0.25x` のスロー再生や `←` / `→` キーでの1フレーム送りを使えば、スマホのカメラを画面に向けて簡単に読み取れます。）

> `file://` で直接 `QR/index.html` を開いた場合は、ブラウザの仕様により動画ピクセルの読み取りがブロックされるため、画面右上の「別の動画ファイルを読み込む」ボタンから `badapple.webm` を選択してください。

### 2. MP4 動画 / プレビュー画像を生成する

依存パッケージをインストールします：

```bash
pip install -r QR/requirements.txt
```

リポジトリのルートディレクトリから実行します：

```bash
# フル動画（音声付き MP4: QR/bad_apple_qr.mp4、デフォルト V18-L + lyrics_aa）を生成
python QR/generate_bad_apple.py

# プレビュー PNG のみ高速生成
python QR/generate_bad_apple.py --preview-only --preview-frames 150,1050,2700,3780

# 歌詞のみ / バージョン12 / 全幅4:3レイアウトで生成
python QR/generate_bad_apple.py --mode lyrics --version 12 --layout full --output QR/bad_apple_lyrics.mp4
```

### 3. 全フレームのQR読み取り検証を実行する

```bash
python QR/verify_qr.py
```

合成パターン（全黒・全白・市松模様・左右分割 × V10〜V20 × 4モード）、全編219秒の1fpsスイープ、ぼかし・傾き・低コントラストのカメラ模擬テスト、および Node.js 版（`qr_art.js`）とのクロスチェックを実行し、`zxing-cpp` で 100% デコードできることを検証します。
