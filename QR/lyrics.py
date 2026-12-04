"""Synchronized meaningful payloads (lyrics, narrow ASCII art, URLs, titles) for Bad Apple!! QR frames."""

from __future__ import annotations

import numpy as np
from PIL import Image

# Verified 138 BPM / 8-bar (13.913s) timeline for badapple.webm (219.1s).
# Interlude runs 1:52.1 - 2:06.0; vocals resume at 2:06.0 (126.0s).
# Every entry is <= 46 UTF-8 bytes so it fits cleanly on line 1 with ASCII art below.
LYRICS_TIMELINE: list[tuple[float, str]] = [
    (0.0, "[ Bad Apple!! feat. nomico ]"),
    (14.7, "[ Original PV: nicovideo.jp/watch/sm8628149 ]"),
    (28.6, "流れてく 時の中ででも"),
    (32.1, "気だるさが ほらグルグル廻って"),
    (35.6, "私から 離れる心も"),
    (39.0, "見えないわ そう知らない？"),
    (42.5, "自分から 動くこともなく"),
    (46.0, "時の隙間に 流され続けて"),
    (49.5, "知らないわ 周りのことなど"),
    (53.0, "私は私 それだけ"),
    (56.4, "夢見てる？ 何も見てない？"),
    (59.9, "語るも無駄な 自分の言葉"),
    (63.4, "悲しむなんて 疲れるだけよ"),
    (66.9, "何も感じず 過ごせばいいの"),
    (70.3, "戸惑う言葉 与えられても"),
    (73.8, "自分の心 ただ上の空"),
    (77.3, "もし私から 動くのならば"),
    (80.8, "すべて変えるのなら 黒にする"),
    (84.3, "こんな自分に 未来はあるの？"),
    (87.7, "こんな世界に 私はいるの？"),
    (91.2, "今切ないの？ 今悲しいの？"),
    (94.7, "自分の事も 解からないまま"),
    (98.2, "歩むことさえ 疲れるだけよ"),
    (101.6, "人のことなど 知りもしないわ"),
    (105.1, "こんな私も 変われるのなら"),
    (108.6, "もし変われるのなら 白になる？"),
    (112.1, "[ ♪ ♪ ♪ ]"),
    (126.0, "流れてく 時の中ででも"),
    (129.5, "気だるさが ほらグルグル廻って"),
    (132.9, "私から 離れる心も"),
    (136.4, "見えないわ そう知らない？"),
    (139.9, "自分から 動くこともなく"),
    (143.4, "時の隙間に 流され続けて"),
    (146.9, "知らないわ 周りのことなど"),
    (150.3, "私は私 それだけ"),
    (153.8, "夢見てる？ なにも見てない？"),
    (157.3, "語るも無駄な 自分の言葉"),
    (160.8, "悲しむなんて 疲れるだけよ"),
    (164.3, "何も感じず 過ごせばいいの"),
    (167.7, "戸惑う言葉 与えられても"),
    (171.2, "自分の心 ただ上の空"),
    (174.7, "もし私から 動くのならば"),
    (178.2, "すべて変えるのなら 黒にする"),
    (181.6, "動くのならば 動くのならば"),
    (185.1, "すべて壊すわ すべて壊すわ"),
    (188.6, "悲しむならば 悲しむならば"),
    (192.1, "私の心 白く変われる？"),
    (195.6, "貴方のことも 私のことも"),
    (199.0, "全てのことも まだ知らないの"),
    (202.5, "重い目蓋を 開けたのならば"),
    (206.0, "すべて壊すのなら 黒になれ！"),
    (209.5, "[ Bad Apple!! feat. nomico ]"),
]

BAD_APPLE_VIDEO_URL = "https://youtu.be/FtutLA63Cp8"
MAX_LYRIC_BYTES = 46

# Unicode Braille dot bit layout (2 cols x 4 rows per character, U+2800..U+28FF)
_BRAILLE_DOT_BITS: tuple[tuple[int, int], ...] = (
    (0x01, 0x08),
    (0x02, 0x10),
    (0x04, 0x20),
    (0x40, 0x80),
)


def braille_size_for_version(version: int) -> tuple[int, int]:
    """Return smartphone-friendly Braille art (char_cols, char_rows) -> (2*cols x 4*rows px)."""
    if version <= 11:
        return (8, 3)
    if version <= 13:
        return (10, 4)
    if version <= 15:
        return (12, 4)
    if version <= 17:
        return (12, 5)
    if version <= 19:
        return (14, 5)
    return (16, 6)


def frame_to_braille_art(
    gray_frame: np.ndarray,
    char_cols: int = 14,
    char_rows: int = 5,
    threshold: int = 128,
    invert: bool = False,
) -> str:
    """Render a grayscale frame as font-independent Unicode Braille art (2x4 pixels/char)."""
    pw, ph = char_cols * 2, char_rows * 4
    img = Image.fromarray(gray_frame, mode="L").resize((pw, ph), Image.Resampling.BOX)
    arr = np.asarray(img, dtype=np.uint8)
    dark = (arr >= threshold) if invert else (arr < threshold)
    lines: list[str] = []
    for cr in range(char_rows):
        row_chars: list[str] = []
        r_base = cr * 4
        for cc in range(char_cols):
            c_base = cc * 2
            code = 0x2800
            for dr in range(4):
                for dc in range(2):
                    if dark[r_base + dr, c_base + dc]:
                        code |= _BRAILLE_DOT_BITS[dr][dc]
            row_chars.append(chr(code))
        lines.append("".join(row_chars))
    return "\n".join(lines)


def _format_mmss_cc(time_sec: float) -> str:
    total_cs = max(0, int(round(time_sec * 100)))
    cs = total_cs % 100
    total_s = total_cs // 100
    return f"{total_s // 60:02d}:{total_s % 60:02d}.{cs:02d}"


def lookup_lyric(time_sec: float) -> str:
    """Return the synchronized lyric or section label for time_sec."""
    selected = LYRICS_TIMELINE[0][1]
    for ts, text in LYRICS_TIMELINE:
        if time_sec >= ts:
            selected = text
        else:
            break
    return selected


def get_payload(
    frame_idx: int,
    time_sec: float,
    mode: str = "lyrics_aa",
    ascii_art: str = "",
) -> str:
    """Return a clean, meaningful Bad Apple string for the given frame and timestamp."""
    if mode in ("lyrics", "lyrics_aa"):
        lyric = lookup_lyric(time_sec)
        if len(lyric.encode("utf-8")) > MAX_LYRIC_BYTES:
            raise ValueError(
                f"Lyric exceeds {MAX_LYRIC_BYTES} UTF-8 bytes: "
                f"{len(lyric.encode('utf-8'))} ({lyric!r})"
            )
        if mode == "lyrics_aa" and ascii_art:
            return f"{lyric}\n{ascii_art}"
        return lyric
    if mode == "url":
        t = max(0, int(time_sec))
        return f"{BAD_APPLE_VIDEO_URL}?t={t}"
    if mode == "title":
        ts_cc = _format_mmss_cc(time_sec)
        return f"Bad Apple!! feat. nomico [{ts_cc}] #{frame_idx:04d}"
    raise ValueError(f"Unsupported payload mode: {mode!r}")


def max_prefix_bytes_for_mode(mode: str, version: int = 18) -> int:
    """Return exact reserved prefix bytes >= (max UTF-8 length + 3 header/term bytes)."""
    if mode == "lyrics_aa":
        char_cols, char_rows = braille_size_for_version(version)
        braille_bytes = char_cols * 3 * char_rows + (char_rows - 1)
        return MAX_LYRIC_BYTES + 1 + braille_bytes + 3
    if mode == "lyrics":
        return MAX_LYRIC_BYTES + 3
    if mode == "url":
        return 39
    if mode == "title":
        return 55
    raise ValueError(f"Unsupported payload mode: {mode!r}")


if __name__ == "__main__":
    for i, (ts, _) in enumerate(LYRICS_TIMELINE):
        s = get_payload(i, ts, "lyrics")
        b = len(s.encode("utf-8"))
        assert b <= MAX_LYRIC_BYTES, (ts, b, s)
    print(
        f"All {len(LYRICS_TIMELINE)} lyric entries verified (<= {MAX_LYRIC_BYTES} UTF-8 bytes)."
    )
