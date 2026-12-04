(function (root) {
  "use strict";

  // Verified 138 BPM / 8-bar (13.913s) timeline for badapple.webm (219.1s).
  // Interlude runs 1:52.1 - 2:06.0; vocals resume at 2:06.0 (126.0s).
  const LYRICS_TIMELINE = [
    [0.0, "[ Bad Apple!! feat. nomico ]"],
    [14.7, "[ Original PV: nicovideo.jp/watch/sm8628149 ]"],
    [28.6, "流れてく 時の中ででも"],
    [32.1, "気だるさが ほらグルグル廻って"],
    [35.6, "私から 離れる心も"],
    [39.0, "見えないわ そう知らない？"],
    [42.5, "自分から 動くこともなく"],
    [46.0, "時の隙間に 流され続けて"],
    [49.5, "知らないわ 周りのことなど"],
    [53.0, "私は私 それだけ"],
    [56.4, "夢見てる？ 何も見てない？"],
    [59.9, "語るも無駄な 自分の言葉"],
    [63.4, "悲しむなんて 疲れるだけよ"],
    [66.9, "何も感じず 過ごせばいいの"],
    [70.3, "戸惑う言葉 与えられても"],
    [73.8, "自分の心 ただ上の空"],
    [77.3, "もし私から 動くのならば"],
    [80.8, "すべて変えるのなら 黒にする"],
    [84.3, "こんな自分に 未来はあるの？"],
    [87.7, "こんな世界に 私はいるの？"],
    [91.2, "今切ないの？ 今悲しいの？"],
    [94.7, "自分の事も 解からないまま"],
    [98.2, "歩むことさえ 疲れるだけよ"],
    [101.6, "人のことなど 知りもしないわ"],
    [105.1, "こんな私も 変われるのなら"],
    [108.6, "もし変われるのなら 白になる？"],
    [112.1, "[ ♪ ♪ ♪ ]"],
    [126.0, "流れてく 時の中ででも"],
    [129.5, "気だるさが ほらグルグル廻って"],
    [132.9, "私から 離れる心も"],
    [136.4, "見えないわ そう知らない？"],
    [139.9, "自分から 動くこともなく"],
    [143.4, "時の隙間に 流され続けて"],
    [146.9, "知らないわ 周りのことなど"],
    [150.3, "私は私 それだけ"],
    [153.8, "夢見てる？ なにも見てない？"],
    [157.3, "語るも無駄な 自分の言葉"],
    [160.8, "悲しむなんて 疲れるだけよ"],
    [164.3, "何も感じず 過ごせばいいの"],
    [167.7, "戸惑う言葉 与えられても"],
    [171.2, "自分の心 ただ上の空"],
    [174.7, "もし私から 動くのならば"],
    [178.2, "すべて変えるのなら 黒にする"],
    [181.6, "動くのならば 動くのならば"],
    [185.1, "すべて壊すわ すべて壊すわ"],
    [188.6, "悲しむならば 悲しむならば"],
    [192.1, "私の心 白く変われる？"],
    [195.6, "貴方のことも 私のことも"],
    [199.0, "全てのことも まだ知らないの"],
    [202.5, "重い目蓋を 開けたのならば"],
    [206.0, "すべて壊すのなら 黒になれ！"],
    [209.5, "[ Bad Apple!! feat. nomico ]"],
  ];

  const BAD_APPLE_VIDEO_URL = "https://youtu.be/FtutLA63Cp8";
  const MAX_LYRIC_BYTES = 46;
  const BRAILLE_DOT_BITS = [
    [0x01, 0x08],
    [0x02, 0x10],
    [0x04, 0x20],
    [0x40, 0x80],
  ];
  const textEncoder = new TextEncoder();

  function brailleSizeForVersion(version) {
    if (version <= 11) return [8, 3];
    if (version <= 13) return [10, 4];
    if (version <= 15) return [12, 4];
    if (version <= 17) return [12, 5];
    if (version <= 19) return [14, 5];
    return [16, 6];
  }

  function brailleArtFromRgba(rgba, charCols, charRows, threshold = 128, invert = false) {
    const pw = charCols * 2;
    const lines = new Array(charRows);
    for (let cr = 0; cr < charRows; cr++) {
      let rowStr = "";
      const rBase = cr * 4;
      for (let cc = 0; cc < charCols; cc++) {
        const cBase = cc * 2;
        let code = 0x2800;
        for (let dr = 0; dr < 4; dr++) {
          for (let dc = 0; dc < 2; dc++) {
            const p = ((rBase + dr) * pw + (cBase + dc)) * 4;
            const lum = 0.299 * rgba[p] + 0.587 * rgba[p + 1] + 0.114 * rgba[p + 2];
            const isDark = invert ? lum >= threshold : lum < threshold;
            if (isDark) code |= BRAILLE_DOT_BITS[dr][dc];
          }
        }
        rowStr += String.fromCharCode(code);
      }
      lines[cr] = rowStr;
    }
    return lines.join("\n");
  }

  function pad2(n) {
    return String(n).padStart(2, "0");
  }

  function pad4(n) {
    return String(n).padStart(4, "0");
  }

  function formatMmssCc(timeSec) {
    const totalCs = Math.max(0, Math.round(timeSec * 100));
    const cs = totalCs % 100;
    const totalS = Math.floor(totalCs / 100);
    return `${pad2(Math.floor(totalS / 60))}:${pad2(totalS % 60)}.${pad2(cs)}`;
  }

  function lookupLyric(timeSec) {
    let selected = LYRICS_TIMELINE[0][1];
    for (let i = 0; i < LYRICS_TIMELINE.length; i++) {
      if (timeSec >= LYRICS_TIMELINE[i][0]) {
        selected = LYRICS_TIMELINE[i][1];
      } else {
        break;
      }
    }
    return selected;
  }

  function getPayload(frameIdx, timeSec, mode = "lyrics_aa", asciiArt = "") {
    if (mode === "lyrics" || mode === "lyrics_aa") {
      const lyric = lookupLyric(timeSec);
      if (textEncoder.encode(lyric).length > MAX_LYRIC_BYTES) {
        throw new Error(`Lyric exceeds ${MAX_LYRIC_BYTES} bytes: ${lyric}`);
      }
      if (mode === "lyrics_aa" && asciiArt) {
        return `${lyric}\n${asciiArt}`;
      }
      return lyric;
    }
    if (mode === "url") {
      const t = Math.max(0, Math.floor(timeSec));
      return `${BAD_APPLE_VIDEO_URL}?t=${t}`;
    }
    if (mode === "title") {
      return `Bad Apple!! feat. nomico [${formatMmssCc(timeSec)}] #${pad4(frameIdx)}`;
    }
    throw new Error(`Unsupported payload mode: ${mode}`);
  }

  function maxPrefixBytesForMode(mode, version = 18) {
    if (mode === "lyrics_aa") {
      const [charCols, charRows] = brailleSizeForVersion(version);
      const brailleBytes = charCols * 3 * charRows + (charRows - 1);
      return MAX_LYRIC_BYTES + 1 + brailleBytes + 3;
    }
    if (mode === "lyrics") {
      return MAX_LYRIC_BYTES + 3;
    }
    if (mode === "url") {
      return 39;
    }
    if (mode === "title") {
      return 55;
    }
    throw new Error(`Unsupported payload mode: ${mode}`);
  }

  const api = {
    LYRICS_TIMELINE,
    BAD_APPLE_VIDEO_URL,
    MAX_LYRIC_BYTES,
    brailleSizeForVersion,
    brailleArtFromRgba,
    lookupLyric,
    getPayload,
    maxPrefixBytesForMode,
  };

  if (typeof module !== "undefined" && module.exports) {
    module.exports = api;
  } else {
    root.BadAppleLyrics = api;
  }
})(typeof globalThis !== "undefined" ? globalThis : this);
