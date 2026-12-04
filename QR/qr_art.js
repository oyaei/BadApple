(function (root) {
  "use strict";

  // ISO/IEC 18004 EC Level L specs: [size, alignCoords, ecPerBlock, [[dataBytes, count], ...], remBits]
  const QR_SPECS_L = {
    10: [57, [6, 28, 50], 18, [[68, 2], [69, 2]], 0],
    11: [61, [6, 30, 54], 20, [[81, 4]], 0],
    12: [65, [6, 32, 58], 24, [[92, 2], [93, 2]], 0],
    13: [69, [6, 34, 62], 26, [[107, 4]], 0],
    14: [73, [6, 26, 46, 66], 30, [[115, 3], [116, 1]], 3],
    15: [77, [6, 26, 48, 70], 22, [[87, 5], [88, 1]], 3],
    16: [81, [6, 26, 50, 74], 24, [[98, 5], [99, 1]], 3],
    17: [85, [6, 30, 54, 78], 28, [[107, 1], [108, 5]], 3],
    18: [89, [6, 30, 56, 82], 30, [[120, 5], [121, 1]], 3],
    19: [93, [6, 30, 58, 86], 28, [[113, 3], [114, 4]], 3],
    20: [97, [6, 34, 62, 90], 28, [[107, 3], [108, 5]], 3],
  };

  // GF(256) with primitive polynomial 0x11D
  const GF_EXP = new Uint8Array(512);
  const GF_LOG = new Uint8Array(256);
  {
    let x = 1;
    for (let i = 0; i < 255; i++) {
      GF_EXP[i] = x;
      GF_LOG[x] = i;
      x <<= 1;
      if (x & 0x100) x ^= 0x11d;
    }
    for (let i = 255; i < 512; i++) {
      GF_EXP[i] = GF_EXP[i - 255];
    }
  }

  const GF_MUL = new Uint8Array(256 * 256);
  for (let a = 1; a < 256; a++) {
    const logA = GF_LOG[a];
    const rowOff = a << 8;
    for (let b = 1; b < 256; b++) {
      GF_MUL[rowOff | b] = GF_EXP[logA + GF_LOG[b]];
    }
  }

  function gfMulScalar(a, b) {
    if (a === 0 || b === 0) return 0;
    return GF_EXP[GF_LOG[a] + GF_LOG[b]];
  }

  function rsGeneratorPoly(nsym) {
    let g = [1];
    for (let i = 0; i < nsym; i++) {
      const ng = new Array(g.length + 1).fill(0);
      const alphaI = GF_EXP[i];
      for (let j = 0; j < g.length; j++) {
        ng[j] ^= g[j];
        ng[j + 1] ^= gfMulScalar(g[j], alphaI);
      }
      g = ng;
    }
    return new Uint8Array(g);
  }

  function rsEncode(data, nsym, gen, outBuf) {
    const dlen = data.length;
    const out = outBuf || new Uint8Array(dlen + nsym);
    out.fill(0);
    out.set(data, 0);
    for (let i = 0; i < dlen; i++) {
      const coef = out[i];
      if (coef !== 0) {
        const rowOff = coef << 8;
        for (let j = 1; j <= nsym; j++) {
          out[i + j] ^= GF_MUL[rowOff | gen[j]];
        }
      }
    }
    return out.subarray(dlen, dlen + nsym);
  }

  function rsSyndromes(codeword, nsym) {
    const syn = new Uint8Array(nsym);
    for (let k = 0; k < nsym; k++) {
      let val = 0;
      const alphaK = GF_EXP[k];
      for (let i = 0; i < codeword.length; i++) {
        val = gfMulScalar(val, alphaK) ^ codeword[i];
      }
      syn[k] = val;
    }
    return syn;
  }

  function encodeFormatInfo(maskId) {
    const data5 = (0b01 << 3) | (maskId & 0x07);
    let bits = data5 << 10;
    const gen = 0x537;
    for (let shift = 4; shift >= 0; shift--) {
      if (bits & (1 << (shift + 10))) {
        bits ^= gen << shift;
      }
    }
    return ((data5 << 10) | bits) ^ 0x5412;
  }

  function encodeVersionInfo(version) {
    let bits = version << 12;
    const gen = 0x1f25;
    for (let shift = 5; shift >= 0; shift--) {
      if (bits & (1 << (shift + 12))) {
        bits ^= gen << shift;
      }
    }
    return (version << 12) | bits;
  }

  function buildQrMasks(n) {
    const masks = new Array(8);
    for (let m = 0; m < 8; m++) {
      masks[m] = new Uint8Array(n * n);
    }
    for (let r = 0; r < n; r++) {
      const rowOff = r * n;
      for (let c = 0; c < n; c++) {
        const idx = rowOff + c;
        masks[0][idx] = (r + c) % 2 === 0 ? 1 : 0;
        masks[1][idx] = r % 2 === 0 ? 1 : 0;
        masks[2][idx] = c % 3 === 0 ? 1 : 0;
        masks[3][idx] = (r + c) % 3 === 0 ? 1 : 0;
        masks[4][idx] = (Math.floor(r / 2) + Math.floor(c / 3)) % 2 === 0 ? 1 : 0;
        masks[5][idx] = ((r * c) % 2) + ((r * c) % 3) === 0 ? 1 : 0;
        masks[6][idx] = (((r * c) % 2) + ((r * c) % 3)) % 2 === 0 ? 1 : 0;
        masks[7][idx] = (((r + c) % 2) + ((r * c) % 3)) % 2 === 0 ? 1 : 0;
      }
    }
    return masks;
  }

  function buildFunctionTemplate(version) {
    const [n, alignCoords] = QR_SPECS_L[version];
    const isFunc = new Uint8Array(n * n);
    const vals = new Uint8Array(n * n);

    function placeFinder(r0, c0) {
      for (let dr = 0; dr < 7; dr++) {
        for (let dc = 0; dc < 7; dc++) {
          const idx = (r0 + dr) * n + (c0 + dc);
          isFunc[idx] = 1;
          const border = dr === 0 || dr === 6 || dc === 0 || dc === 6;
          const center = dr >= 2 && dr <= 4 && dc >= 2 && dc <= 4;
          vals[idx] = border || center ? 1 : 0;
        }
      }
    }

    placeFinder(0, 0);
    placeFinder(0, n - 7);
    placeFinder(n - 7, 0);

    for (let k = 0; k < 8; k++) {
      isFunc[7 * n + k] = 1;
      isFunc[k * n + 7] = 1;
      isFunc[7 * n + (n - 8 + k)] = 1;
      isFunc[k * n + (n - 8)] = 1;
      isFunc[(n - 8) * n + k] = 1;
      isFunc[(n - 8 + k) * n + 7] = 1;
    }

    for (let k = 0; k < 9; k++) {
      isFunc[8 * n + k] = 1;
      isFunc[k * n + 8] = 1;
    }
    for (let k = 0; k < 8; k++) {
      isFunc[8 * n + (n - 8 + k)] = 1;
      isFunc[(n - 8 + k) * n + 8] = 1;
    }
    vals[(n - 8) * n + 8] = 1;

    for (let k = 8; k < n - 8; k++) {
      const bit = k % 2 === 0 ? 1 : 0;
      isFunc[6 * n + k] = 1;
      vals[6 * n + k] = bit;
      isFunc[k * n + 6] = 1;
      vals[k * n + 6] = bit;
    }

    for (let ai = 0; ai < alignCoords.length; ai++) {
      for (let aj = 0; aj < alignCoords.length; aj++) {
        const ar = alignCoords[ai];
        const ac = alignCoords[aj];
        if ((ar < 9 && ac < 9) || (ar < 9 && ac > n - 9) || (ar > n - 9 && ac < 9)) {
          continue;
        }
        for (let dr = -2; dr <= 2; dr++) {
          for (let dc = -2; dc <= 2; dc++) {
            const idx = (ar + dr) * n + (ac + dc);
            isFunc[idx] = 1;
            vals[idx] = Math.abs(dr) === 2 || Math.abs(dc) === 2 || (dr === 0 && dc === 0) ? 1 : 0;
          }
        }
      }
    }

    if (version >= 7) {
      const vinfo = encodeVersionInfo(version);
      for (let i = 0; i < 18; i++) {
        const bit = (vinfo >>> i) & 1;
        const a = Math.floor(i / 3);
        const b = i % 3;
        isFunc[(n - 11 + b) * n + a] = 1;
        vals[(n - 11 + b) * n + a] = bit;
        isFunc[a * n + (n - 11 + b)] = 1;
        vals[a * n + (n - 11 + b)] = bit;
      }
    }

    return { isFunc, vals };
  }

  function applyFormatInfo(grid, n, maskId) {
    const fmt = encodeFormatInfo(maskId);
    for (let i = 0; i < 15; i++) {
      const bit = (fmt >>> i) & 1;
      if (i <= 5) grid[i * n + 8] = bit;
      else if (i === 6) grid[7 * n + 8] = bit;
      else if (i === 7) grid[8 * n + 8] = bit;
      else if (i === 8) grid[8 * n + 7] = bit;
      else grid[8 * n + (14 - i)] = bit;

      if (i <= 7) grid[8 * n + (n - 1 - i)] = bit;
      else grid[(n - 1 - (14 - i)) * n + 8] = bit;
    }
    grid[(n - 8) * n + 8] = 1;
  }

  function zigzagPositions(isFunc, n) {
    const pos = [];
    let col = n - 1;
    let up = true;
    while (col > 0) {
      if (col === 6) col -= 1;
      for (let step = 0; step < n; step++) {
        const r = up ? n - 1 - step : step;
        for (let dc = 0; dc >= -1; dc--) {
          const c = col + dc;
          if (!isFunc[r * n + c]) {
            pos.push([r, c]);
          }
        }
      }
      up = !up;
      col -= 2;
    }
    return pos;
  }

  const textEncoder = new TextEncoder();

  function encodePayloadPrefix(text, maxPrefixBytes) {
    const raw = textEncoder.encode(text);
    const length = raw.length;
    if (length + 3 > maxPrefixBytes) {
      throw new Error(`Payload UTF-8 length ${length} (+3) exceeds maxPrefixBytes=${maxPrefixBytes}`);
    }
    const buf = new Uint8Array(maxPrefixBytes);
    let idx = 0;
    buf[idx++] = 0x40 | ((length >>> 12) & 0x0f);
    buf[idx++] = (length >>> 4) & 0xff;
    let carry = length & 0x0f;
    for (let i = 0; i < length; i++) {
      const bv = raw[i];
      buf[idx++] = (carry << 4) | (bv >>> 4);
      carry = bv & 0x0f;
    }
    buf[idx++] = carry << 4;
    let padToggle = 0;
    while (idx < maxPrefixBytes) {
      buf[idx++] = (padToggle & 1) === 0 ? 0xec : 0x11;
      padToggle++;
    }
    return buf;
  }

  function highestBitIndex(words) {
    for (let w = words.length - 1; w >= 0; w--) {
      const v = words[w];
      if (v !== 0) {
        return (w << 5) + (31 - Math.clz32(v));
      }
    }
    return -1;
  }

  function xorInto(dst, src) {
    for (let w = 0; w < dst.length; w++) {
      dst[w] ^= src[w];
    }
  }

  function finderLikePenalty(grid, n) {
    let count = 0;
    for (let r = 0; r < n; r++) {
      const rowOff = r * n;
      for (let c = 0; c <= n - 7; c++) {
        const i = rowOff + c;
        if (
          grid[i] === 1 &&
          grid[i + 1] === 0 &&
          grid[i + 2] === 1 &&
          grid[i + 3] === 1 &&
          grid[i + 4] === 1 &&
          grid[i + 5] === 0 &&
          grid[i + 6] === 1
        ) {
          count++;
        }
      }
    }
    for (let r = 0; r <= n - 7; r++) {
      for (let c = 0; c < n; c++) {
        const i = r * n + c;
        if (
          grid[i] === 1 &&
          grid[i + n] === 0 &&
          grid[i + 2 * n] === 1 &&
          grid[i + 3 * n] === 1 &&
          grid[i + 4 * n] === 1 &&
          grid[i + 5 * n] === 0 &&
          grid[i + 6 * n] === 1
        ) {
          count++;
        }
      }
    }
    return count * 10;
  }

  class QArtSolver {
    constructor(version = 18, layout = "fit", maxPrefixBytes = 264) {
      if (!QR_SPECS_L[version]) {
        throw new Error(`Unsupported QR version: ${version}`);
      }
      if (layout !== "fit" && layout !== "full") {
        throw new Error(`Unsupported layout: ${layout}`);
      }
      this.version = version;
      this.layout = layout;
      this.maxPrefixBytes = maxPrefixBytes;

      const [n, alignCoords, ecPerBlock, groups, remBits] = QR_SPECS_L[version];
      this.n = n;
      this.alignCoords = alignCoords;
      this.ecPerBlock = ecPerBlock;
      this.remBits = remBits;
      this.blockDataLens = [];
      for (const [d, cnt] of groups) {
        for (let i = 0; i < cnt; i++) this.blockDataLens.push(d);
      }
      this.numBlocks = this.blockDataLens.length;
      this.totalDataBytes = this.blockDataLens.reduce((a, b) => a + b, 0);
      this.totalCodewords = this.totalDataBytes + this.numBlocks * ecPerBlock;

      const { isFunc, vals } = buildFunctionTemplate(version);
      this.isFunc = isFunc;
      this.funcVals = vals;
      this.masks = buildQrMasks(n);
      this.positions = zigzagPositions(isFunc, n);

      const maxD = Math.max(...this.blockDataLens);
      this.streamMap = [];
      for (let i = 0; i < maxD; i++) {
        for (let b = 0; b < this.numBlocks; b++) {
          if (i < this.blockDataLens[b]) this.streamMap.push([b, i]);
        }
      }
      for (let i = 0; i < ecPerBlock; i++) {
        for (let b = 0; b < this.numBlocks; b++) {
          this.streamMap.push([b, this.blockDataLens[b] + i]);
        }
      }

      this.fixedInBlock = new Array(this.numBlocks).fill(0);
      this.prefixOffsetsPerBlock = [];
      let remPrefix = maxPrefixBytes;
      let pOff = 0;
      for (let b = 0; b < this.numBlocks; b++) {
        const D = this.blockDataLens[b];
        const take = Math.min(D, remPrefix);
        this.fixedInBlock[b] = take;
        this.prefixOffsetsPerBlock.push([pOff, pOff + take, take]);
        pOff += take;
        remPrefix -= take;
      }

      this.blkBitCoords = this.blockDataLens.map((d) => new Array((d + ecPerBlock) * 8));
      for (let sIdx = 0; sIdx < this.streamMap.length; sIdx++) {
        const [b, bi] = this.streamMap[sIdx];
        for (let bit = 0; bit < 8; bit++) {
          this.blkBitCoords[b][bi * 8 + bit] = this.positions[sIdx * 8 + bit];
        }
      }

      this.box = this._chooseCanvasBox();
      this.genPoly = rsGeneratorPoly(ecPerBlock);
      this._precomputeGf2Inverses();
      this._zeroData = this.blockDataLens.map((d) => new Uint8Array(d));
      this._zeroEc = this.blockDataLens.map(() => new Uint8Array(ecPerBlock));
      this._zeroCwBits = this.blockDataLens.map((d) => new Uint8Array((d + ecPerBlock) * 8));
      this._baseCache = new Map();

      // Reusable solve buffers
      this._target = new Uint8Array(n * n);
      this._grid = new Uint8Array(n * n);
      this._bestGrid = new Uint8Array(n * n);
      this._streamBytes = new Uint8Array(this.totalCodewords);
      this._streamBits = new Uint8Array(this.totalCodewords * 8);
      this._rsScratch = new Uint8Array(maxD + ecPerBlock);
      this._dataScratch = this.blockDataLens.map((d) => new Uint8Array(d));
      this._ecScratch = this.blockDataLens.map(() => new Uint8Array(ecPerBlock));
      this._bestData = this.blockDataLens.map((d) => new Uint8Array(d));
      this._bestEc = this.blockDataLens.map(() => new Uint8Array(ecPerBlock));
    }

    get canvasSize() {
      const [r0, r1, c0, c1] = this.box;
      return [c1 - c0, r1 - r0];
    }

    _chooseCanvasBox() {
      const n = this.n;
      if (this.layout === "full") {
        const w = n;
        const h = Math.round((w * 3) / 4);
        const r0 = Math.floor((n - h) / 2);
        return [r0, r0 + h, 0, w];
      }
      const maxHClear = n - 17;
      let w = Math.min(n - 8, Math.round((maxHClear * 4) / 3));
      let h = Math.round((w * 3) / 4);
      if (h > maxHClear) {
        h = maxHClear;
        w = Math.round((h * 4) / 3);
      }
      const r0 = Math.floor((n - h) / 2);
      const c0 = Math.floor((n - w) / 2);
      return [r0, r0 + h, c0, c0 + w];
    }

    _precomputeGf2Inverses() {
      const [r0, r1, c0, c1] = this.box;
      const n = this.n;
      const cr = (r0 + r1 - 1) / 2;
      const cc = (c0 + c1 - 1) / 2;

      this.totalNonfuncInBox = 0;
      for (let r = r0; r < r1; r++) {
        for (let c = c0; c < c1; c++) {
          if (!this.isFunc[r * n + c]) this.totalNonfuncInBox++;
        }
      }
      this.controlledInBox = 0;

      this.blkCtrlRows = [];
      this.blkCtrlFlatIdx = [];
      this.blkInvWords = [];
      this.blkFreeBytes = [];
      this.blkNWords32 = [];

      for (let b = 0; b < this.numBlocks; b++) {
        const D = this.blockDataLens[b];
        const E = this.ecPerBlock;
        const N = D + E;
        const fb = this.fixedInBlock[b];
        const freeBytes = D - fb;
        const K = freeBytes * 8;
        const W = Math.ceil(K / 32);
        this.blkFreeBytes.push(freeBytes);
        this.blkNWords32.push(W);

        // Generator matrix rows: rowInts[row] is Uint32Array(W)
        const rowInts = new Array(8 * N);
        for (let r = 0; r < 8 * N; r++) rowInts[r] = new Uint32Array(W);

        const dTmp = new Uint8Array(D);
        const rsTmp = new Uint8Array(D + E);
        for (let j = 0; j < K; j++) {
          const w = j >>> 5;
          const bitMask = (1 << (j & 31)) >>> 0;
          rowInts[fb * 8 + j][w] |= bitMask;
          dTmp.fill(0);
          dTmp[fb + (j >>> 3)] = 1 << (7 - (j & 7));
          const ec = rsEncode(dTmp, E, this.genPoly, rsTmp);
          for (let ei = 0; ei < E; ei++) {
            const val = ec[ei];
            if (val !== 0) {
              const base = (D + ei) * 8;
              for (let k = 0; k < 8; k++) {
                if ((val >>> (7 - k)) & 1) {
                  rowInts[base + k][w] |= bitMask;
                }
              }
            }
          }
        }

        const inRows = [];
        const outRows = [];
        for (let rowIdx = fb * 8; rowIdx < 8 * N; rowIdx++) {
          const [r, c] = this.blkBitCoords[b][rowIdx];
          if (r >= r0 && r < r1 && c >= c0 && c < c1) {
            inRows.push([Math.abs(r - cr) + Math.abs(c - cc), rowIdx, r, c]);
          } else {
            const dr = Math.max(r0 - r, 0, r - (r1 - 1));
            const dc = Math.max(c0 - c, 0, c - (c1 - 1));
            outRows.push([dr + dc, rowIdx, r, c]);
          }
        }
        inRows.sort((a, b2) => a[0] - b2[0] || a[1] - b2[1]);
        outRows.sort((a, b2) => a[0] - b2[0] || a[1] - b2[1]);
        const ordered = inRows.concat(outRows);

        const pivotsG = new Array(K);
        const pivotsC = new Array(K);
        const chosen = [];

        for (let idx = 0; idx < ordered.length; idx++) {
          const [, rowIdx, r, c] = ordered[idx];
          const gVal = new Uint32Array(rowInts[rowIdx]);
          const comb = new Uint32Array(W);
          const ci = chosen.length;
          comb[ci >>> 5] |= (1 << (ci & 31)) >>> 0;

          while (true) {
            const p = highestBitIndex(gVal);
            if (p < 0) break;
            if (pivotsG[p] !== undefined) {
              xorInto(gVal, pivotsG[p]);
              xorInto(comb, pivotsC[p]);
            } else {
              pivotsG[p] = gVal;
              pivotsC[p] = comb;
              chosen.push([rowIdx, r, c]);
              if (r >= r0 && r < r1 && c >= c0 && c < c1) {
                this.controlledInBox++;
              }
              break;
            }
          }
          if (chosen.length === K) break;
        }

        if (chosen.length !== K) {
          throw new Error(`Block ${b} failed GF(2) full rank ${K}: got ${chosen.length}`);
        }

        // Gauss-Jordan back-substitution in descending pivot order
        for (let pHi = K - 1; pHi >= 0; pHi--) {
          const gHi = pivotsG[pHi];
          const cHi = pivotsC[pHi];
          const wHi = pHi >>> 5;
          const bHi = (1 << (pHi & 31)) >>> 0;
          gHi[wHi] ^= bHi;
          while (true) {
            const pLo = highestBitIndex(gHi);
            if (pLo < 0) break;
            xorInto(gHi, pivotsG[pLo]);
            xorInto(cHi, pivotsC[pLo]);
          }
          gHi[wHi] |= bHi;
        }

        // Pack columns of M_b into Uint32Array(K * W) with endian-independent byte layout:
        // byte b_in_word = (j >>> 3) & 3 at shift 8 * b_in_word + (7 - (j & 7))
        const mCols = new Uint32Array(K * W);
        for (let j = 0; j < K; j++) {
          const cMask = pivotsC[j];
          const wordIdx = j >>> 5;
          const byteInWord = (j >>> 3) & 3;
          const bitInByte = 7 - (j & 7);
          const bitMask = (1 << (8 * byteInWord + bitInByte)) >>> 0;
          for (let colI = 0; colI < K; colI++) {
            if ((cMask[colI >>> 5] >>> (colI & 31)) & 1) {
              mCols[colI * W + wordIdx] |= bitMask;
            }
          }
        }

        const ctrlRows = new Int32Array(K);
        const ctrlFlat = new Int32Array(K);
        for (let i = 0; i < K; i++) {
          ctrlRows[i] = chosen[i][0];
          ctrlFlat[i] = chosen[i][1] * n + chosen[i][2];
        }
        this.blkCtrlRows.push(ctrlRows);
        this.blkCtrlFlatIdx.push(ctrlFlat);
        this.blkInvWords.push(mCols);
      }

      this.allBitFlat = new Int32Array(this.positions.length);
      for (let i = 0; i < this.positions.length; i++) {
        this.allBitFlat[i] = this.positions[i][0] * n + this.positions[i][1];
      }

      // Precompute stream byte -> (block, byteIdx) flat schedule
      this.streamSchedule = new Int32Array(this.totalCodewords * 2);
      for (let s = 0; s < this.totalCodewords; s++) {
        this.streamSchedule[s * 2] = this.streamMap[s][0];
        this.streamSchedule[s * 2 + 1] = this.streamMap[s][1];
      }
    }

    _getBaseCodewords(payload) {
      const cached = this._baseCache.get(payload);
      if (cached) return cached;

      const prefix = encodePayloadPrefix(payload, this.maxPrefixBytes);
      const baseData = [];
      const baseEc = [];
      const baseCwBits = [];
      for (let b = 0; b < this.numBlocks; b++) {
        const [pStart, pEnd, take] = this.prefixOffsetsPerBlock[b];
        if (take === 0) {
          baseData.push(this._zeroData[b]);
          baseEc.push(this._zeroEc[b]);
          baseCwBits.push(this._zeroCwBits[b]);
          continue;
        }
        const D = this.blockDataLens[b];
        const d = new Uint8Array(D);
        d.set(prefix.subarray(pStart, pEnd), 0);
        const ec = new Uint8Array(rsEncode(d, this.ecPerBlock, this.genPoly, this._rsScratch));
        const bits = new Uint8Array((D + this.ecPerBlock) * 8);
        for (let i = 0; i < D; i++) {
          const v = d[i];
          const off = i * 8;
          for (let k = 0; k < 8; k++) bits[off + k] = (v >>> (7 - k)) & 1;
        }
        for (let i = 0; i < this.ecPerBlock; i++) {
          const v = ec[i];
          const off = (D + i) * 8;
          for (let k = 0; k < 8; k++) bits[off + k] = (v >>> (7 - k)) & 1;
        }
        baseData.push(d);
        baseEc.push(ec);
        baseCwBits.push(bits);
      }
      if (this._baseCache.size > 512) this._baseCache.clear();
      const entry = { baseData, baseEc, baseCwBits };
      this._baseCache.set(payload, entry);
      return entry;
    }

    solve(canvasBinary, payload, borderPolarity = 1, verifyRs = false) {
      const n = this.n;
      const [r0, r1, c0, c1] = this.box;
      const h = r1 - r0;
      const w = c1 - c0;
      if (canvasBinary.length !== h * w) {
        throw new Error(`Expected canvas length ${h * w}, got ${canvasBinary.length}`);
      }

      const target = this._target;
      target.fill(borderPolarity);
      for (let r = 0; r < h; r++) {
        const dstOff = (r0 + r) * n + c0;
        const srcOff = r * w;
        target.set(canvasBinary.subarray(srcOff, srcOff + w), dstOff);
      }

      const { baseData, baseEc, baseCwBits } = this._getBaseCodewords(payload);
      const grid = this._grid;
      const bestGrid = this._bestGrid;
      let bestScore = -1e9;
      let bestMask = 0;
      const xWords = new Uint32Array(Math.max(...this.blkNWords32));

      for (let maskId = 0; maskId < 8; maskId++) {
        const maskMat = this.masks[maskId];

        for (let b = 0; b < this.numBlocks; b++) {
          const freeBytes = this.blkFreeBytes[b];
          if (freeBytes === 0) {
            this._dataScratch[b].set(baseData[b]);
            this._ecScratch[b].set(baseEc[b]);
            continue;
          }
          const fb = this.fixedInBlock[b];
          const K = freeBytes * 8;
          const W = this.blkNWords32[b];
          const ctrlRows = this.blkCtrlRows[b];
          const ctrlFlat = this.blkCtrlFlatIdx[b];
          const mCols = this.blkInvWords[b];
          const bBits = baseCwBits[b];

          xWords.fill(0, 0, W);
          for (let i = 0; i < K; i++) {
            const flat = ctrlFlat[i];
            const yi = target[flat] ^ maskMat[flat] ^ bBits[ctrlRows[i]];
            if (yi) {
              const colOff = i * W;
              for (let wi = 0; wi < W; wi++) {
                xWords[wi] ^= mCols[colOff + wi];
              }
            }
          }

          const d = this._dataScratch[b];
          d.set(baseData[b]);
          for (let byteIdx = 0; byteIdx < freeBytes; byteIdx++) {
            const wi = byteIdx >>> 2;
            const shift = (byteIdx & 3) * 8;
            d[fb + byteIdx] = (xWords[wi] >>> shift) & 0xff;
          }
          const ec = rsEncode(d, this.ecPerBlock, this.genPoly, this._rsScratch);
          this._ecScratch[b].set(ec);
        }

        // Interleave data and EC bytes
        const streamBytes = this._streamBytes;
        let sIdx = 0;
        const maxD = Math.max(...this.blockDataLens);
        for (let i = 0; i < maxD; i++) {
          for (let b = 0; b < this.numBlocks; b++) {
            if (i < this.blockDataLens[b]) {
              streamBytes[sIdx++] = this._dataScratch[b][i];
            }
          }
        }
        for (let i = 0; i < this.ecPerBlock; i++) {
          for (let b = 0; b < this.numBlocks; b++) {
            streamBytes[sIdx++] = this._ecScratch[b][i];
          }
        }

        grid.set(this.funcVals);
        const nb = this.totalCodewords * 8;
        const allBitFlat = this.allBitFlat;
        for (let bIdx = 0; bIdx < this.totalCodewords; bIdx++) {
          const byteVal = streamBytes[bIdx];
          const bitBase = bIdx * 8;
          for (let k = 0; k < 8; k++) {
            const flat = allBitFlat[bitBase + k];
            grid[flat] = ((byteVal >>> (7 - k)) & 1) ^ maskMat[flat];
          }
        }
        for (let bitIdx = nb; bitIdx < allBitFlat.length; bitIdx++) {
          const flat = allBitFlat[bitIdx];
          grid[flat] = maskMat[flat];
        }
        applyFormatInfo(grid, n, maskId);

        let canvasMatches = 0;
        for (let r = r0; r < r1; r++) {
          const rowOff = r * n;
          for (let c = c0; c < c1; c++) {
            if (grid[rowOff + c] === target[rowOff + c]) canvasMatches++;
          }
        }
        let totalMatches = 0;
        for (let i = 0; i < n * n; i++) {
          if (grid[i] === target[i]) totalMatches++;
        }
        const outerMatches = totalMatches - canvasMatches;
        const score = canvasMatches * 100 + outerMatches - finderLikePenalty(grid, n);

        if (score > bestScore) {
          bestScore = score;
          bestMask = maskId;
          bestGrid.set(grid);
          if (verifyRs) {
            for (let b = 0; b < this.numBlocks; b++) {
              this._bestData[b].set(this._dataScratch[b]);
              this._bestEc[b].set(this._ecScratch[b]);
            }
          }
        }
      }

      let rsValid = true;
      if (verifyRs) {
        for (let b = 0; b < this.numBlocks; b++) {
          const D = this.blockDataLens[b];
          const cw = new Uint8Array(D + this.ecPerBlock);
          cw.set(this._bestData[b], 0);
          cw.set(this._bestEc[b], D);
          const syn = rsSyndromes(cw, this.ecPerBlock);
          for (let k = 0; k < syn.length; k++) {
            if (syn[k] !== 0) {
              rsValid = false;
              break;
            }
          }
        }
      }

      let canvasMatches = 0;
      for (let r = r0; r < r1; r++) {
        const rowOff = r * n;
        for (let c = c0; c < c1; c++) {
          if (bestGrid[rowOff + c] === target[rowOff + c]) canvasMatches++;
        }
      }

      return {
        matrix: new Uint8Array(bestGrid),
        n,
        maskId: bestMask,
        payload,
        canvasAccuracy: canvasMatches / (h * w),
        box: this.box,
        rsValid,
      };
    }
  }

  const api = {
    QR_SPECS_L,
    QArtSolver,
    rsSyndromes,
  };

  if (typeof module !== "undefined" && module.exports) {
    module.exports = api;
  } else {
    root.QArtEngine = api;
  }
})(typeof globalThis !== "undefined" ? globalThis : this);
