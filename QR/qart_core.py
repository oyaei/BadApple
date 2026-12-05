"""Core ISO/IEC 18004 QR encoder and GF(2) QArt visual module solver."""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np
from PIL import Image


# Version specifications for Error Correction Level L:
# (size, align_coords, ec_per_block, [(data_bytes, block_count), ...], remainder_bits)
QR_SPECS_L: dict[int, tuple[int, list[int], int, list[tuple[int, int]], int]] = {
    10: (57, [6, 28, 50], 18, [(68, 2), (69, 2)], 0),
    11: (61, [6, 30, 54], 20, [(81, 4)], 0),
    12: (65, [6, 32, 58], 24, [(92, 2), (93, 2)], 0),
    13: (69, [6, 34, 62], 26, [(107, 4)], 0),
    14: (73, [6, 26, 46, 66], 30, [(115, 3), (116, 1)], 3),
    15: (77, [6, 26, 48, 70], 22, [(87, 5), (88, 1)], 3),
    16: (81, [6, 26, 50, 74], 24, [(98, 5), (99, 1)], 3),
    17: (85, [6, 30, 54, 78], 28, [(107, 1), (108, 5)], 3),
    18: (89, [6, 30, 56, 82], 30, [(120, 5), (121, 1)], 3),
    19: (93, [6, 30, 58, 86], 28, [(113, 3), (114, 4)], 3),
    20: (97, [6, 34, 62, 90], 28, [(107, 3), (108, 5)], 3),
}

# GF(256) with primitive polynomial 0x11D (ISO/IEC 18004)
_GF_EXP = [0] * 512
_GF_LOG = [0] * 256
_x = 1
for _i in range(255):
    _GF_EXP[_i] = _x
    _GF_LOG[_x] = _i
    _x <<= 1
    if _x & 0x100:
        _x ^= 0x11D
for _i in range(255, 512):
    _GF_EXP[_i] = _GF_EXP[_i - 255]

GF_MUL = np.zeros((256, 256), dtype=np.uint8)
for _a in range(1, 256):
    for _b in range(1, 256):
        GF_MUL[_a, _b] = _GF_EXP[_GF_LOG[_a] + _GF_LOG[_b]]


def _gf_mul_scalar(a: int, b: int) -> int:
    if a == 0 or b == 0:
        return 0
    return _GF_EXP[_GF_LOG[a] + _GF_LOG[b]]


def rs_generator_poly(nsym: int) -> np.ndarray:
    """Return Reed-Solomon generator polynomial coefficients (monic, length nsym+1)."""
    g = [1]
    for i in range(nsym):
        ng = [0] * (len(g) + 1)
        alpha_i = _GF_EXP[i]
        for j, c in enumerate(g):
            ng[j] ^= c
            ng[j + 1] ^= _gf_mul_scalar(c, alpha_i)
        g = ng
    return np.array(g, dtype=np.uint8)


def rs_encode(data: np.ndarray, nsym: int, gen: np.ndarray | None = None) -> np.ndarray:
    """Compute nsym Reed-Solomon error correction bytes for data (uint8 1D)."""
    if gen is None:
        gen = rs_generator_poly(nsym)
    dlen = len(data)
    out = np.zeros(dlen + nsym, dtype=np.uint8)
    out[:dlen] = data
    gen_tail = gen[1:]
    for i in range(dlen):
        coef = int(out[i])
        if coef:
            out[i + 1 : i + 1 + nsym] ^= GF_MUL[coef, gen_tail]
    return out[dlen:]


def rs_syndromes(codeword: np.ndarray, nsym: int) -> np.ndarray:
    """Evaluate Reed-Solomon syndromes S_0 .. S_{nsym-1}; all zero iff valid."""
    cw = codeword.tolist()
    syn = np.zeros(nsym, dtype=np.uint8)
    for k in range(nsym):
        val = 0
        alpha_k = _GF_EXP[k]
        for byte in cw:
            val = _gf_mul_scalar(val, alpha_k) ^ byte
        syn[k] = val
    return syn


def encode_format_info(mask_id: int) -> int:
    """Return 15-bit BCH-encoded and XOR-masked format info for EC Level L (0b01)."""
    data5 = (0b01 << 3) | (mask_id & 0x07)
    bits = data5 << 10
    gen = 0x537
    for shift in range(4, -1, -1):
        if bits & (1 << (shift + 10)):
            bits ^= gen << shift
    raw15 = (data5 << 10) | bits
    return raw15 ^ 0x5412


def encode_version_info(version: int) -> int:
    """Return 18-bit BCH-encoded version info (for version >= 7)."""
    bits = version << 12
    gen = 0x1F25
    for shift in range(5, -1, -1):
        if bits & (1 << (shift + 12)):
            bits ^= gen << shift
    return (version << 12) | bits


def build_qr_masks(n: int) -> np.ndarray:
    """Return (8, n, n) uint8 array of the 8 ISO/IEC 18004 mask patterns (0 or 1)."""
    r = np.arange(n)[:, None]
    c = np.arange(n)[None, :]
    masks = np.zeros((8, n, n), dtype=np.uint8)
    masks[0] = ((r + c) % 2 == 0)
    masks[1] = (r % 2 == 0)
    masks[2] = (c % 3 == 0)
    masks[3] = ((r + c) % 3 == 0)
    masks[4] = (((r // 2) + (c // 3)) % 2 == 0)
    masks[5] = (((r * c) % 2 + (r * c) % 3) == 0)
    masks[6] = ((((r * c) % 2 + (r * c) % 3) % 2) == 0)
    masks[7] = ((((r + c) % 2 + (r * c) % 3) % 2) == 0)
    return masks


def build_function_template(version: int) -> tuple[np.ndarray, np.ndarray]:
    """Return (is_func, func_vals) boolean/uint8 (n, n) arrays for fixed QR patterns."""
    n, align_coords, _, _, _ = QR_SPECS_L[version]
    is_func = np.zeros((n, n), dtype=bool)
    vals = np.zeros((n, n), dtype=np.uint8)

    def place_finder(r0: int, c0: int) -> None:
        # 7x7 finder pattern
        for dr in range(7):
            for dc in range(7):
                is_func[r0 + dr, c0 + dc] = True
                border = dr in (0, 6) or dc in (0, 6)
                center = 2 <= dr <= 4 and 2 <= dc <= 4
                vals[r0 + dr, c0 + dc] = 1 if (border or center) else 0

    place_finder(0, 0)
    place_finder(0, n - 7)
    place_finder(n - 7, 0)

    # White separators around finders
    is_func[7, 0:8] = True
    is_func[0:8, 7] = True
    is_func[7, n - 8 : n] = True
    is_func[0:8, n - 8] = True
    is_func[n - 8, 0:8] = True
    is_func[n - 8 : n, 7] = True

    # Format info reservations (populated per mask later)
    is_func[8, 0:9] = True
    is_func[0:9, 8] = True
    is_func[8, n - 8 : n] = True
    is_func[n - 8 : n, 8] = True
    # Dark module
    vals[n - 8, 8] = 1

    # Timing patterns (skip already-marked finder/separator cells cleanly; overwrite values)
    for k in range(8, n - 8):
        is_func[6, k] = True
        vals[6, k] = 1 if (k % 2 == 0) else 0
        is_func[k, 6] = True
        vals[k, 6] = 1 if (k % 2 == 0) else 0

    # Alignment patterns
    for ar in align_coords:
        for ac in align_coords:
            if (ar < 9 and ac < 9) or (ar < 9 and ac > n - 9) or (ar > n - 9 and ac < 9):
                continue
            for dr in range(-2, 3):
                for dc in range(-2, 3):
                    is_func[ar + dr, ac + dc] = True
                    dark = abs(dr) == 2 or abs(dc) == 2 or (dr == 0 and dc == 0)
                    vals[ar + dr, ac + dc] = 1 if dark else 0

    # Version info (v >= 7)
    if version >= 7:
        vinfo = encode_version_info(version)
        for i in range(18):
            bit = (vinfo >> i) & 1
            a = i // 3
            b = i % 3
            is_func[n - 11 + b, a] = True
            vals[n - 11 + b, a] = bit
            is_func[a, n - 11 + b] = True
            vals[a, n - 11 + b] = bit

    return is_func, vals


def apply_format_info(grid: np.ndarray, mask_id: int) -> None:
    """Write the 15-bit format info into both copies on grid (modified in place)."""
    n = grid.shape[0]
    fmt = encode_format_info(mask_id)
    for i in range(15):
        bit = (fmt >> i) & 1
        # Copy 1 (around top-left finder)
        if i <= 5:
            grid[i, 8] = bit
        elif i == 6:
            grid[7, 8] = bit
        elif i == 7:
            grid[8, 8] = bit
        elif i == 8:
            grid[8, 7] = bit
        else:
            grid[8, 14 - i] = bit

        # Copy 2 (top-right + bottom-left)
        if i <= 7:
            grid[8, n - 1 - i] = bit
        else:
            grid[n - 1 - (14 - i), 8] = bit
    grid[n - 8, 8] = 1


def zigzag_positions(is_func: np.ndarray) -> list[tuple[int, int]]:
    """Return ordered list of (row, col) coordinates for all non-function modules."""
    n = is_func.shape[0]
    pos: list[tuple[int, int]] = []
    col = n - 1
    up = True
    while col > 0:
        if col == 6:
            col -= 1
        rows = range(n - 1, -1, -1) if up else range(n)
        for r in rows:
            for dc in (0, -1):
                c = col + dc
                if not is_func[r, c]:
                    pos.append((r, c))
        up = not up
        col -= 2
    return pos


def encode_payload_prefix(text: str, max_prefix_bytes: int) -> np.ndarray:
    """Encode text in QR Byte mode (16-bit length) + 0000 terminator + EC/11 pad bytes."""
    raw = text.encode("utf-8")
    length = len(raw)
    if length + 3 > max_prefix_bytes:
        raise ValueError(
            f"Payload UTF-8 length {length} (+3 header/term) exceeds max_prefix_bytes={max_prefix_bytes}"
        )
    # Byte mode (0100) + 16-bit length:
    # [0100][L_hi_top4], [L_hi_bot4][L_lo_top4], [L_lo_bot4][b0_top4], ..., [b_{L-1}_bot4][0000]
    buf = np.zeros(max_prefix_bytes, dtype=np.uint8)
    bit_bytes = bytearray()
    bit_bytes.append(0x40 | ((length >> 12) & 0x0F))
    bit_bytes.append((length >> 4) & 0xFF)
    # Next bytes combine lower 4 bits of length and the UTF-8 payload, ending with 0000 terminator
    carry = length & 0x0F
    for byte_val in raw:
        bit_bytes.append((carry << 4) | (byte_val >> 4))
        carry = byte_val & 0x0F
    bit_bytes.append(carry << 4)  # includes 0000 terminator

    buf[: len(bit_bytes)] = np.frombuffer(bit_bytes, dtype=np.uint8)
    pad_toggle = 0
    for idx in range(len(bit_bytes), max_prefix_bytes):
        buf[idx] = 0xEC if (pad_toggle & 1) == 0 else 0x11
        pad_toggle += 1
    return buf


@dataclass
class QArtResult:
    matrix: np.ndarray        # (n, n) uint8, 1 = black module, 0 = white module
    mask_id: int              # 0..7
    payload: str
    canvas_accuracy: float    # fraction of target canvas modules matching exact image
    total_accuracy: float     # fraction of all non-function modules matching target/border
    box: tuple[int, int, int, int]  # (r0, r1, c0, c1)
    rs_valid: bool


class QArtSolver:
    """Precomputed GF(2) inverse solver for camera-scannable QArt QR frames."""

    def __init__(self, version: int = 18, layout: str = "fit", max_prefix_bytes: int = 264):
        if version not in QR_SPECS_L:
            raise ValueError(f"Unsupported QR version {version}. Choose from {sorted(QR_SPECS_L)}")
        if layout not in ("fit", "full"):
            raise ValueError(f"Unsupported layout {layout!r}. Choose 'fit' or 'full'")

        self.version = version
        self.layout = layout
        self.max_prefix_bytes = max_prefix_bytes

        n, align_coords, ec_per_block, groups, rem_bits = QR_SPECS_L[version]
        self.n = n
        self.align_coords = align_coords
        self.ec_per_block = ec_per_block
        self.rem_bits = rem_bits
        self.block_data_lens: list[int] = [d for d, cnt in groups for _ in range(cnt)]
        self.num_blocks = len(self.block_data_lens)
        self.total_data_bytes = sum(self.block_data_lens)
        self.total_codewords = self.total_data_bytes + self.num_blocks * ec_per_block

        if max_prefix_bytes > self.total_data_bytes:
            raise ValueError("max_prefix_bytes exceeds total data capacity")

        self.is_func, self.func_vals = build_function_template(version)
        self.masks = build_qr_masks(n)
        self.positions = zigzag_positions(self.is_func)
        expected_bits = self.total_codewords * 8 + rem_bits
        if len(self.positions) != expected_bits:
            raise RuntimeError(
                f"Position count mismatch for V{version}: {len(self.positions)} != {expected_bits}"
            )

        # Build stream order -> (block_idx, byte_idx_in_block)
        max_d = max(self.block_data_lens)
        self.stream_map: list[tuple[int, int]] = []
        for i in range(max_d):
            for b in range(self.num_blocks):
                if i < self.block_data_lens[b]:
                    self.stream_map.append((b, i))
        for i in range(ec_per_block):
            for b in range(self.num_blocks):
                self.stream_map.append((b, self.block_data_lens[b] + i))

        # ISO/IEC 18004: message bytes are assigned contiguously across blocks (Block 0 first, etc.)
        # before block interleaving.
        self.fixed_in_block = [0] * self.num_blocks
        self.prefix_offsets_per_block: list[tuple[int, int, int]] = []  # (prefix_start, prefix_end, len)
        rem_prefix = max_prefix_bytes
        p_off = 0
        for b in range(self.num_blocks):
            D = self.block_data_lens[b]
            take = min(D, rem_prefix)
            self.fixed_in_block[b] = take
            self.prefix_offsets_per_block.append((p_off, p_off + take, take))
            p_off += take
            rem_prefix -= take

        # Map each (b, bit_in_block) -> (row, col)
        self.blk_bit_coords: list[list[tuple[int, int]]] = [
            [(0, 0)] * ((self.block_data_lens[b] + ec_per_block) * 8)
            for b in range(self.num_blocks)
        ]
        for s_idx, (b, bi) in enumerate(self.stream_map):
            for bit in range(8):
                rc = self.positions[s_idx * 8 + bit]
                self.blk_bit_coords[b][bi * 8 + bit] = rc

        self.box = self._choose_canvas_box()
        self.gen_poly = rs_generator_poly(ec_per_block)
        self._precompute_gf2_inverses()
        self._zero_data = [np.zeros(d, dtype=np.uint8) for d in self.block_data_lens]
        self._zero_ec = [np.zeros(ec_per_block, dtype=np.uint8) for _ in range(self.num_blocks)]
        self._zero_cw_bits = [np.zeros((d + ec_per_block) * 8, dtype=np.uint8) for d in self.block_data_lens]
        self._base_cache: dict[str, tuple[list[np.ndarray], list[np.ndarray], list[np.ndarray]]] = {}

    def _choose_canvas_box(self) -> tuple[int, int, int, int]:
        """Choose the centered 4:3 Bad Apple canvas box (r0, r1, c0, c1)."""
        n = self.n
        if self.layout == "full":
            w = n
            h = int(round(w * 3 / 4))
            r0 = (n - h) // 2
            return (r0, r0 + h, 0, w)

        # 'fit': centered 4:3 canvas clearing the top/bottom finder+format zones (rows 0..8, n-8..n-1)
        # and leaving 4-module horizontal margins around the central art frame.
        max_h_clear = n - 17  # rows 9..n-9
        w = min(n - 8, int(round(max_h_clear * 4 / 3)))
        h = int(round(w * 3 / 4))
        if h > max_h_clear:
            h = max_h_clear
            w = int(round(h * 4 / 3))
        r0 = (n - h) // 2
        c0 = (n - w) // 2
        return (r0, r0 + h, c0, c0 + w)

    def _precompute_gf2_inverses(self) -> None:
        """Build bit-packed GF(2) inverse matrices M_b for each Reed-Solomon block."""
        r0, r1, c0, c1 = self.box
        cr = (r0 + r1 - 1) / 2.0
        cc = (c0 + c1 - 1) / 2.0

        self.blk_ctrl_rows: list[np.ndarray] = []
        self.blk_ctrl_rc: list[tuple[np.ndarray, np.ndarray]] = []
        self.blk_inv_words: list[np.ndarray] = []
        self.blk_free_bytes: list[int] = []
        self.blk_nwords: list[int] = []
        self.canvas_in_box_mask = np.zeros((self.n, self.n), dtype=bool)
        self.canvas_in_box_mask[r0:r1, c0:c1] = True
        self.controlled_in_box = 0
        self.total_nonfunc_in_box = 0

        for r in range(r0, r1):
            for c in range(c0, c1):
                if not self.is_func[r, c]:
                    self.total_nonfunc_in_box += 1

        for b in range(self.num_blocks):
            D = self.block_data_lens[b]
            E = self.ec_per_block
            N = D + E
            fb = self.fixed_in_block[b]
            free_bytes = D - fb
            K = free_bytes * 8
            self.blk_free_bytes.append(free_bytes)

            # Build generator matrix rows as Python ints of K bits.
            # Bit j (0 <= j < K) corresponds to free byte (j // 8), bit (7 - (j % 8)).
            row_ints = [0] * (8 * N)
            for j in range(K):
                bit_j = 1 << j
                row_ints[fb * 8 + j] |= bit_j
                d = np.zeros(D, dtype=np.uint8)
                d[fb + (j // 8)] = 1 << (7 - (j % 8))
                ec = rs_encode(d, E, self.gen_poly)
                for ei in range(E):
                    val = int(ec[ei])
                    if val:
                        base = (D + ei) * 8
                        for k in range(8):
                            if (val >> (7 - k)) & 1:
                                row_ints[base + k] |= bit_j

            # Priority-sort all controllable rows (excluding fixed prefix data bits)
            in_rows: list[tuple[float, int, int, int]] = []
            out_rows: list[tuple[float, int, int, int]] = []
            for row_idx in range(fb * 8, 8 * N):
                r, c = self.blk_bit_coords[b][row_idx]
                if r0 <= r < r1 and c0 <= c < c1:
                    dist = abs(r - cr) + abs(c - cc)
                    in_rows.append((dist, row_idx, r, c))
                else:
                    # Distance outside box: closest to box edge first
                    dr = max(r0 - r, 0, r - (r1 - 1))
                    dc = max(c0 - c, 0, c - (c1 - 1))
                    out_rows.append((dr + dc, row_idx, r, c))

            in_rows.sort(key=lambda t: (t[0], t[1]))
            out_rows.sort(key=lambda t: (t[0], t[1]))
            ordered = in_rows + out_rows

            # Incremental GF(2) elimination to select K linearly independent rows
            # Augmented system: track both reduced row in G and inverse combination
            pivots: dict[int, tuple[int, int]] = {}  # pivot_bit -> (reduced_g_row, inv_comb_mask)
            chosen: list[tuple[int, int, int]] = []  # (row_idx, r, c)
            inv_rows = []  # for selected i (0..K-1), inv_comb_mask over chosen rows

            for _, row_idx, r, c in ordered:
                g_val = row_ints[row_idx]
                comb = 1 << len(chosen)
                while g_val:
                    p = g_val.bit_length() - 1
                    if p in pivots:
                        pg, pcomb = pivots[p]
                        g_val ^= pg
                        comb ^= pcomb
                    else:
                        pivots[p] = (g_val, comb)
                        chosen.append((row_idx, r, c))
                        if r0 <= r < r1 and c0 <= c < c1:
                            self.controlled_in_box += 1
                        break
                if len(chosen) == K:
                    break

            if len(chosen) != K:
                raise RuntimeError(f"Block {b} failed to reach full GF(2) rank {K}: got {len(chosen)}")

            # Back-substitute to get exact inverse M_b such that G[chosen] @ M_b == I_K (mod 2)
            # Each pivot entry (p, (pg, pcomb)) gives row p of M_b? Let's verify:
            # pg is linear combination `pcomb` of rows of G[chosen], with MSB = p.
            # Eliminate upper bits in descending order of p (Gauss-Jordan).
            sorted_p = sorted(pivots.keys(), reverse=True)
            basis_g = {p: pivots[p][0] for p in sorted_p}
            basis_c = {p: pivots[p][1] for p in sorted_p}
            for i_hi in range(len(sorted_p)):
                p_hi = sorted_p[i_hi]
                g_hi = basis_g[p_hi]
                c_hi = basis_c[p_hi]
                # Clear bit p_hi from any row above? Wait: p_hi only has bits <= p_hi!
                # Clear lower bits j < p_hi using rows p_lo < p_hi:
                rem_g = g_hi ^ (1 << p_hi)
                while rem_g:
                    p_lo = rem_g.bit_length() - 1
                    g_hi ^= basis_g[p_lo]
                    c_hi ^= basis_c[p_lo]
                    rem_g = g_hi ^ (1 << p_hi)
                basis_g[p_hi] = g_hi
                basis_c[p_hi] = c_hi

            # Now basis_g[j] == (1 << j), so basis_c[j] is row j of M_b (bit i = contribution of chosen[i]).
            # Transpose into columns of M_b: col i (0..K-1) has bit j set iff bit i of basis_c[j] is 1.
            # Pack into native uint64 words where bit j sits at byte (j // 8), bit (7 - (j % 8)),
            # so x_words.view(np.uint8)[:free_bytes] directly equals the big-endian QR data bytes!
            nwords = (free_bytes + 7) // 8
            m_cols = np.zeros((K, nwords), dtype=np.uint64)
            for j in range(K):
                c_mask = basis_c[j]
                word_idx = j // 64
                byte_in_word = (j // 8) % 8
                bit_in_byte = 7 - (j % 8)
                bit_mask = np.uint64(1 << (8 * byte_in_word + bit_in_byte))
                for col_i in range(K):
                    if (c_mask >> col_i) & 1:
                        m_cols[col_i, word_idx] |= bit_mask

            self.blk_ctrl_rows.append(np.array([t[0] for t in chosen], dtype=np.int32))
            self.blk_ctrl_rc.append((
                np.array([t[1] for t in chosen], dtype=np.int32),
                np.array([t[2] for t in chosen], dtype=np.int32),
            ))
            self.blk_inv_words.append(m_cols)
            self.blk_nwords.append(nwords)

        # Precompute bit indices for fast mask scoring over all codeword bits
        self.all_bit_rows = np.array([p[0] for p in self.positions], dtype=np.int32)
        self.all_bit_cols = np.array([p[1] for p in self.positions], dtype=np.int32)
        self.in_box_bit_flags = (
            (self.all_bit_rows >= r0)
            & (self.all_bit_rows < r1)
            & (self.all_bit_cols >= c0)
            & (self.all_bit_cols < c1)
        )

    @property
    def canvas_size(self) -> tuple[int, int]:
        """Return (width, height) of the 4:3 Bad Apple canvas in QR modules."""
        r0, r1, c0, c1 = self.box
        return (c1 - c0, r1 - r0)

    def _get_base_codewords(
        self, payload: str
    ) -> tuple[list[np.ndarray], list[np.ndarray], list[np.ndarray]]:
        """Return cached (base_data_blocks, base_ec_blocks, base_cw_bits) for payload with free bytes = 0."""
        cached = self._base_cache.get(payload)
        if cached is not None:
            return cached

        prefix = encode_payload_prefix(payload, self.max_prefix_bytes)
        base_data_blocks: list[np.ndarray] = []
        base_ec_blocks: list[np.ndarray] = []
        base_cw_bits: list[np.ndarray] = []
        for b in range(self.num_blocks):
            p_start, p_end, take = self.prefix_offsets_per_block[b]
            if take == 0:
                base_data_blocks.append(self._zero_data[b])
                base_ec_blocks.append(self._zero_ec[b])
                base_cw_bits.append(self._zero_cw_bits[b])
                continue
            D = self.block_data_lens[b]
            d = np.zeros(D, dtype=np.uint8)
            d[:take] = prefix[p_start:p_end]
            ec = rs_encode(d, self.ec_per_block, self.gen_poly)
            cw = np.concatenate([d, ec])
            bits = np.unpackbits(cw)
            base_data_blocks.append(d)
            base_ec_blocks.append(ec)
            base_cw_bits.append(bits)

        if len(self._base_cache) > 512:
            self._base_cache.clear()
        self._base_cache[payload] = (base_data_blocks, base_ec_blocks, base_cw_bits)
        return base_data_blocks, base_ec_blocks, base_cw_bits

    def solve(
        self,
        canvas_binary: np.ndarray,
        payload: str,
        border_polarity: int = 1,
        verify_rs: bool = False,
    ) -> QArtResult:
        """Solve for the best QR code matching `canvas_binary` (h, w) in {0, 1} (1=black)."""
        r0, r1, c0, c1 = self.box
        h, w = r1 - r0, c1 - c0
        if canvas_binary.shape != (h, w):
            raise ValueError(f"Expected canvas shape {(h, w)}, got {canvas_binary.shape}")

        # Build full (n, n) target matrix: canvas inside box, border_polarity outside
        target = np.full((self.n, self.n), border_polarity, dtype=np.uint8)
        target[r0:r1, c0:c1] = canvas_binary

        base_data_blocks, base_ec_blocks, base_cw_bits = self._get_base_codewords(payload)

        best_score = -10**9
        best_grid: np.ndarray | None = None
        best_mask = 0
        best_data_blocks: list[np.ndarray] | None = None
        best_ec_blocks: list[np.ndarray] | None = None

        for mask_id in range(8):
            mask_mat = self.masks[mask_id]
            desired_unmasked = target ^ mask_mat

            data_blocks: list[np.ndarray] = []
            ec_blocks: list[np.ndarray] = []

            for b in range(self.num_blocks):
                free_bytes = self.blk_free_bytes[b]
                if free_bytes == 0:
                    data_blocks.append(base_data_blocks[b])
                    ec_blocks.append(base_ec_blocks[b])
                    continue

                fb = self.fixed_in_block[b]
                ctrl_rows = self.blk_ctrl_rows[b]
                rr, cc = self.blk_ctrl_rc[b]

                y = desired_unmasked[rr, cc] ^ base_cw_bits[b][ctrl_rows]
                active = np.flatnonzero(y)
                if len(active) > 0:
                    x_words = np.bitwise_xor.reduce(self.blk_inv_words[b][active], axis=0)
                    free_u8 = x_words.view(np.uint8)[:free_bytes]
                else:
                    free_u8 = np.zeros(free_bytes, dtype=np.uint8)

                d = base_data_blocks[b].copy()
                d[fb:] = free_u8
                ec = rs_encode(d, self.ec_per_block, self.gen_poly)
                data_blocks.append(d)
                ec_blocks.append(ec)

            # Assemble full QR matrix
            stream_bytes = np.empty(self.total_codewords, dtype=np.uint8)
            s_idx = 0
            max_d = max(self.block_data_lens)
            for i in range(max_d):
                for b in range(self.num_blocks):
                    if i < self.block_data_lens[b]:
                        stream_bytes[s_idx] = data_blocks[b][i]
                        s_idx += 1
            for i in range(self.ec_per_block):
                for b in range(self.num_blocks):
                    stream_bytes[s_idx] = ec_blocks[b][i]
                    s_idx += 1

            stream_bits = np.unpackbits(stream_bytes)
            grid = self.func_vals.copy()
            # Data + EC bits
            nb = len(stream_bits)
            grid[self.all_bit_rows[:nb], self.all_bit_cols[:nb]] = (
                stream_bits ^ mask_mat[self.all_bit_rows[:nb], self.all_bit_cols[:nb]]
            )
            # Remainder bits (unmasked value = 0)
            if self.rem_bits:
                grid[self.all_bit_rows[nb:], self.all_bit_cols[nb:]] = mask_mat[
                    self.all_bit_rows[nb:], self.all_bit_cols[nb:]
                ]
            apply_format_info(grid, mask_id)

            # Score: prioritize canvas matches heavily, then border/outer matches, then finder-like penalty
            canvas_matches = int(np.sum(grid[r0:r1, c0:c1] == canvas_binary))
            outer_matches = int(np.sum(grid == target)) - canvas_matches
            penalty = _finder_like_penalty(grid)
            score = canvas_matches * 100 + outer_matches - penalty

            if score > best_score:
                best_score = score
                best_grid = grid
                best_mask = mask_id
                best_data_blocks = data_blocks
                best_ec_blocks = ec_blocks

        assert best_grid is not None and best_data_blocks is not None and best_ec_blocks is not None

        rs_ok = True
        if verify_rs:
            for b in range(self.num_blocks):
                cw = np.concatenate([best_data_blocks[b], best_ec_blocks[b]])
                if np.any(rs_syndromes(cw, self.ec_per_block) != 0):
                    rs_ok = False
                    break

        canvas_matches = int(np.sum(best_grid[r0:r1, c0:c1] == canvas_binary))
        canvas_acc = canvas_matches / (h * w)
        nonfunc_total = int(np.sum(~self.is_func))
        nonfunc_matches = int(np.sum((best_grid == target) & (~self.is_func)))
        total_acc = nonfunc_matches / nonfunc_total

        return QArtResult(
            matrix=best_grid,
            mask_id=best_mask,
            payload=payload,
            canvas_accuracy=canvas_acc,
            total_accuracy=total_acc,
            box=self.box,
            rs_valid=rs_ok,
        )


def _finder_like_penalty(grid: np.ndarray) -> int:
    """Light penalty for accidental 1:1:3:1:1 finder-like runs in the data area."""
    # Check 7-module window [1,0,1,1,1,0,1] horizontally and vertically via bit-packed shifts
    g = grid
    h_match = (
        (g[:, :-6] == 1)
        & (g[:, 1:-5] == 0)
        & (g[:, 2:-4] == 1)
        & (g[:, 3:-3] == 1)
        & (g[:, 4:-2] == 1)
        & (g[:, 5:-1] == 0)
        & (g[:, 6:] == 1)
    )
    v_match = (
        (g[:-6, :] == 1)
        & (g[1:-5, :] == 0)
        & (g[2:-4, :] == 1)
        & (g[3:-3, :] == 1)
        & (g[4:-2, :] == 1)
        & (g[5:-1, :] == 0)
        & (g[6:, :] == 1)
    )
    return 10 * (int(np.sum(h_match)) + int(np.sum(v_match)))


def frame_to_canvas_binary(
    gray_frame: np.ndarray,
    canvas_wh: tuple[int, int],
    threshold: int = 128,
    invert: bool = False,
) -> tuple[np.ndarray, int]:
    """Resize grayscale frame (H, W) to canvas_wh and binarize to {0, 1} (1=black)."""
    w, h = canvas_wh
    img = Image.fromarray(gray_frame, mode="L").resize((w, h), Image.Resampling.BOX)
    arr = np.asarray(img, dtype=np.uint8)
    # Standard video: dark pixel (0) -> black QR module (1); bright pixel (255) -> white module (0)
    binary = (arr < threshold).astype(np.uint8)
    if invert:
        binary ^= 1
    # Dominant border polarity from outer edges of frame
    edge_vals = np.concatenate([arr[0, :], arr[-1, :], arr[:, 0], arr[:, -1]])
    border_dark = int(np.mean(edge_vals) < threshold)
    if invert:
        border_dark ^= 1
    return binary, border_dark


def render_qr_rgb(
    matrix: np.ndarray,
    quiet_zone: int = 4,
    target_size: int = 1080,
) -> np.ndarray:
    """Render (n, n) binary QR matrix (1=black, 0=white) onto crisp white RGB image."""
    n = matrix.shape[0]
    total_mods = n + 2 * quiet_zone
    mod_px = max(1, target_size // total_mods)
    qr_px = total_mods * mod_px

    # 1 -> 0 (black), 0 -> 255 (white)
    padded = np.zeros((total_mods, total_mods), dtype=np.uint8)
    padded[quiet_zone : quiet_zone + n, quiet_zone : quiet_zone + n] = matrix
    gray_mod = np.where(padded == 1, np.uint8(0), np.uint8(255))
    qr_img = np.repeat(np.repeat(gray_mod, mod_px, axis=0), mod_px, axis=1)

    if qr_px == target_size:
        return np.repeat(qr_img[:, :, None], 3, axis=2)

    canvas = np.full((target_size, target_size, 3), 255, dtype=np.uint8)
    off = (target_size - qr_px) // 2
    rgb_qr = np.repeat(qr_img[:, :, None], 3, axis=2)
    canvas[off : off + qr_px, off : off + qr_px] = rgb_qr
    return canvas
