from __future__ import annotations

import html
from urllib.parse import urlencode

# ISO/IEC 18004 QR Code Versions 1-6, Error Correction Level L (Byte mode).
# Tuple: (version, total_codewords, data_codewords, ec_per_block, blocks, align_coords)
_QR_VERSION_SPECS: tuple[tuple[int, int, int, int, int, tuple[int, ...]], ...] = (
    (1, 26, 19, 7, 1, ()),
    (2, 44, 34, 10, 1, (6, 18)),
    (3, 70, 55, 15, 1, (6, 22)),
    (4, 100, 80, 20, 1, (6, 26)),
    (5, 134, 108, 26, 1, (6, 30)),
    (6, 172, 136, 18, 2, (6, 34)),
)


def _gf_mul(a: int, b: int) -> int:
    res = 0
    while b:
        if b & 1:
            res ^= a
        a <<= 1
        if a & 0x100:
            a ^= 0x11D
        b >>= 1
    return res


def _rs_generator(degree: int) -> list[int]:
    poly = [1]
    alpha = 1
    for _ in range(degree):
        nxt = [0] * (len(poly) + 1)
        for i, coeff in enumerate(poly):
            nxt[i] ^= coeff
            nxt[i + 1] ^= _gf_mul(coeff, alpha)
        poly = nxt
        alpha = _gf_mul(alpha, 2)
    return poly


def _rs_remainder(data: list[int], ec_count: int) -> list[int]:
    gen = _rs_generator(ec_count)
    rem = [0] * ec_count
    for byte in data:
        factor = byte ^ rem.pop(0)
        rem.append(0)
        if factor:
            for i in range(ec_count):
                rem[i] ^= _gf_mul(gen[i + 1], factor)
    return rem


def _format_bits_level_l(mask_id: int) -> int:
    # Level L = 01 (bits 4..3), mask_id (bits 2..0)
    data = (0b01 << 3) | (mask_id & 0b111)
    rem = data << 10
    for shift in range(4, -1, -1):
        if rem & (1 << (shift + 10)):
            rem ^= 0x537 << shift
    return ((data << 10) | rem) ^ 0x5412


def _mask_cond(mask_id: int, r: int, c: int) -> bool:
    if mask_id == 0:
        return (r + c) % 2 == 0
    if mask_id == 1:
        return r % 2 == 0
    if mask_id == 2:
        return c % 3 == 0
    if mask_id == 3:
        return (r + c) % 3 == 0
    if mask_id == 4:
        return ((r // 2) + (c // 3)) % 2 == 0
    if mask_id == 5:
        return ((r * c) % 2) + ((r * c) % 3) == 0
    if mask_id == 6:
        return (((r * c) % 2) + ((r * c) % 3)) % 2 == 0
    return (((r + c) % 2) + ((r * c) % 3)) % 2 == 0


def _encode_codewords(payload: bytes) -> tuple[int, tuple[int, ...], list[int]]:
    n = len(payload)
    spec = next((s for s in _QR_VERSION_SPECS if s[2] - 2 >= n), None)
    if spec is None:
        raise ValueError(f"QR payload too long ({n} bytes; max 134 bytes for Version 6-L).")
    ver, _total, data_cap, ec_len, blocks, aligns = spec

    bits: list[int] = [0, 1, 0, 0]  # Byte mode indicator
    for shift in range(7, -1, -1):
        bits.append((n >> shift) & 1)
    for b in payload:
        for shift in range(7, -1, -1):
            bits.append((b >> shift) & 1)

    max_bits = data_cap * 8
    bits.extend([0] * min(4, max_bits - len(bits)))
    while len(bits) % 8:
        bits.append(0)
    data_cw = [
        sum(bits[i + k] << (7 - k) for k in range(8))
        for i in range(0, len(bits), 8)
    ]
    pad_cycle = (0xEC, 0x11)
    pad_idx = 0
    while len(data_cw) < data_cap:
        data_cw.append(pad_cycle[pad_idx % 2])
        pad_idx += 1

    blk_size = data_cap // blocks
    data_blocks = [data_cw[i * blk_size : (i + 1) * blk_size] for i in range(blocks)]
    ec_blocks = [_rs_remainder(blk, ec_len) for blk in data_blocks]

    interleaved: list[int] = []
    for i in range(blk_size):
        for blk in data_blocks:
            interleaved.append(blk[i])
    for i in range(ec_len):
        for ec in ec_blocks:
            interleaved.append(ec[i])
    return ver, aligns, interleaved


def _place_format(grid: list[list[bool]], size: int, mask_id: int) -> None:
    fmt = _format_bits_level_l(mask_id)
    coords_a = [
        (0, 8), (1, 8), (2, 8), (3, 8), (4, 8), (5, 8), (7, 8), (8, 8),
        (8, 7), (8, 5), (8, 4), (8, 3), (8, 2), (8, 1), (8, 0),
    ]
    coords_b = [
        (8, size - 1), (8, size - 2), (8, size - 3), (8, size - 4),
        (8, size - 5), (8, size - 6), (8, size - 7), (8, size - 8),
        (size - 7, 8), (size - 6, 8), (size - 5, 8), (size - 4, 8),
        (size - 3, 8), (size - 2, 8), (size - 1, 8),
    ]
    for bit_idx in range(15):
        val = bool((fmt >> bit_idx) & 1)
        r1, c1 = coords_a[bit_idx]
        r2, c2 = coords_b[bit_idx]
        grid[r1][c1] = val
        grid[r2][c2] = val


def _penalty(grid: list[list[bool]]) -> int:
    size = len(grid)
    score = 0
    for r in range(size):
        run = 1
        for c in range(1, size):
            if grid[r][c] == grid[r][c - 1]:
                run += 1
            else:
                if run >= 5:
                    score += 3 + (run - 5)
                run = 1
        if run >= 5:
            score += 3 + (run - 5)
    for c in range(size):
        run = 1
        for r in range(1, size):
            if grid[r][c] == grid[r - 1][c]:
                run += 1
            else:
                if run >= 5:
                    score += 3 + (run - 5)
                run = 1
        if run >= 5:
            score += 3 + (run - 5)
    for r in range(size - 1):
        for c in range(size - 1):
            v = grid[r][c]
            if v == grid[r][c + 1] == grid[r + 1][c] == grid[r + 1][c + 1]:
                score += 3
    dark = sum(1 for row in grid for cell in row if cell)
    pct = (dark * 100) // (size * size)
    score += (abs(pct - 50) // 5) * 10
    return score


def encode_qr_matrix(text: str) -> list[list[bool]]:
    """Encode a UTF-8 string (<= 134 bytes) into a standard ISO/IEC 18004 QR matrix (Level L)."""
    if not isinstance(text, str) or not text:
        raise ValueError("QR text must be a non-empty string.")
    ver, aligns, codewords = _encode_codewords(text.encode("utf-8"))
    size = 17 + 4 * ver
    grid: list[list[bool]] = [[False] * size for _ in range(size)]
    func: list[list[bool]] = [[False] * size for _ in range(size)]

    def _set_func(r: int, c: int, val: bool) -> None:
        if 0 <= r < size and 0 <= c < size:
            grid[r][c] = val
            func[r][c] = True

    # Finder patterns + separators
    for fr, fc in ((0, 0), (0, size - 7), (size - 7, 0)):
        for dr in range(-1, 8):
            for dc in range(-1, 8):
                r, c = fr + dr, fc + dc
                if 0 <= r < size and 0 <= c < size:
                    in_outer = 0 <= dr <= 6 and 0 <= dc <= 6
                    on_border = dr in (0, 6) or dc in (0, 6)
                    in_core = 2 <= dr <= 4 and 2 <= dc <= 4
                    _set_func(r, c, in_outer and (on_border or in_core))

    # Alignment patterns
    for ar in aligns:
        for ac in aligns:
            if (ar == 6 and ac == 6) or (ar == 6 and ac == size - 7) or (ar == size - 7 and ac == 6):
                continue
            for dr in range(-2, 3):
                for dc in range(-2, 3):
                    _set_func(ar + dr, ac + dc, max(abs(dr), abs(dc)) != 1)

    # Timing patterns & dark module
    for i in range(8, size - 8):
        _set_func(6, i, i % 2 == 0)
        _set_func(i, 6, i % 2 == 0)
    _set_func(4 * ver + 9, 8, True)

    # Reserve format info cells
    for i in range(9):
        func[8][i] = True
        func[i][8] = True
    for i in range(size - 8, size):
        func[8][i] = True
    for i in range(size - 7, size):
        func[i][8] = True

    # Place data + ECC bits in standard upward/downward zigzag
    bit_stream = [(cw >> shift) & 1 for cw in codewords for shift in range(7, -1, -1)]
    bit_idx = 0
    upward = True
    col = size - 1
    while col > 0:
        if col == 6:
            col -= 1
        rows = range(size - 1, -1, -1) if upward else range(size)
        for r in rows:
            for dc in (0, -1):
                c = col + dc
                if not func[r][c]:
                    grid[r][c] = bool(bit_stream[bit_idx]) if bit_idx < len(bit_stream) else False
                    bit_idx += 1
        upward = not upward
        col -= 2

    best_grid: list[list[bool]] | None = None
    best_score = 10**9
    for mask_id in range(8):
        cand = [row[:] for row in grid]
        for r in range(size):
            for c in range(size):
                if not func[r][c] and _mask_cond(mask_id, r, c):
                    cand[r][c] = not cand[r][c]
        _place_format(cand, size, mask_id)
        sc = _penalty(cand)
        if sc < best_score:
            best_score = sc
            best_grid = cand
    assert best_grid is not None
    return best_grid


def build_room_deep_link(room_id: str, base_url: str | None = None) -> str:
    """Return a clean validated http(s) deep-link URL opening a specific classroom on the Campus Map."""
    from src.config import get_public_base_url, validate_http_url

    clean_base = validate_http_url(base_url if base_url is not None else get_public_base_url())
    clean_room = str(room_id).strip()
    if not clean_room:
        raise ValueError("room_id must be non-empty.")
    return f"{clean_base}/?{urlencode({'room': clean_room})}"


def render_qr_svg(
    text: str,
    *,
    module_px: int = 6,
    border_modules: int = 4,
    dark_color: str = "#1B365D",
    light_color: str = "#FFFFFF",
) -> str:
    """Render a scannable standalone SVG QR code for text with zero external packages."""
    matrix = encode_qr_matrix(text)
    n = len(matrix)
    b = max(2, int(border_modules))
    px = max(2, int(module_px))
    total = (n + 2 * b) * px
    rects = [
        f"<rect x='{(c + b) * px}' y='{(r + b) * px}' width='{px}' height='{px}'/>"
        for r, row in enumerate(matrix)
        for c, val in enumerate(row)
        if val
    ]
    return (
        f"<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 {total} {total}' "
        f"width='{total}' height='{total}' role='img' aria-label='QR code for {html.escape(text, quote=True)}'>"
        f"<rect width='100%' height='100%' fill='{html.escape(light_color, quote=True)}'/>"
        f"<g fill='{html.escape(dark_color, quote=True)}'>{''.join(rects)}</g></svg>"
    )


def build_printable_door_sign_html(
    room_id: str,
    *,
    building: str,
    floor: int,
    capacity: int,
    is_lab: bool,
    equipment: list[str],
    deep_link_url: str,
) -> str:
    """Return a clean print-ready HTML classroom door sign embedding its scannable QR code."""
    svg = render_qr_svg(deep_link_url, module_px=7, border_modules=4)
    eq_badges = "".join(
        f"<span class='tag'>{html.escape(item)}</span>" for item in equipment
    ) or "<span class='tag'>Standard Room</span>"
    kind = "Laboratory" if is_lab else "Classroom"
    return f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="UTF-8"><title>Door QR Sign - Room {html.escape(room_id)}</title>
<style>
body {{ font-family:-apple-system,BlinkMacSystemFont,'Segoe UI',Roboto,sans-serif; background:#F8FAFC; color:#0F2544; margin:0; padding:28px; display:flex; justify-content:center; }}
.card {{ width:460px; background:#FFFFFF; border:3px solid #1B365D; border-radius:18px; padding:28px; text-align:center; box-shadow:0 8px 24px rgba(15,37,68,0.12); }}
.hdr {{ background:#1B365D; color:#FFFFFF; padding:12px 16px; border-radius:10px; font-size:14px; font-weight:700; letter-spacing:0.06em; text-transform:uppercase; }}
h1 {{ font-size:44px; margin:16px 0 6px; color:#1B365D; }}
.meta {{ font-size:17px; color:#334E73; font-weight:600; margin-bottom:16px; }}
.qr-box {{ display:inline-block; padding:12px; border:2px solid #D6E4F2; border-radius:14px; background:#FFFFFF; }}
.tags {{ display:flex; flex-wrap:wrap; justify-content:center; gap:8px; margin:16px 0; }}
.tag {{ background:#EBF1F8; color:#1B365D; border:1px solid #C8D8EC; border-radius:999px; padding:4px 11px; font-size:13px; font-weight:600; }}
.hint {{ font-size:15px; font-weight:600; color:#0F2544; margin-top:12px; }}
.url {{ font-family:ui-monospace,Consolas,monospace; font-size:12px; color:#475569; word-break:break-all; margin-top:6px; }}
@media print {{ body {{ background:#FFFFFF; padding:0; }} .card {{ box-shadow:none; }} }}
</style></head>
<body><div class="card">
<div class="hdr">Campus Interactive Classroom Map</div>
<h1>Room {html.escape(room_id)}</h1>
<div class="meta">{html.escape(building)} · Floor {int(floor)} · {kind} · {int(capacity)} Seats</div>
<div class="qr-box">{svg}</div>
<div class="tags">{eq_badges}</div>
<div class="hint">Scan to view live availability, today's schedule, or request this room</div>
<div class="url">{html.escape(deep_link_url)}</div>
</div></body></html>"""
