"""Draw the app icon, crates/vs-app/assets/icon.png: a V made of sound bars.

    python3 tools/make_icon.py
An original design; `logo` in crates/vs-app/src/theme.rs draws the same bars.
"""
import pathlib, struct, zlib

N = 1024
HALF = [0.13, 0.20, 0.27, 0.34, 0.27, 0.20, 0.13]    # half lengths of the bars
A, B, BACK = (0x5B, 0x8C, 0xFF), (0x3D, 0xDC, 0x97), (0x17, 0x1A, 0x23)
PAD, ROUND, SPAN, WIDTH = 100, 185, 560, 30           # pixels at 1024


def cover(d):
    return max(0.0, min(1.0, 0.5 - d))


bars = []
for i, h in enumerate(HALF):
    x = i / 6 * 2 - 1
    y = N / 2 + SPAN * (0.36 * (1 - abs(x)) - 0.285)
    bars.append((N / 2 + x * SPAN / 2, y - h * SPAN, y + h * SPAN, [a + (b - a) * i / 6 for a, b in zip(A, B)]))
rows = bytearray()
for py in range(N):
    rows.append(0)
    for px in range(N):
        x, y = px + 0.5, py + 0.5
        qx, qy = abs(x - N / 2) - (N / 2 - PAD - ROUND), abs(y - N / 2) - (N / 2 - PAD - ROUND)
        edge = (max(qx, 0) ** 2 + max(qy, 0) ** 2) ** 0.5 + min(max(qx, qy), 0) - ROUND
        alpha = cover(edge)
        c = BACK
        if alpha:
            for bx, top, bottom, col in bars:
                if abs(x - bx) < WIDTH + 1:
                    k = cover(((x - bx) ** 2 + (y - min(max(y, top), bottom)) ** 2) ** 0.5 - WIDTH)
                    c = [a + (b - a) * k for a, b in zip(c, col)]
        rows += bytes([round(v) for v in c] + [round(alpha * 255)])


def chunk(kind, data):
    return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))


out = pathlib.Path(__file__).resolve().parent.parent / "crates/vs-app/assets/icon.png"
out.write_bytes(b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", N, N, 8, 6, 0, 0, 0)) + chunk(b"IDAT", zlib.compress(bytes(rows), 9)) + chunk(b"IEND", b""))
print("wrote", out)
