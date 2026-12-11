"""Tiny standard-library PNG line-plot writer.

Fallback used by run_demo.py when matplotlib is not installed. It draws
axes, grid lines, polylines with dash patterns, circle markers, a legend and
text in a built-in 5x7 bitmap font (upper case only), and writes an RGB PNG
using zlib. Nothing here depends on numpy or matplotlib.
"""

import struct
import zlib

BLACK = bytes((0, 0, 0))
GRID = bytes((225, 225, 225))
GRAY = bytes((128, 128, 128))
WHITE = bytes((255, 255, 255))

_FONT_SRC = {
    "A": "01110 10001 10001 11111 10001 10001 10001",
    "B": "11110 10001 10001 11110 10001 10001 11110",
    "C": "01110 10001 10000 10000 10000 10001 01110",
    "D": "11100 10010 10001 10001 10001 10010 11100",
    "E": "11111 10000 10000 11110 10000 10000 11111",
    "F": "11111 10000 10000 11110 10000 10000 10000",
    "G": "01110 10001 10000 10111 10001 10001 01111",
    "H": "10001 10001 10001 11111 10001 10001 10001",
    "I": "01110 00100 00100 00100 00100 00100 01110",
    "J": "00111 00010 00010 00010 00010 10010 01100",
    "K": "10001 10010 10100 11000 10100 10010 10001",
    "L": "10000 10000 10000 10000 10000 10000 11111",
    "M": "10001 11011 10101 10101 10001 10001 10001",
    "N": "10001 10001 11001 10101 10011 10001 10001",
    "O": "01110 10001 10001 10001 10001 10001 01110",
    "P": "11110 10001 10001 11110 10000 10000 10000",
    "Q": "01110 10001 10001 10001 10101 10010 01101",
    "R": "11110 10001 10001 11110 10100 10010 10001",
    "S": "01111 10000 10000 01110 00001 00001 11110",
    "T": "11111 00100 00100 00100 00100 00100 00100",
    "U": "10001 10001 10001 10001 10001 10001 01110",
    "V": "10001 10001 10001 10001 10001 01010 00100",
    "W": "10001 10001 10001 10101 10101 10101 01010",
    "X": "10001 10001 01010 00100 01010 10001 10001",
    "Y": "10001 10001 01010 00100 00100 00100 00100",
    "Z": "11111 00001 00010 00100 01000 10000 11111",
    "0": "01110 10001 10011 10101 11001 10001 01110",
    "1": "00100 01100 00100 00100 00100 00100 01110",
    "2": "01110 10001 00001 00010 00100 01000 11111",
    "3": "11111 00010 00100 00010 00001 10001 01110",
    "4": "00010 00110 01010 10010 11111 00010 00010",
    "5": "11111 10000 11110 00001 00001 10001 01110",
    "6": "00110 01000 10000 11110 10001 10001 01110",
    "7": "11111 00001 00010 00100 01000 01000 01000",
    "8": "01110 10001 10001 01110 10001 10001 01110",
    "9": "01110 10001 10001 01111 00001 00010 01100",
    " ": "00000 00000 00000 00000 00000 00000 00000",
    ".": "00000 00000 00000 00000 00000 01100 01100",
    ",": "00000 00000 00000 00000 01100 00100 01000",
    "-": "00000 00000 00000 11111 00000 00000 00000",
    "(": "00010 00100 01000 01000 01000 00100 00010",
    ")": "01000 00100 00010 00010 00010 00100 01000",
    "%": "11000 11001 00010 00100 01000 10011 00011",
    ":": "00000 01100 01100 00000 01100 01100 00000",
    "/": "00000 00001 00010 00100 01000 10000 00000",
    "_": "00000 00000 00000 00000 00000 00000 11111",
    "=": "00000 00000 11111 00000 11111 00000 00000",
    "?": "01110 10001 00001 00010 00100 00000 00100",
}
_FONT = {ch: [int(r, 2) for r in rows.split()] for ch, rows in _FONT_SRC.items()}


def text_width(s, scale=1):
    return max(0, (len(s) * 6 - 1) * scale)


def _line_pixels(x0, y0, x1, y1):
    """Bresenham line, endpoints included."""
    pts = []
    dx = abs(x1 - x0)
    dy = -abs(y1 - y0)
    sx = 1 if x0 < x1 else -1
    sy = 1 if y0 < y1 else -1
    err = dx + dy
    while True:
        pts.append((x0, y0))
        if x0 == x1 and y0 == y1:
            break
        e2 = 2 * err
        if e2 >= dy:
            err += dy
            x0 += sx
        if e2 <= dx:
            err += dx
            y0 += sy
    return pts


class Canvas:
    def __init__(self, width, height, bg=WHITE):
        self.w = width
        self.h = height
        self.px = bytearray(bg * (width * height))

    def put(self, x, y, c):
        if 0 <= x < self.w and 0 <= y < self.h:
            i = 3 * (y * self.w + x)
            self.px[i:i + 3] = c

    def dot(self, x, y, c, width=1):
        off = width // 2
        for dy in range(width):
            for dx in range(width):
                self.put(x + dx - off, y + dy - off, c)

    def fill_rect(self, x0, y0, x1, y1, c):
        for y in range(y0, y1 + 1):
            for x in range(x0, x1 + 1):
                self.put(x, y, c)

    def rect(self, x0, y0, x1, y1, c):
        self.polyline([(x0, y0), (x1, y0), (x1, y1), (x0, y1), (x0, y0)], c)

    def polyline(self, pts, c, width=1, pattern=None):
        """Draw connected segments. pattern=(on, off) in pixels, or None."""
        if len(pts) == 1:
            self.dot(pts[0][0], pts[0][1], c, width)
            return
        period = sum(pattern) if pattern else 0
        count = 0
        for s in range(len(pts) - 1):
            (xa, ya), (xb, yb) = pts[s], pts[s + 1]
            seg = _line_pixels(xa, ya, xb, yb)
            if s > 0:
                seg = seg[1:]
            for x, y in seg:
                if pattern is None or count % period < pattern[0]:
                    self.dot(x, y, c, width)
                count += 1

    def circle(self, cx, cy, r, c):
        for dy in range(-r - 1, r + 2):
            for dx in range(-r - 1, r + 2):
                d = (dx * dx + dy * dy) ** 0.5
                if abs(d - r) <= 0.8:
                    self.put(cx + dx, cy + dy, c)

    def text(self, x, y, s, c=BLACK, scale=1):
        """Horizontal text, (x, y) is the top-left corner."""
        for i, ch in enumerate(s):
            rows = _FONT.get(ch.upper(), _FONT["?"])
            for gy, bits in enumerate(rows):
                for gx in range(5):
                    if (bits >> (4 - gx)) & 1:
                        bx = x + (i * 6 + gx) * scale
                        by = y + gy * scale
                        for sy in range(scale):
                            for sx in range(scale):
                                self.put(bx + sx, by + sy, c)

    def text_up(self, x, y, s, c=BLACK, scale=1):
        """Text rotated 90 degrees counter-clockwise, reading bottom to top.

        (x, y) is the bottom-left corner of the rotated text.
        """
        for i, ch in enumerate(s):
            rows = _FONT.get(ch.upper(), _FONT["?"])
            for gy, bits in enumerate(rows):
                for gx in range(5):
                    if (bits >> (4 - gx)) & 1:
                        bx = x + gy * scale
                        by = y - (i * 6 + gx) * scale
                        for sy in range(scale):
                            for sx in range(scale):
                                self.put(bx + sx, by - sy, c)

    def save(self, path):
        stride = 3 * self.w
        raw = bytearray()
        for y in range(self.h):
            raw.append(0)
            raw += self.px[y * stride:(y + 1) * stride]

        def chunk(tag, data):
            return (struct.pack(">I", len(data)) + tag + data
                    + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF))

        ihdr = struct.pack(">IIBBBBB", self.w, self.h, 8, 2, 0, 0, 0)
        png = (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr)
               + chunk(b"IDAT", zlib.compress(bytes(raw), 9))
               + chunk(b"IEND", b""))
        with open(path, "wb") as f:
            f.write(png)


def _fmt(v):
    s = "%.1f" % v
    return "0.0" if s == "-0.0" else s


def _draw_panel(cv, p, x0, y0, pw, ph):
    xmin, xmax = p["xlim"]
    ymin, ymax = p["ylim"]

    def X(v):
        v = min(max(v, xmin), xmax)
        return x0 + int(round((v - xmin) / (xmax - xmin) * (pw - 1)))

    def Y(v):
        v = min(max(v, ymin), ymax)
        return y0 + (ph - 1) - int(round((v - ymin) / (ymax - ymin) * (ph - 1)))

    for v in p["xticks"]:
        xx = X(v)
        cv.polyline([(xx, y0), (xx, y0 + ph - 1)], GRID)
        lab = _fmt(v)
        cv.text(xx - text_width(lab) // 2, y0 + ph + 6, lab)
    for v in p["yticks"]:
        yy = Y(v)
        cv.polyline([(x0, yy), (x0 + pw - 1, yy)], GRID)
        lab = _fmt(v)
        cv.text(x0 - 6 - text_width(lab), yy - 3, lab)

    if p.get("hline") is not None:
        yy = Y(p["hline"])
        cv.polyline([(x0, yy), (x0 + pw - 1, yy)], GRAY, pattern=(6, 4))

    for s in p["series"]:
        pts = [(X(a), Y(b)) for a, b in zip(s["x"], s["y"])]
        cv.polyline(pts, BLACK, width=2, pattern=s["pattern"])
        if s.get("marker") is not None:
            mx, my = s["marker"]
            cv.circle(X(mx), Y(my), 5, BLACK)

    cv.rect(x0, y0, x0 + pw - 1, y0 + ph - 1, BLACK)

    title = p.get("title", "")
    cv.text(x0 + (pw - text_width(title)) // 2, y0 - 14, title)
    xl = p.get("xlabel", "")
    cv.text(x0 + (pw - text_width(xl)) // 2, y0 + ph + 22, xl)
    yl = p.get("ylabel", "")
    cv.text_up(x0 - 50, y0 + ph // 2 + text_width(yl) // 2, yl)

    if p.get("legend"):
        labels = [s["label"] for s in p["series"]]
        bw = 36 + max(text_width(l) for l in labels) + 6
        bh = 12 * len(labels) + 8
        lx1 = x0 + pw - 1 - 6
        ly1 = y0 + ph - 1 - 6
        lx0 = lx1 - bw
        ly0 = ly1 - bh
        cv.fill_rect(lx0, ly0, lx1, ly1, WHITE)
        cv.rect(lx0, ly0, lx1, ly1, GRAY)
        for k, s in enumerate(p["series"]):
            yy = ly0 + 8 + 12 * k + 3
            cv.polyline([(lx0 + 6, yy), (lx0 + 30, yy)], BLACK, width=2,
                        pattern=s["pattern"])
            cv.text(lx0 + 36, yy - 3, s["label"])


def render(path, panels, suptitle_lines, width=960, height=560):
    """Render side-by-side line-plot panels to a PNG file."""
    cv = Canvas(width, height)
    y = 8
    for line in suptitle_lines:
        cv.text((width - text_width(line, 2)) // 2, y, line, BLACK, 2)
        y += 18
    n = len(panels)
    left, right, gap, bottom = 70, 20, 90, 60
    top = y + 30
    pw = (width - left - right - gap * (n - 1)) // n
    ph = height - top - bottom
    for k, p in enumerate(panels):
        _draw_panel(cv, p, left + k * (pw + gap), top, pw, ph)
    cv.save(path)
