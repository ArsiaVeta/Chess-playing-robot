"""One flat gauge for the PCB holes and IR opacity. Dimensions in millimetres."""
from collections import Counter
from pathlib import Path
import struct

PITCH = 19.0
THICKNESS = 1.2
CLEARANCE = 3.5
# Mounting pad 28 x 12 with a solder relief. The 16 x 8 tongue enters the fork.
holes = [(x, CLEARANCE / 2, CLEARANCE / 2) for x in (-PITCH / 2, PITCH / 2)]
holes.append((0, 5.5, 4))
xs = sorted({-14, 14, 30, *(c + sign * rx for c, rx, _ in holes for sign in (-1, 1))})
ys = sorted({-6, -4, 4, 6, *(sign * ry for _, _, ry in holes for sign in (-1, 1))})


def squares():
    for i, x0 in enumerate(xs[:-1]):
        for j, y0 in enumerate(ys[:-1]):
            x, y = (x0 + xs[i+1]) / 2, (y0 + ys[j+1]) / 2
            if (x < 14 or abs(y) < 4) and not any(abs(x-c) < rx and abs(y) < ry for c, rx, ry in holes):
                yield i, j


def mesh():
    cells = set(squares())
    for i, j in sorted(cells):
        a, b = xs[i:i+2]
        c, d = ys[j:j+2]
        ring = [(a, c), (b, c), (b, d), (a, d)]
        bottom = [(x, y, 0) for x, y in ring]
        top = [(x, y, THICKNESS) for x, y in ring]
        yield (0, 0, 1), top
        yield (0, 0, -1), bottom[::-1]
        for k, (dx, dy) in enumerate(((0,-1), (1,0), (0,1), (-1,0))):
            if (i+dx, j+dy) not in cells:
                n = (k+1) % 4
                yield (dx, dy, 0), [bottom[k], bottom[n], top[n], top[k]]


if __name__ == "__main__":
    edges = Counter()
    triangles = []
    for normal, (a, b, c, d) in mesh():
        for p, q, r in ((a, b, c), (a, c, d)):
            edges.update([(p, q), (q, r), (r, p)])
            triangles.append(struct.pack("<12fH", *normal, *p, *q, *r, 0))
    assert all(n == edges[b, a] == 1 for (a, b), n in edges.items())
    path = Path(__file__).with_name("00-TCST-fit-check.stl")
    path.write_bytes(bytes(80) + struct.pack("<I", len(triangles)) + b"".join(triangles))
    print(path, len(triangles), "triangles")
