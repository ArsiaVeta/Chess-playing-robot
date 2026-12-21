"""Sliding mount for pyBot BASEPLATE V10. Units: mm.
X runs along the board edge. Y=0 is the outside of its rim, +Y towards
the robot. Z=0 is the table. The carriage is modelled at nominal gap 0.
"""
from pathlib import Path
from math import sqrt
import manifold3d as m
import numpy as np
import trimesh

OUT = Path(__file__).resolve().parent
RIM = 10.0
TRAVEL = 20
HEIGHT = 12.0
RAIL = 7.6
PLAY = .30  # per side
NUT_AF = 7.4
PITCH = 86.60254
NOSE = 59.85663  # from CAD origin to the forward tangent of the front post
EARS = [(s * PITCH / 2, NOSE - 25) for s in (-1, 1)]
LOCKS = [(s * 74, y) for s in (-1, 1) for y in (40, 73)]
WOOD = [(x, -RIM / 2) for x in (-79, -40, 40, 79)]
FRONT = 12
FENCE = 6
GAUGES = [(1, 5), (2, 10), (15, 20)]
M = m.Manifold
C = m.CrossSection


def rect(x0, x1, y0, y1, r=0):
    core = C.square((x1-x0-2*r, y1-y0-2*r)).translate((x0+r, y0+r))
    return core.offset(r, quality=32) if r else core


def lift(section, z0, z1):
    return section.extrude(z1-z0).translate((0, 0, z0))


def pin(x, y, radius, z0, z1, sides=48):
    return M.cylinder(z1-z0, radius, quality=sides).translate((x, y, z0))


def mirrored(solid):
    return solid + solid.mirror((1, 0, 0))


def socket(x, y, depth):
    # Plain M4 nut, retained against rotation. Access from below.
    return pin(x, y, NUT_AF/sqrt(3), -1, depth, 6) + pin(x, y, 2.3, -1, HEIGHT+1)


def frame():
    rail = lift(rect(60+PLAY, 91, -8, 166, 5), 0, RAIL)
    # The leading edge of each ear travels along the ruler. Long marks every 5 mm.
    for i in range(TRAVEL + 1):
        rail -= lift(rect(82.25, 89.5 if i % 5 == 0 else 86, FRONT+i-.25, FRONT+i+.25),
                     RAIL-.6, RAIL+1)
    back = lift(rect(-88, 88, 152, 166, 5), 0, RAIL)
    beam = lift(rect(-91, 91, -20, 0, 3), 0, HEIGHT)
    # Registration shoulders leave the central latch accessible.
    cheek = lift(rect(34, 91, -6, FENCE, 2), 0, HEIGHT)
    cheek += lift(rect(34, 91, 0, FENCE, 1), HEIGHT-1, HEIGHT+6)
    body = mirrored(rail + cheek) + beam + back
    for x, y in LOCKS:
        body -= socket(x, y, 5)
    for x, y in WOOD:
        body -= pin(x, y, 1.8, -1, HEIGHT+1) + pin(x, y, 3.8, -1, 4)
    # Centre witness line on the exposed inner lip.
    return body - lift(rect(-.4, .4, -21, -12), HEIGHT-.6, HEIGHT+1)


def carriage():
    # The two straight outer faces, not the clamp bolts, guide the slide.
    outline = rect(-60, 60, 12, 129, 8) + rect(-18, 18, 0, 24, 6)
    outline = outline.hull()
    # Keep support under the front post, ears and rear pillars. Open cable paths.
    for x0, x1, y0, y1 in [(-23, 23, 23, 49), (-24, 24, 62, 96), (-12, 12, 103, 120)]:
        outline -= rect(x0, x1, y0, y1, 5)
    for s in (-1, 1):
        outline -= rect(-5, 5, 47, 76, 4).translate((s*33, 0))
    body = lift(outline, 0, HEIGHT)
    # Flat upper face is the print bed. Keep outer leading edge sharp for scale.
    wing = rect(54, 82, FRONT, 84, 3) + rect(65, 82, FRONT, FRONT+7)
    body += mirrored(lift(wing, RAIL, HEIGHT))
    for x, y in LOCKS:
        end = C.circle(2.4, 48)
        slot = (end.translate((x, y)) + end.translate((x, y-TRAVEL))).hull()
        body -= lift(slot, RAIL-1, HEIGHT+1)
    for x, y in EARS:
        body -= socket(x, y, 8)
    return body


def pad():
    return lift(rect(-16, 16, -9, 9, 3), 0, HEIGHT)


def stop(across, along):
    """Reversible loose gauge, modelled in place on the right rail."""
    w, length = (FRONT - FENCE + g for g in (across, along))
    return lift(rect(75-w/2, 75+w/2, FENCE, FENCE+length, .8), RAIL, RAIL+6)


def gauge():
    # Thin, sacrificial drilling-free check of both bores and the nose datum.
    p = rect(-51, 51, NOSE-31, NOSE-19, 4) + rect(-8, 8, 0, NOSE-23, 2)
    for x, y in EARS:
        p -= C.circle(2.3, 48).translate((x, y))
    return lift(p, 0, 1.6)


def save(name, solid):
    if solid.status() != m.Error.NoError or len(solid.decompose()) != 1:
        raise ValueError(name)
    mesh = solid.to_mesh()
    obj = trimesh.Trimesh(mesh.vert_properties[:, :3], mesh.tri_verts)
    obj.apply_translation(-obj.bounds[0])
    path = OUT / (name + '.stl')
    path.parent.mkdir(exist_ok=True)
    obj.export(path)
    check = trimesh.load_mesh(path)
    if not check.is_volume or check.area_faces.min() < 1e-8:
        raise ValueError(f'Bad STL: {name}')
    print(f'{name}: {check.extents.round(2)} mm, {check.volume/1000:.1f} cm3')


def clear(a, b, label):
    overlap = a ^ b
    if overlap.status() != m.Error.NoError or abs(overlap.volume()) > .001:
        raise ValueError(f'{label}: overlap {overlap.volume():.4f} mm3')


def verify(fixed, slide, base_path=None):
    if not (8 <= RIM <= 14 and 1 <= TRAVEL <= 20 and PLAY > 0):
        raise ValueError('Check rim, travel and guide clearance')
    # Model shanks, washers and screw heads. Heights include 1 mm washers.
    locked = fixed
    for x, y in LOCKS:
        bolt = pin(x, y, 2, 1, 13) + pin(x, y, 6, 12, 13) + pin(x, y, 3.5, 13, 17)
        clear(fixed, bolt, 'lock')
        locked += bolt
    for x, y in EARS:
        bolt = pin(x, y, 2, 4, 20) + pin(x, y, 4.5, 19, 20) + pin(x, y, 3.5, 20, 24)
        clear(slide, bolt, 'ear')
        slide += bolt
    if base_path:
        part = trimesh.load_mesh(base_path)
        base = M(m.Mesh(np.asarray(part.vertices, dtype=np.float32),
                        np.asarray(part.faces, dtype=np.uint32)))
        if not part.is_volume or base.status() != m.Error.NoError or base.is_empty():
            raise ValueError('Expected a closed BASEPLATE V10 in original coordinates')
        base = base.rotate((90, 0, 0)).translate((0, NOSE, HEIGHT))
        clear(base, slide, 'stock base and ear hardware')
        slide += base
    rim = lift(rect(-150, 150, -RIM, 0), HEIGHT, HEIGHT+18)
    clear(locked, rim, 'wood rim')
    assembly = locked + rim
    for gap in np.arange(0, TRAVEL+.01, .5):
        clear(assembly, slide.translate((0, gap, 0)), f'gap {gap}')
    for pair in GAUGES:
        for across, gap in (pair, pair[::-1]):
            if gap <= TRAVEL:
                blocks = mirrored(stop(across, gap))
                clear(assembly, blocks, 'stop on rail')
                clear(slide.translate((0, gap, 0)), blocks, 'stop at carriage')
    print('Clearance checks passed' + (' with BASEPLATE V10' if base_path else ' without stock base'))


if __name__ == '__main__':
    import sys
    fixed, slide = frame(), carriage()
    verify(fixed, slide, Path(sys.argv[1]) if len(sys.argv) > 1 else None)
    save('01-frame', fixed)
    save('02-carriage', slide.rotate((180, 0, 0)))
    save('03-pad-print-6', pad())
    save('00-fit-check', gauge())
    for lo, hi in GAUGES:
        if lo <= TRAVEL:
            save(f'optional/stop-{lo}-{hi}mm-print-2', stop(lo, hi))
