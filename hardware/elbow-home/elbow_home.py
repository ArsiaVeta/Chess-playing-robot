"""Printable elbow index for the rpd123 SCARA and a Vishay TCST2202.

All dimensions are in millimetres. In the fitted models, X points from the
elbow toward the gripper with the arm straight, and Z points up. Each saddle's
Z=0 is the outside face of the arm it clamps to.
"""

from dataclasses import dataclass
from math import atan2, cos, degrees, hypot, radians, sin
from pathlib import Path
import struct

import manifold3d as m
import numpy as np


@dataclass(frozen=True)
class Dimensions:
    # Existing screw centres on longtopshank1.stl relative to its elbow bore.
    near_screw: float = -86.75
    far_screw: float = -114.97
    sensor_x: float = 16.5
    sensor_y: float = 0.0
    deck_z: float = 33.0
    sensor_pitch: float = 19.0
    slot_adjustment: float = 1.0
    blade_thickness: float = 1.2

    @property
    def yaw(self):
        return degrees(atan2(self.sensor_y, self.sensor_x))

    @property
    def radius(self):
        return hypot(self.sensor_x, self.sensor_y)

    def sensor_frame(self, shape):
        return shape.rotate((0, 0, self.yaw)).translate((self.sensor_x, self.sensor_y, 0))


def box(x0, x1, y0, y1, z0, z1):
    return m.Manifold.cube((x1 - x0, y1 - y0, z1 - z0)).translate((x0, y0, z0))


def slot(x, y0, y1, radius, z0, z1):
    section = m.CrossSection.circle(radius, 36)
    ends = section.translate((x, y0)) + section.translate((x, y1))
    return ends.hull().extrude(z1 - z0).translate((0, 0, z0))


def bracket(d):
    back, front = d.far_screw - 7, d.near_screw + 7
    base = box(back, front, -7, 7, 2, 6.5)
    holes = m.Manifold()
    access = m.Manifold()
    for x in (d.far_screw, d.near_screw):
        foot = m.Manifold.cylinder(2.5, 5, quality=40).translate((x, 0, 0))
        base += foot
        # A small lengthwise slot lets both screws align with the stock part.
        holes += slot(0, -0.8, 0.8, 1.8, -1, 7.5).rotate((0, 0, 90)).translate((x, 0, 0))
        access += slot(0, -0.8, 0.8, 3.6, 6.5, d.deck_z + 6).rotate((0, 0, 90)).translate((x, 0, 0))
    base -= holes
    root = (d.near_screw + d.far_screw) / 2
    # The rib starts between the mounting screws and rises clear of the hub.
    profile = [(root - 5, 6), (root + 5, 6), (d.sensor_x - 8, d.deck_z + 0.8),
               (root - 5, d.deck_z + 0.8)]
    rib = m.CrossSection([profile]).extrude(2.7).rotate((90, 0, 0)).translate((0, 7, 0))
    ribs = rib + rib.mirror((0, 1, 0))
    rail = box(root - 5, d.sensor_x + 1, -7, 7, d.deck_z, d.deck_z + 5)
    deck = box(-15.5, 15.5, -6.5, 6.5, d.deck_z, d.deck_z + 5)
    leads = box(-5.4, 5.4, -4.5, 4.5, d.deck_z - 1, d.deck_z + 6)
    cutouts = leads
    for x in (-d.sensor_pitch / 2, d.sensor_pitch / 2):
        cutouts += slot(x, -d.slot_adjustment, d.slot_adjustment, 1.75, d.deck_z - 1, d.deck_z + 6)
    return base + ribs + rail + d.sensor_frame(deck) - d.sensor_frame(cutouts) - access


def flag_holder(d):
    # Tape attaches the annulus to the rotating hub face; the hole leaves its
    # central screw accessible. The full part fits inside the hub silhouette.
    face = m.CrossSection.circle(19.2, 96) - m.CrossSection.circle(5.5, 48)
    base = face.extrude(2.6)
    housing = box(-4.8, 2.8, -5, 5, 2.2, 14.5)
    guide = box(-1.6, 1.6, -3.55, 3.55, 2.6, 15.5)
    bolt = slot(0, 8.7, 11.9, 1.75, -6, 4).rotate((90, 0, 90))
    return base + d.sensor_frame(housing) - d.sensor_frame(guide + bolt)


def flag(d):
    tail = box(-1.35, 1.35, -3.25, 3.25, 0, 13.8)
    # Rotate the vertical adjustment slot into the YZ plane.
    adjust = slot(0, 3.2, 10.1, 1.75, -2, 2).rotate((90, 0, 90))
    # The upper blade is an arc about the elbow. It stays at the same radius
    # when entering and leaving the fork, even away from the straight pose.
    half = d.blade_thickness / 2
    angles = np.radians(np.linspace(-10, 3, 33))
    def edge_at(radius, values):
        return [(radius * cos(a) - d.radius, radius * sin(a)) for a in values]
    profile = edge_at(d.radius + half, angles) + edge_at(d.radius - half, angles[::-1])
    blade = m.CrossSection([profile]).extrude(5.6).translate((0, 0, 13.0))
    return (tail - adjust) + blade


def write_stl(path, model):
    model = model.translate((0, 0, -model.bounding_box()[2]))
    if model.status() != m.Error.NoError or len(model.decompose()) != 1 or model.volume() <= 0:
        raise ValueError(f"{path.name} must be a single watertight solid")
    mesh = model.to_mesh()
    triangles = mesh.vert_properties[:, :3][mesh.tri_verts]
    edges = triangles[:, 1:] - triangles[:, :1]
    normals = np.cross(edges[:, 0], edges[:, 1])
    normals /= np.linalg.norm(normals, axis=1)[:, None]
    records = np.zeros(len(triangles), dtype=[("normal", "<f4", (3,)), ("v", "<f4", (3, 3)), ("attr", "<u2")])
    records["normal"] = normals
    records["v"] = triangles
    header = b"SCARA elbow home sensor, millimetres".ljust(80, b" ")
    path.write_bytes(header + struct.pack("<I", len(records)) + records.tobytes())
    bounds = model.bounding_box()
    size = ", ".join(f"{bounds[i+3] - bounds[i]:.2f}" for i in range(3))
    print(f"{path.name}: {size} mm, {len(records)} triangles, {model.volume()/1000:.2f} cm^3")


if __name__ == "__main__":
    d = Dimensions()
    root = Path(__file__).resolve().parent
    write_stl(root / "sensor-bracket.stl", bracket(d))
    write_stl(root / "flag-holder.stl", flag_holder(d))
    write_stl(root / "flag-blade.stl", flag(d))
