"""Planar joint angles for the two branches of the SCARA firmware."""

import math


def joint_angles(x, y, link1, link2, branch):
    """Return shoulder angle from +X and relative elbow angle, in radians."""
    radius = math.hypot(x, y)
    if radius == 0 or not abs(link1 - link2) - 1e-6 <= radius <= link1 + link2 + 1e-6:
        raise ValueError("Координата вне геометрической рабочей зоны SCARA")
    if branch not in (-1, 1):
        raise ValueError("Ветвь локтя должна быть B-1 или B1")
    elbow_cos = (radius**2 - link1**2 - link2**2) / (2 * link1 * link2)
    elbow = branch * math.acos(max(-1.0, min(1.0, elbow_cos)))
    shoulder = math.atan2(y, x) - math.atan2(link2 * math.sin(elbow), link1 + link2 * math.cos(elbow))
    return shoulder, elbow


def _distance_squared(px, py, ax, ay, bx, by):
    dx, dy = bx - ax, by - ay
    length = dx * dx + dy * dy
    fraction = min(1.0, max(0.0, ((px - ax) * dx + (py - ay) * dy) / length)) if length else 0
    return (px - ax - fraction * dx)**2 + (py - ay - fraction * dy)**2


def check_joint_path(points, link1, link2, branch, *, start_shoulder=None,
                     shoulder_limits=None, elbow_limits=None, posts=None):
    """Return peak absolute shoulder angle and terminal angle, both in radians."""
    shoulder = start_shoulder
    largest = 0.0
    shoulder_range = tuple(map(math.radians, shoulder_limits)) if shoulder_limits else None
    elbow_range = tuple(map(math.radians, elbow_limits)) if elbow_limits else None

    def visit(x, y):
        nonlocal shoulder, largest
        angle, elbow = joint_angles(x, y, link1, link2, branch)
        shoulder = angle if shoulder is None else shoulder + math.remainder(angle - shoulder, math.tau)
        largest = max(largest, abs(shoulder))
        if shoulder_range and not shoulder_range[0] - 1e-7 <= shoulder <= shoulder_range[1] + 1e-7:
            raise ValueError(f"Первое плечо за установленным пределом ({math.degrees(shoulder):.1f}°)")
        if elbow_range and not elbow_range[0] - 1e-7 <= elbow <= elbow_range[1] + 1e-7:
            raise ValueError(f"Локоть за установленным пределом ({math.degrees(elbow):.1f}°)")
        if posts:
            joint_x, joint_y = link1 * math.cos(shoulder), link1 * math.sin(shoulder)
            for name, (px, py, radius, *scope) in posts.items():
                links = scope[0] if scope else "both"
                first_hit = links != "second" and _distance_squared(px, py, 0, 0, joint_x, joint_y) <= radius**2
                second_hit = links != "first" and _distance_squared(px, py, joint_x, joint_y, x, y) <= radius**2
                if first_hit or second_hit:
                    raise ValueError(f"Траектория звеньев пересекает зону стойки «{name}»")

    visit(points[0].x, points[0].y)
    sample_spacing = 1 if shoulder_range or elbow_range or posts else 4
    for start, end in zip(points, points[1:]):
        dx, dy = end.x - start.x, end.y - start.y
        length = math.hypot(dx, dy)
        if not length:
            continue
        samples = math.ceil(length / sample_spacing)
        fractions = {index / samples for index in range(1, samples + 1)}
        closest = -(start.x * dx + start.y * dy) / length**2
        if 0 < closest < 1:
            fractions.add(closest)
        # A shoulder extremum occurs when the second link is perpendicular to travel.
        along = (start.x * dx + start.y * dy) / length
        across = (start.y * dx - start.x * dy) / length
        for offset in (-link2, link2):
            elbow_across = across + offset
            if abs(elbow_across) <= link1:
                elbow_along = math.sqrt(max(0.0, link1**2 - elbow_across**2))
                for position in (-elbow_along, elbow_along):
                    part = (position - along) / length
                    if 0 < part < 1:
                        fractions.add(part)
        for part in sorted(fractions):
            visit(start.x + part * dx, start.y + part * dy)
    return largest, shoulder
