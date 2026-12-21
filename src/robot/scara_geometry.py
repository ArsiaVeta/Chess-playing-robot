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


def _critical_points(start, end, link1, link2):
    """Split at every possible elbow or shoulder extremum on either branch."""
    dx, dy = end.x - start.x, end.y - start.y
    length = math.hypot(dx, dy)
    if not length:
        return
    along = (start.x * dx + start.y * dy) / length
    across = (start.y * dx - start.x * dy) / length
    # Elbow angle depends only on radius. A stationary shoulder implies
    # the second link is perpendicular to the tool's direction of travel.
    distances = {-along}
    for elbow_across in (across - link2, across + link2):
        if abs(elbow_across) <= link1:
            elbow_along = math.sqrt(max(0.0, link1**2 - elbow_across**2))
            distances.update((elbow_along - along, -elbow_along - along))
    for distance in sorted(distances):
        if 0 < distance < length:
            yield start.x + (distance / length) * dx, start.y + (distance / length) * dy
    yield end.x, end.y


def _check_posts(posts, first, last, link1, angles_at):
    """Bound the entire swept segment, including between sampled positions."""
    def distance_squared(pose):
        x, y, angle = pose
        jx, jy = link1 * math.cos(angle), link1 * math.sin(angle)
        d1 = _distance_squared(px, py, 0, 0, jx, jy) if links != "second" else math.inf
        d2 = _distance_squared(px, py, jx, jy, x, y) if links != "first" else math.inf
        return min(d1, d2)

    def verify(left, right, d_left, d_right):
        if min(d_left, d_right) <= radius * radius:
            raise ValueError(f"Траектория звеньев пересекает зону стойки «{name}»")
        # Between extrema the shoulder turns monotonically. The arc length
        # bounds displacement of the joint, and the tool follows a line.
        # Every point on either link moves by at most the larger of the two.
        bound = link1 * abs(right[2] - left[2])
        if links != "first":
            bound = max(bound, math.hypot(right[0] - left[0], right[1] - left[1]))
        if max(d_left, d_right) > (radius + bound) ** 2:
            return
        if bound <= 0.001:
            raise ValueError(f"Недостаточный зазор у стойки «{name}»")
        x, y = (left[0] + right[0]) / 2, (left[1] + right[1]) / 2
        middle = (x, y, angles_at(x, y)[0])
        distance = distance_squared(middle)
        verify(left, middle, d_left, distance)
        verify(middle, right, distance, d_right)

    for name, (px, py, radius, *scope) in posts.items():
        links = scope[0] if scope else "both"
        verify(first, last, distance_squared(first), distance_squared(last))


def check_joint_path(points, link1, link2, branch, *, start_shoulder=None,
                     shoulder_limits=None, elbow_limits=None, posts=None):
    """Return peak absolute shoulder angle and terminal angle, both in radians."""
    shoulder_range = tuple(map(math.radians, shoulder_limits)) if shoulder_limits else None
    elbow_range = tuple(map(math.radians, elbow_limits)) if elbow_limits else None

    def check_limits(angle, elbow):
        if shoulder_range and not shoulder_range[0] - 1e-7 <= angle <= shoulder_range[1] + 1e-7:
            raise ValueError(f"Первое плечо за установленным пределом ({math.degrees(angle):.1f}°)")
        if elbow_range and not elbow_range[0] - 1e-7 <= elbow <= elbow_range[1] + 1e-7:
            raise ValueError(f"Локоть за установленным пределом ({math.degrees(elbow):.1f}°)")

    first = points[0]
    shoulder, elbow = joint_angles(first.x, first.y, link1, link2, branch)
    if start_shoulder is not None:
        shoulder += math.tau * round((start_shoulder - shoulder) / math.tau)
    check_limits(shoulder, elbow)
    largest = abs(shoulder)
    previous = (first.x, first.y, shoulder)
    if posts:
        _check_posts(posts, previous, previous, link1, None)
    for start, end in zip(points, points[1:]):
        if start.x == end.x and start.y == end.y:
            continue
        # A straight segment outside the inner hole sweeps strictly less
        # than pi around the base. Unwrap the polar angle, not the shoulder:
        # near the inner boundary the shoulder can turn by more than pi.
        polar = math.atan2(start.y, start.x)
        raw_start = joint_angles(start.x, start.y, link1, link2, branch)[0]
        polar += math.tau * round((shoulder - raw_start) / math.tau)

        def angles_at(x, y):
            angle, elbow = joint_angles(x, y, link1, link2, branch)
            delta = math.atan2(start.x * y - start.y * x, start.x * x + start.y * y)
            return angle + math.tau * round((polar + delta - math.atan2(y, x)) / math.tau), elbow

        for x, y in _critical_points(start, end, link1, link2):
            shoulder, elbow = angles_at(x, y)
            check_limits(shoulder, elbow)
            largest = max(largest, abs(shoulder))
            if posts:
                current = (x, y, shoulder)
                _check_posts(posts, previous, current, link1, angles_at)
                previous = current
    return largest, shoulder


def check_shoulder_scan(config, span):
    """Straight arm swept around the shoulder, including uncertainty at startup."""
    if config.shoulder_limits and (config.shoulder_limits[0] > -span or config.shoulder_limits[1] < span):
        raise ValueError(f"Поиск плеча требует свободного диапазона ±{span}°")
    for name, (x, y, radius, *scope) in config.posts.items():
        limit = math.radians(span)
        angle = max(-limit, min(limit, math.atan2(y, x)))
        start = config.link1 if scope == ["second"] else 0
        end = config.link1 if scope == ["first"] else config.link1 + config.link2
        c, s = math.cos(angle), math.sin(angle)
        if _distance_squared(x, y, c*start, s*start, c*end, s*end) <= radius**2:
            raise ValueError(f"Поиск плеча пересекает зону стойки «{name}»")


def check_elbow_scan(config):
    if config.elbow_limits and (config.elbow_limits[0] > -20 or config.elbow_limits[1] < 20):
        raise ValueError("Для поиска локтя нужен диапазон ±20°")
    # Shoulder within 4 degrees, relative elbow within 20. Bound the second
    # link by a sector around the nominal joint, enlarged for joint travel.
    reach = config.link1 * math.radians(4)
    for name, (x, y, radius, *scope) in config.posts.items():
        if scope == ["first"]:
            continue
        angle = max(-math.radians(24), min(math.radians(24), math.atan2(y, x-config.link1)))
        if _distance_squared(x, y, config.link1, 0, config.link1 + config.link2*math.cos(angle),
                             config.link2*math.sin(angle)) <= (radius+reach)**2:
            raise ValueError(f"Поиск локтя пересекает зону стойки «{name}»")
