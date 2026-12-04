"""Build observable 2-D obstacle surfaces and check swept-path visibility.

LiDAR finite returns represent hit locations; positive infinity means a valid
no-return beam out to the instrument's maximum range. Missing/NaN rays are
unknown, not free. Depth-camera samples add occupied surfaces, not free-space
claims outside the camera field of view.
"""

import math
from dataclasses import dataclass
from statistics import NormalDist
from typing import Optional, Tuple

Point = Tuple[float, float]


@dataclass(frozen=True)
class Surface:
    """A line segment representing part of a measured occupied surface."""

    start: Point
    end: Point
    padding: float = 0.0


@dataclass(frozen=True)
class LidarView:
    """Full angular scan used to detect unobserved or occluded directions."""

    origin: Point
    yaw: float
    angle_min: float
    angle_increment: float
    range_min: float
    range_max: float
    ranges: Tuple[float, ...]

    def _index(self, angle):
        """Locate the two adjacent rays enclosing a base-frame direction."""
        if self.angle_increment <= 0 or len(self.ranges) < 2:
            return None
        relative = math.atan2(math.sin(angle - self.yaw), math.cos(angle - self.yaw))
        # A full-circle scan may cross the -pi/pi wraparound.
        count = len(self.ranges)
        full_circle = self.angle_increment * count >= 2 * math.pi - 0.03
        offset = (relative - self.angle_min) / self.angle_increment
        if full_circle:
            offset %= count
            i = int(math.floor(offset))
            return i, (i + 1) % count
        if offset < 0 or offset >= count - 1:
            return None
        i = int(math.floor(offset))
        return i, i + 1

    def covers(self, point, max_distance=2.5, range_margin=0.02):
        """True only if adjacent LiDAR rays confirm free space to this point."""
        dx, dy = point[0] - self.origin[0], point[1] - self.origin[1]
        distance = math.hypot(dx, dy)
        if distance > max_distance:
            return False
        indices = self._index(math.atan2(dy, dx))
        if indices is None:
            return False
        for index in indices:
            value = self.ranges[index]
            # NaN, negative infinity, and below-min returns are unknown.
            if math.isnan(value) or value == -math.inf or value < self.range_min:
                return False
            free_to = min(value, self.range_max) if math.isfinite(value) else self.range_max
            if distance + range_margin >= free_to:
                return False
        return True


@dataclass(frozen=True)
class LocalMap:
    """Observed occupied surfaces plus a LiDAR free-space visibility record."""

    surfaces: Tuple[Surface, ...]
    lidar: Optional[LidarView] = None


def point_segment_distance(point, start, end):
    """Shortest Euclidean distance from a point to a finite 2-D segment."""
    ex, ey = end[0] - start[0], end[1] - start[1]
    length2 = ex * ex + ey * ey
    t = max(0.0, min(1.0, ((point[0] - start[0]) * ex + (point[1] - start[1]) * ey) / length2)) if length2 > 1e-15 else 0.0
    return math.hypot(point[0] - start[0] - t * ex, point[1] - start[1] - t * ey)


def segment_segment_distance(a, b, c, d):
    """Shortest distance between two finite 2-D segments, including crossings."""
    def cross(p, q, r):
        return (q[0] - p[0]) * (r[1] - p[1]) - (q[1] - p[1]) * (r[0] - p[0])

    def on_segment(p, q, r):
        return min(p[0], q[0]) - 1e-12 <= r[0] <= max(p[0], q[0]) + 1e-12 and min(p[1], q[1]) - 1e-12 <= r[1] <= max(p[1], q[1]) + 1e-12

    ab_c, ab_d = cross(a, b, c), cross(a, b, d)
    cd_a, cd_b = cross(c, d, a), cross(c, d, b)
    if ((ab_c > 0 > ab_d or ab_d > 0 > ab_c) and (cd_a > 0 > cd_b or cd_b > 0 > cd_a)) or (abs(ab_c) < 1e-12 and on_segment(a, b, c)) or (abs(ab_d) < 1e-12 and on_segment(a, b, d)) or (abs(cd_a) < 1e-12 and on_segment(c, d, a)) or (abs(cd_b) < 1e-12 and on_segment(c, d, b)):
        return 0.0
    return min(point_segment_distance(a, c, d), point_segment_distance(b, c, d), point_segment_distance(c, a, b), point_segment_distance(d, a, b))


def build_lidar_surfaces(view, max_map_distance=2.5, connection_limit=0.14):
    """Connect only adjacent, spatially close hits; never bridge missing rays.

    Unconnected returns are retained as padded point surfaces. Connecting
    adjacent finite hits covers obstacles lying between individual laser beams.
    """
    hits = []
    surfaces = []
    last = None
    for i, distance in enumerate(view.ranges):
        hit = math.isfinite(distance) and view.range_min <= distance <= min(view.range_max, max_map_distance)
        point = None
        if hit:
            angle = view.yaw + view.angle_min + i * view.angle_increment
            point = (view.origin[0] + distance * math.cos(angle), view.origin[1] + distance * math.sin(angle))
            hits.append(point)
            # Allow for angular spacing plus a small sensor resolution margin.
            surfaces.append(Surface(point, point, min(0.06, 0.01 + distance * abs(view.angle_increment))))
            if last is not None and math.dist(last, point) <= connection_limit:
                surfaces.append(Surface(last, point, 0.015))
        last = point  # NaN, inf, or out-of-range beams break the surface.
    # Full-circle endpoints are neighboring rays if both have nearby returns.
    if len(view.ranges) > 2 and view.angle_increment * len(view.ranges) >= 2 * math.pi - 0.03:
        first, last_range = view.ranges[0], view.ranges[-1]
        if all(math.isfinite(r) and view.range_min <= r <= min(view.range_max, max_map_distance) for r in (first, last_range)):
            first_point = (view.origin[0] + first * math.cos(view.yaw + view.angle_min), view.origin[1] + first * math.sin(view.yaw + view.angle_min))
            last_angle = view.yaw + view.angle_min + (len(view.ranges) - 1) * view.angle_increment
            last_point = (view.origin[0] + last_range * math.cos(last_angle), view.origin[1] + last_range * math.sin(last_angle))
            if math.dist(first_point, last_point) <= connection_limit:
                surfaces.append(Surface(first_point, last_point, 0.015))
    return tuple(surfaces), tuple(hits)


def path_is_observed(view, direction, travel_distance, footprint_radius, max_map_distance=2.5):
    """Reject movement into unmeasured LiDAR sectors or behind a return.

    Probe the leading edge and both sides of the swept circular footprint.
    Rays below the minimum sensor range cannot certify free space. Their
    narrow blind region is handled by the physical footprint margin and
    incremental replanning; do not extrapolate through missing angular rays.
    """
    if view is None or travel_distance <= 0:
        return False
    ux, uy = direction
    px, py = -uy, ux
    for fraction in (0.0, 0.25, 0.5, 0.75, 1.0):
        travel = travel_distance * fraction
        for lateral in (-footprint_radius, 0.0, footprint_radius):
            point = ((travel + footprint_radius) * ux + lateral * px, (travel + footprint_radius) * uy + lateral * py)
            d = math.dist(point, view.origin)
            if d < view.range_min:
                # No distance return is possible inside the sensor's minimum
                # range. The collision envelope and short step are retained;
                # unseen near-field obstacles remain a sensor limitation.
                continue
            if not view.covers(point, max_map_distance):
                return False
    return True


def sampled_collision_risk(obstacles, direction_vector, motion_data, duration, speed=0.2, reference_duration=0.8, collision_radius=0.254):
    """Estimate collision risk using 49 correlated Gaussian X/Y error samples."""
    if duration <= 0 or duration > reference_duration + 1e-6:
        raise ValueError("Movement duration must stay within the calibrated command time")
    surfaces = obstacles.surfaces if isinstance(obstacles, LocalMap) else tuple(Surface(tuple(p), tuple(p)) for p in obstacles)
    if not surfaces:
        return 0.0
    vx, vy = direction_vector
    nominal_x, nominal_y = speed * duration * vx, speed * duration * vy
    fraction = duration / reference_duration
    mean, cov = motion_data["mean_error"], motion_data["covariance"]
    mx, my = float(mean["x_error_cm"]) * fraction / 100, float(mean["y_error_cm"]) * fraction / 100
    a = math.sqrt(max(0.0, float(cov[0][0]) * fraction)) / 100
    b = float(cov[0][1]) * fraction / 10000 / a if a > 1e-12 else 0.0
    c = math.sqrt(max(0.0, float(cov[1][1]) * fraction / 10000 - b * b))
    # Cull distant surfaces using distance to the whole surface segment, not
    # just its endpoints, so a long wall crossing the lane is never discarded.
    max_error = math.hypot(mx, my) + 3 * max(a, abs(b) + c)
    near_limit = speed * duration + collision_radius + max_error + 0.08
    surfaces = tuple(s for s in surfaces if point_segment_distance((0.0, 0.0), s.start, s.end) <= near_limit + s.padding)
    if not surfaces:
        return 0.0
    z_values = tuple(NormalDist().inv_cdf((i + 0.5) / 7) for i in range(7))
    collisions = 0
    for z1 in z_values:
        for z2 in z_values:
            endpoint = (nominal_x + mx + a * z1, nominal_y + my + b * z1 + c * z2)
            if any(segment_segment_distance((0.0, 0.0), endpoint, surface.start, surface.end) <= collision_radius + surface.padding for surface in surfaces):
                collisions += 1
    return collisions / (len(z_values) ** 2)
