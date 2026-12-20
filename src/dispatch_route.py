"""Road geometry and distance-based animation for the dispatch demo."""
from bisect import bisect_right
import json
from math import cos, hypot, radians
from pathlib import Path

DISPATCH_SECONDS = 3
TRAVEL_SECONDS = 18
ROUTE_FILE = Path(__file__).resolve().parents[1] / "assets/dispatch/visakhapatnam-route.json"


def route_for_camera(destination):
    route = json.loads(ROUTE_FILE.read_text(encoding="utf-8"))
    if any(abs(actual - saved) > 0.00005 for actual, saved in zip(destination, route["camera"])):
        return None
    return route


def route_position(path, progress):
    """Split the route at the ambulance position, moving by distance."""
    distance = [0.0]
    for start, end in zip(path, path[1:]):
        longitude_scale = cos(radians((start[1] + end[1]) / 2))
        distance.append(distance[-1] + hypot(
            (end[0] - start[0]) * longitude_scale, end[1] - start[1],
        ))
    if progress <= 0:
        return path[0], [], path
    if progress >= 1:
        return path[-1], path, []
    target = distance[-1] * progress
    i = bisect_right(distance, target) - 1
    portion = (target - distance[i]) / (distance[i + 1] - distance[i])
    point = [a + (b - a) * portion for a, b in zip(path[i], path[i + 1])]
    return point, [*path[:i + 1], point], [point, *path[i + 1:]]
