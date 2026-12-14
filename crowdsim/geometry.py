from __future__ import annotations

import math
from functools import lru_cache

import numpy as np
import shapely
from shapely import affinity
from shapely.geometry import Point, Polygon, box

from . import config as C


def _place(poly: Polygon) -> Polygon:
    poly = affinity.scale(poly, math.sqrt(C.DIVIDER_AREA / poly.area),
                          math.sqrt(C.DIVIDER_AREA / poly.area), origin="centroid")
    c = poly.centroid
    return affinity.translate(poly, C.DIVIDER_CENTER[0] - c.x, C.DIVIDER_CENTER[1] - c.y)


# Crowd walks in +x. Every shape is rescaled to the same area and centroid in _place().
def divider(name: str) -> Polygon | None:
    if name == "none":
        return None
    if name == "circle":
        p = Point(0, 0).buffer(1.0, quad_segs=32)
    elif name == "ellipse":
        p = affinity.scale(Point(0, 0).buffer(1.0, quad_segs=32), 0.5, 1.0)
    elif name == "square":
        p = box(-0.5, -0.5, 0.5, 0.5)
    elif name == "lateral_rectangle":
        p = box(-0.25, -1.0, 0.25, 1.0)
    elif name == "longitudinal_rectangle":
        p = box(-1.0, -0.25, 1.0, 0.25)
    elif name == "triangle":  # apex toward the crowd
        p = Polygon([(-math.sqrt(3) / 2, 0.0), (0.0, 0.5), (0.0, -0.5)])
    elif name == "trapezoid":  # wide side toward the crowd
        p = Polygon([(-0.5, -0.75), (-0.5, 0.75), (0.5, 0.25), (0.5, -0.25)])
    elif name == "star":  # one tip toward the crowd
        r_out, r_in = 1.0, 1.0 * (3 - math.sqrt(5)) / 2
        pts = []
        for k in range(10):
            ang = math.pi + k * math.pi / 5
            r = r_out if k % 2 == 0 else r_in
            pts.append((r * math.cos(ang), r * math.sin(ang)))
        p = Polygon(pts)
    else:
        raise ValueError(name)
    return _place(p)


def room_parts():
    room = box(0, 0, C.ROOM_W, C.ROOM_H)
    neck = box(C.ROOM_W, C.EXIT_Y - C.EXIT_WIDTH / 2, C.ROOM_W + C.WALL_T, C.EXIT_Y + C.EXIT_WIDTH / 2)
    x0 = C.ROOM_W + C.WALL_T
    hall = box(x0, C.EXIT_Y - C.HALL_H / 2, x0 + C.HALL_LEN, C.EXIT_Y + C.HALL_H / 2)
    sink = box(x0 + C.HALL_LEN - C.SINK_LEN, C.EXIT_Y - C.HALL_H / 2, x0 + C.HALL_LEN, C.EXIT_Y + C.HALL_H / 2)
    return room, neck, hall, sink


@lru_cache(maxsize=None)
def walkable(name: str) -> Polygon:
    room, neck, hall, _ = room_parts()
    area = shapely.union_all([room, neck, hall]).buffer(0)
    d = divider(name)
    if d is not None:
        area = area.difference(d)
    assert area.geom_type == "Polygon", area.geom_type
    return area


def sink() -> Polygon:
    return room_parts()[3]


def spawn_area() -> Polygon:
    return box(*C.SPAWN_BOX)


RASTER_ORIGIN = (-5.0, -5.0)
RASTER_SHAPE = (400, 540)


@lru_cache(maxsize=None)
def obstacle_raster(name: str, include_divider: bool = True) -> np.ndarray:
    geom = walkable(name if include_divider else "none")
    ys = RASTER_ORIGIN[1] + (np.arange(RASTER_SHAPE[0]) + 0.5) * C.MAP_RES
    xs = RASTER_ORIGIN[0] + (np.arange(RASTER_SHAPE[1]) + 0.5) * C.MAP_RES
    X, Y = np.meshgrid(xs, ys)
    return (~shapely.contains_xy(geom, X, Y)).astype(np.float32)


def descriptors(name: str) -> dict:
    d = divider(name)
    if d is None:
        return dict(condition=name, area=0.0, perimeter=0.0, frontal_width=0.0, depth=0.0,
                    compactness=np.nan, convexity=np.nan, n_vertices=0, gap_to_exit=np.nan)
    minx, miny, maxx, maxy = d.bounds
    return dict(
        condition=name, area=d.area, perimeter=d.length,
        frontal_width=maxy - miny,
        depth=maxx - minx,
        compactness=4 * math.pi * d.area / d.length ** 2,
        convexity=d.area / d.convex_hull.area,
        n_vertices=len(d.exterior.coords) - 1,
        gap_to_exit=C.ROOM_W - maxx,
    )
