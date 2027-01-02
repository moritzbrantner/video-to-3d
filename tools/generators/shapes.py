"""Closed primitives and named parts for parameterized object generators.

A generator is a module with a PARAMETERS table, {name: (default, low, high)},
and a build(p) function that returns a Model. It works in its own units with x
forward, y left, z up and the origin on the ground. It needs no Blender, so a
fitter can rebuild it thousands of times.
"""
from dataclasses import dataclass, field
from math import cos, pi, sin

import numpy as np


@dataclass
class Part:
    name: str
    color: tuple
    vertices: np.ndarray
    faces: np.ndarray


@dataclass
class Model:
    parts: list = field(default_factory=list)

    def add(self, name, color, *solids):
        """Join closed solids into one named, separately movable part."""
        vertices, faces, offset = [], [], 0
        for v, f in solids:
            vertices.append(v)
            faces.append(f + offset)
            offset += len(v)
        self.parts.append(Part(name, color, np.concatenate(vertices), np.concatenate(faces)))

    def arrays(self):
        """Vertices, faces and the part index of every face."""
        offsets = np.cumsum([0, *(len(p.vertices) for p in self.parts)])
        return (np.concatenate([p.vertices for p in self.parts]),
                np.concatenate([p.faces + o for p, o in zip(self.parts, offsets)]),
                np.repeat(np.arange(len(self.parts)), [len(p.faces) for p in self.parts]))


def loft(a, b):
    """Close the solid between two matching rings. Each ring must be star-shaped."""
    n = len(a)
    i = np.arange(n)
    j = (i + 1) % n
    vertices = np.concatenate([a, b, [a.mean(0), b.mean(0)]])
    faces = np.concatenate([
        np.stack([i, j, j + n], 1), np.stack([i, j + n, i + n], 1),
        np.stack([j, i, np.full(n, 2 * n)], 1), np.stack([i + n, j + n, np.full(n, 2 * n + 1)], 1)])
    p = vertices[faces]
    if np.einsum('ij,ij->', p[:, 0], np.cross(p[:, 1], p[:, 2])) < 0:
        faces = faces[:, ::-1]
    return vertices, faces


def box(low, high):
    (x, y, z), (u, v, w) = low, high
    ring = np.array([[x, y], [u, y], [u, v], [x, v]], float)
    return loft(np.c_[ring, np.full(4, z)], np.c_[ring, np.full(4, w)])


def plate(polygon, y0, y1):
    """Extrude an outline in the xz plane from y0 to y1."""
    polygon = np.asarray(polygon, float)
    at = [np.stack([polygon[:, 0], np.full(len(polygon), y), polygon[:, 1]], 1) for y in (y0, y1)]
    return loft(*at)


def band(outer, inner, y0, y1):
    """Extrude the strip between two matching outlines in the xz plane, such as a belt."""
    n = len(outer)
    rings = [np.stack([p[:, 0], np.full(n, y), p[:, 1]], 1)
             for p, y in ((np.asarray(outer, float), y0), (np.asarray(outer, float), y1),
                          (np.asarray(inner, float), y1), (np.asarray(inner, float), y0))]
    i = np.arange(n)
    j = (i + 1) % n
    faces = []
    for k in range(4):
        a, b = k * n, (k + 1) % 4 * n
        faces += [np.stack([i + a, j + a, j + b], 1), np.stack([i + a, j + b, i + b], 1)]
    vertices, faces = np.concatenate(rings), np.concatenate(faces)
    p = vertices[faces]
    if np.einsum('ij,ij->', p[:, 0], np.cross(p[:, 1], p[:, 2])) < 0:
        faces = faces[:, ::-1]
    return vertices, faces


def _frame(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    axis = (b - a) / max(np.linalg.norm(b - a), 1e-9)
    side = np.cross(axis, [1., 0., 0.] if abs(axis[1]) > .9 else [0., 1., 0.])
    side /= np.linalg.norm(side)
    return a, b, side, np.cross(axis, side)


def beam(a, b, width, depth):
    """Rectangular bar between two points. Width is measured along y where possible."""
    a, b, u, v = _frame(a, b)
    ring = np.array([v * s * width / 2 + u * t * depth / 2 for s, t in ((-1, -1), (1, -1), (1, 1), (-1, 1))])
    return loft(a + ring, b + ring)


def rod(a, b, radius, top=None, sides=14):
    """Cylinder, or a cone section when the second radius differs."""
    a, b, u, v = _frame(a, b)
    ring = np.array([u * cos(t) + v * sin(t) for t in np.arange(sides) * 2 * pi / sides])
    return loft(a + ring * radius, b + ring * (radius if top is None else top))


def lathe(profile, sides=40):
    """Turn a closed outline of (radius, height) pairs around z, from bottom to top."""
    t = np.arange(sides) * 2 * pi / sides
    rings = [np.stack([r * np.cos(t), r * np.sin(t), np.full(sides, z)], 1) for r, z in profile]
    vertices = np.concatenate([*rings, [[0, 0, profile[0][1]], [0, 0, profile[-1][1]]]])
    i = np.arange(sides)
    j = (i + 1) % sides
    faces = []
    for k in range(len(rings) - 1):
        a, b = k * sides, (k + 1) * sides
        faces += [np.stack([i + a, j + a, j + b], 1), np.stack([i + a, j + b, i + b], 1)]
    end = (len(rings) - 1) * sides
    faces += [np.stack([j, i, np.full(sides, len(vertices) - 2)], 1),
              np.stack([i + end, j + end, np.full(sides, len(vertices) - 1)], 1)]
    return vertices, np.concatenate(faces)


def hoop(center, normal, radius, tube, sides=28, ring=8):
    """Torus around a normal."""
    c, _, u, v = _frame(center, np.add(center, normal))
    n = np.cross(u, v)
    t = np.arange(sides) * 2 * pi / sides
    s = np.arange(ring) * 2 * pi / ring
    out = np.cos(t)[:, None] * u + np.sin(t)[:, None] * v
    vertices = (c + out[:, None] * (radius + tube * np.cos(s))[None, :, None]
                + n * (tube * np.sin(s))[None, :, None]).reshape(-1, 3)
    i, k = np.meshgrid(np.arange(sides), np.arange(ring), indexing='ij')
    a, b = i * ring + k, (i + 1) % sides * ring + k
    c0, d = (i + 1) % sides * ring + (k + 1) % ring, i * ring + (k + 1) % ring
    faces = np.concatenate([np.stack([a, b, c0], -1).reshape(-1, 3), np.stack([a, c0, d], -1).reshape(-1, 3)])
    p = vertices[faces] - c
    if np.einsum('ij,ij->', p[:, 0], np.cross(p[:, 1], p[:, 2])) < 0:
        faces = faces[:, ::-1]
    return vertices, faces
