# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = ["numba==0.63.1", "numpy==2.2.6", "opencv-python-headless==4.12.0.88", "scipy==1.16.3"]
# ///
"""Fit a library generator to the tracked masks of a finished room run. Uses no model and no network."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import importlib
import json
from math import cos, pi, sin
from pathlib import Path
import sys

import cv2
import numba
import numpy as np
from scipy.spatial import cKDTree

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE / 'library')]

POSE = ['x', 'y', 'z', 'yaw', 'scale', 'pitch', 'roll']
SHADE = .35  # Weight of flat part colours against the outline.


@numba.njit(cache=True, nogil=True)
def raster(points, faces, owner, width, height):
    """Nearest part and inverse depth at every pixel centre. Points hold pixel x, y and depth."""
    part = np.full((height, width), -1, np.int32)
    inverse = np.zeros((height, width))
    for k in range(len(faces)):
        a, b, c = points[faces[k, 0]], points[faces[k, 1]], points[faces[k, 2]]
        if min(a[2], b[2], c[2]) <= 1e-4:
            continue
        area = (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])
        if abs(area) < 1e-9:
            continue
        x0, x1 = max(0, int(np.floor(min(a[0], b[0], c[0])))), min(width - 1, int(max(a[0], b[0], c[0])))
        y0, y1 = max(0, int(np.floor(min(a[1], b[1], c[1])))), min(height - 1, int(max(a[1], b[1], c[1])))
        for y in range(y0, y1 + 1):
            for x in range(x0, x1 + 1):
                u, v = x + .5, y + .5
                p = ((b[0] - u) * (c[1] - v) - (b[1] - v) * (c[0] - u)) / area
                q = ((c[0] - u) * (a[1] - v) - (c[1] - v) * (a[0] - u)) / area
                r = 1 - p - q
                if p < 0 or q < 0 or r < 0:
                    continue
                z = p / a[2] + q / b[2] + r / c[2]
                if z > inverse[y, x]:
                    inverse[y, x] = z
                    part[y, x] = owner[k]
    return part, inverse


def unpack(mask):
    flags = np.zeros(mask['width'] * mask['height'], bool)
    at = 0
    for i, n in enumerate(mask['counts']):
        flags[at:at + n] = i % 2
        at += n
    return flags.reshape(mask['height'], mask['width'])


def similarity(a, b):
    """Least-squares scale, rotation and shift from points a to points b."""
    p, q = a.mean(0), b.mean(0)
    u, d, v = np.linalg.svd((b - q).T @ (a - p) / len(a))
    sign = np.diag([1, 1, np.sign(np.linalg.det(u @ v))])
    r = u @ sign @ v
    s = np.trace(np.diag(d) @ sign) / ((a - p) ** 2).sum(1).mean()
    return s, r, q - s * r @ p


class Evidence:
    """Masks, pixels and cameras of one track, in the coordinates of the delivered room."""

    def __init__(self, run, layout, track, registration='registered.json', reduce=2):
        registration = json.loads((run / registration).read_text())
        inventory = json.loads((run / 'inventory.json').read_text())
        room = {c['id']: np.array(c['position']) for c in json.loads(layout.read_text())['cameras']}
        cameras = {c['frame_index']: (np.array(c['rotation']).reshape(3, 3), np.array(c['translation']))
                   for c in registration['cameras']}
        ids = sorted(room)
        s, r, t = similarity(np.array([-cameras[i][0].T @ cameras[i][1] for i in ids]), np.array([room[i] for i in ids]))
        self.to_room = s, r, t
        self.landmarks = s * np.array([p['xyz'] for p in registration['landmarks']]) @ r.T + t
        observations = {o['id']: o for o in inventory['observations']}
        own, = [t['observations'] for t in inventory['tracks'] if t['id'] == track]
        width, height = registration['width'], registration['height']
        self.focal = registration['focal_pixels'] / reduce
        self.width, self.height = width // reduce, height // reduce

        def shrink(image):
            return cv2.resize(image.astype(np.float32), (self.width, self.height), interpolation=cv2.INTER_AREA)

        self.views = {}
        for o in (observations[i] for i in own):
            frame = o['frame_index']
            if frame not in cameras or not o.get('mask'):
                continue
            # Pixels claimed by other objects may hide this one, so they say nothing about it.
            others = [unpack(q['mask']) for q in observations.values()
                      if q['frame_index'] == frame and q['id'] not in own and q.get('mask')]
            mask = unpack(o['mask'])
            hidden = np.any(others, 0) & ~mask if others else np.zeros_like(mask)
            image = np.fromfile(run / f'frames/{frame}.rgba', np.uint8).reshape(height, width, 4)
            self.views[frame] = dict(
                rotation=cameras[frame][0] @ r.T, eye=room[frame], mask=shrink(mask),
                known=(shrink(hidden) < .5).astype(np.float32), image=shrink(image[:, :, :3]) / 255)

    def project(self, view, points):
        local = (points - view['eye']) @ view['rotation'].T
        z = np.maximum(local[:, 2], 1e-6)
        return np.stack([local[:, 0] / z * self.focal + self.width / 2,
                         local[:, 1] / z * self.focal + self.height / 2, local[:, 2]], 1)

    def render(self, view, vertices, faces, owner, crop=None):
        """Part and inverse depth images of the full frame or of the (x0, y0, x1, y1) crop."""
        x, y, u, v = crop or (0, 0, self.width, self.height)
        return raster(self.project(view, vertices) - [x, y, 0], faces, owner, u - x, v - y)

    @staticmethod
    def iou(view, part):
        mask, known = view['mask'] >= .5, view['known'] > 0
        shown = (part >= 0) & known
        return float((mask & shown).sum() / max(((mask & known) | shown).sum(), 1))


def shade(image):
    """Two cues that survive changing light better than raw colour: warmth and darkness."""
    return np.stack([image[..., 0] - image[..., 2], np.minimum(image.max(-1), .6)], -1)


class Pairs:
    """Accepted points, each tied to its nearest spot on the current surface."""

    def __init__(self, cloud, vertices, faces, reach, count=20000):
        corners = vertices[faces]
        normal = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
        area = np.linalg.norm(normal, axis=1)
        rng = np.random.default_rng(0)
        face = rng.choice(len(faces), count, p=area / area.sum())
        mix = rng.dirichlet([1, 1, 1], count)
        gap, at = cKDTree(np.einsum('ijk,ij->ik', corners[face], mix)).query(cloud)
        self.cloud, self.corner, self.mix = cloud, faces[face[at]], mix[at]
        self.normal = normal[face[at]] / area[face[at]][:, None]
        # Stray points lose influence once they are further away than the reach.
        self.trust = 1 / (1 + (gap / reach) ** 2) / reach

    def residual(self, vertices):
        spot = np.einsum('ijk,ij->ik', vertices[self.corner], self.mix)
        return np.einsum('ij,ij->i', spot - self.cloud, self.normal) * self.trust


class Fitter:
    def __init__(self, generator, evidence, frames, point_share=0., threads=8):
        self.generator, self.evidence = generator, evidence
        self.views = [evidence.views[f] for f in frames]
        self.names = [*POSE, *generator.PARAMETERS]
        self.pool = ThreadPoolExecutor(threads)
        self.point_share = point_share
        self.cloud = self.object_points()
        self.crops = []
        for v in self.views:
            ys, xs = np.nonzero(v['mask'] >= .5)
            pad = int(.25 * max(np.ptp(xs), np.ptp(ys))) + 8
            self.crops.append((max(0, int(xs.min()) - pad), max(0, int(ys.min()) - pad),
                               min(evidence.width, int(xs.max()) + pad), min(evidence.height, int(ys.max()) + pad)))

    def object_points(self):
        """Accepted points that lie inside the mask in nearly every frame that could show them."""
        points, evidence = self.evidence.landmarks, self.evidence
        if self.point_share:
            # An even stride leaves the other points for an independent check.
            points = points[::round(1 / self.point_share)]
        inside, seen = np.zeros(len(points)), np.zeros(len(points))
        for v in self.views:
            x, y, z = evidence.project(v, points).T
            ok = (z > 1e-6) & (x >= 0) & (y >= 0) & (x < evidence.width) & (y < evidence.height)
            seen += ok
            inside[ok] += v['mask'][y[ok].astype(int), x[ok].astype(int)] >= .5
        return points[(seen >= min(3, len(self.views))) & (inside >= .9 * seen)]

    def solid(self, values):
        p = dict(zip(self.names, values))
        model = self.generator.build(p)
        vertices, faces, owner = model.arrays()
        return self.place(p, vertices), faces, owner, model

    @staticmethod
    def place(p, vertices):
        a, b, c = p['yaw'], p['pitch'], p['roll']
        turn = (np.array([[cos(a), -sin(a), 0], [sin(a), cos(a), 0], [0, 0, 1]])
                @ np.array([[cos(b), 0, sin(b)], [0, 1, 0], [-sin(b), 0, cos(b)]])
                @ np.array([[1, 0, 0], [0, cos(c), -sin(c)], [0, sin(c), cos(c)]]))
        return p['scale'] * vertices @ turn.T + [p['x'], p['y'], p['z']]

    @staticmethod
    def channels(view, crop, part, colors, sigma):
        x, y, u, v = crop
        window = np.s_[y:v, x:u]
        known = view['known'][window]
        shown, wanted = (part >= 0) * known, view['mask'][window] * known
        gap = (colors[part] - shade(view['image'][window])) * (shown * wanted)[..., None] * SHADE
        step = max(1, round(sigma))
        return np.concatenate([
            cv2.GaussianBlur(d.astype(np.float32), (0, 0), sigma)[::step, ::step].ravel() * step
            for d in (shown - wanted, gap[..., 0], gap[..., 1])])

    def residual(self, values, sigma, pairs=None, pull=0.):
        vertices, faces, owner, model = self.solid(values)
        colors = shade(np.array([p.color for p in model.parts], np.float32))
        rows = [self.channels(v, c, self.evidence.render(v, vertices, faces, owner, c)[0], colors, sigma)
                for v, c in zip(self.views, self.crops)]
        return np.concatenate(rows if pairs is None else [*rows, pull * pairs.residual(vertices)])

    def scores(self, values, views=None):
        vertices, faces, owner, _ = self.solid(values)
        return [self.evidence.iou(v, self.evidence.render(v, vertices, faces, owner)[0]) for v in views or self.views]

    def refine(self, values, low, high, center, active, sigma, rounds, points=False, prior=.6):
        """Damped least squares on blurred renders. The prior keeps unobserved sizes at their defaults."""
        values, span = values.copy(), high - low
        weight = np.where(np.arange(len(values)) < len(POSE), 0., prior * np.sqrt(len(self.views)))
        damping, pull, pairs = 1e-2, 0., None

        def residual(v):
            return self.residual(v, sigma, pairs, pull)

        def cost(v):
            return float((residual(v) ** 2).sum() + ((weight * (v - center) / span) ** 2).sum())

        def slope(k):
            # Steps of about one blur radius see past pixel noise.
            step = .012 * sigma ** .5 * span[k]
            up, down = values.copy(), values.copy()
            up[k], down[k] = min(high[k], values[k] + step), max(low[k], values[k] - step)
            return (residual(up) - residual(down)) * span[k] / (up[k] - down[k])

        for _ in range(rounds):
            if points:
                vertices, faces, _, _ = self.solid(values)
                pairs = Pairs(self.cloud, vertices, faces, .5 * values[POSE.index('scale')])
                if not pull:
                    # Points and images start each stage with equal say.
                    image = (self.residual(values, sigma) ** 2).sum()
                    pull = float(np.sqrt(image / max((pairs.residual(vertices) ** 2).sum(), 1e-12)))
            best = cost(values)
            j = np.stack(list(self.pool.map(slope, active)), 1)
            h = j.T @ j + np.diag(weight[active] ** 2)
            g = j.T @ residual(values) + weight[active] ** 2 * (values - center)[active] / span[active]
            improved = False
            for _ in range(6):
                trial = values.copy()
                trial[active] -= np.linalg.solve(h + damping * np.diag(np.diag(h) + 1e-6), g) * span[active]
                trial = np.clip(trial, low, high)
                value = cost(trial)
                if value < best:
                    improved = best - value > 1e-4 * best
                    values, damping = trial, damping * .3
                    break
                damping *= 4
            if not improved:
                break
        return values, cost(values)

    def run(self, log=print):
        table = self.generator.PARAMETERS
        center = np.array([0.] * len(POSE) + [v[0] for v in table.values()])
        corners = self.generator.build({k: v[0] for k, v in table.items()}).arrays()[0]
        if len(self.cloud) < 8:
            raise ValueError('Too few accepted points to start from')
        bottom, top = np.percentile(self.cloud, [2, 98], axis=0)
        reach = np.linalg.norm(top - bottom)
        scale = reach / np.linalg.norm(np.ptp(corners, axis=0))
        middle = (bottom + top) / 2
        low = np.array([*middle[:2] - reach / 2, bottom[2] - reach / 3, -9, scale * .5, -.08, -.08,
                        *(v[1] for v in table.values())])
        high = np.array([*middle[:2] + reach / 2, bottom[2] + reach / 3, 9, scale * 1.8, .08, .08,
                         *(v[2] for v in table.values())])
        own = np.append((corners.min(0) + corners.max(0))[:2] / 2, 0)
        # A round object looks the same from every side, so its direction is not a measurement.
        fixed = {'yaw'} if getattr(self.generator, 'ROUND', False) else set()
        free = np.array([k for k, name in enumerate(self.names) if name not in fixed])
        turns = 1 if fixed else 12
        starts = []
        for k in range(turns):
            yaw = k * 2 * pi / turns - pi
            start = center.copy()
            shift = self.place(dict(yaw=yaw, pitch=0, roll=0, scale=scale, x=0, y=0, z=0), own[None])[0]
            start[:5] = [*(middle - shift)[:2], bottom[2], yaw, scale]
            fitted, value = self.refine(start, low, high, center, free[free < 5], 12, 12)
            starts.append((value, k, fitted))
        _, k, values = min(starts, key=lambda s: s[:2])
        log(f'start {k}: fitting IoU {np.mean(self.scores(values)):.3f}')
        for sigma, rounds in ((10, 15), (5, 20), (2.5, 20), (1.5, 12)):
            values, _ = self.refine(values, low, high, center, free, sigma, rounds, self.point_share > 0)
            log(f'blur {sigma}: fitting IoU {np.mean(self.scores(values)):.3f}')
        return values, [n for n, v, a, b in zip(self.names, values, low, high) if min(v - a, b - v) < 1e-3 * (b - a)]


def measured_colors(fitter, values):
    """Median filmed colour of each part where the fitted object shows it inside the mask."""
    vertices, faces, owner, model = fitter.solid(values)
    samples = [[] for _ in model.parts]
    for v in fitter.views:
        part, _ = fitter.evidence.render(v, vertices, faces, owner)
        part = np.where(v['mask'] > .95, part, -1)
        for k in np.unique(part[part >= 0]):
            samples[k].append(v['image'][part == k])
    return [np.median(np.concatenate(s), 0).tolist() if sum(map(len, s)) >= 30 else list(p.color)
            for s, p in zip(samples, model.parts)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run', type=Path, help='Evidence directory of a room run')
    parser.add_argument('layout', type=Path, help='layout.json of the delivered room')
    parser.add_argument('output', type=Path, help='New JSON file')
    parser.add_argument('--registration', default='registered.json', help='Registration file in the evidence directory')
    parser.add_argument('--track', required=True)
    parser.add_argument('--generator', required=True, choices=sorted(p.stem for p in (HERE / 'library').glob('*.py')))
    parser.add_argument('--hold', type=int, nargs='+', required=True, help='Frames excluded from fitting')
    parser.add_argument('--point-share', type=float, default=0.,
                        help='Share of the accepted points that also guides the fit. Default 0, outlines and colours only.')
    args = parser.parse_args()
    if not 0 <= args.point_share <= 1:
        parser.error('Choose a point share between 0 and 1')
    evidence = Evidence(args.run, args.layout, args.track, args.registration)
    unknown = set(args.hold) - set(evidence.views)
    if unknown:
        parser.error(f'No mask of this track in frames {sorted(unknown)}')
    frames = [f for f in evidence.views if f not in args.hold]
    if len(frames) < 3:
        parser.error('Keep at least three frames for fitting')
    fitter = Fitter(importlib.import_module(args.generator), evidence, frames, args.point_share)
    values, at_limit = fitter.run(lambda s: print(s, file=sys.stderr, flush=True))
    vertices, _, _, model = fitter.solid(values)
    parts, offset = [], 0
    for part, color in zip(model.parts, measured_colors(fitter, values)):
        n = len(part.vertices)
        parts.append(dict(name=part.name, color=color, vertices=vertices[offset:offset + n].tolist(), faces=part.faces.tolist()))
        offset += n
    fitted = fitter.scores(values)
    held = fitter.scores(values, [evidence.views[f] for f in args.hold])
    scale, rotation, shift = evidence.to_room
    with args.output.open('x') as stream:
        json.dump(dict(version=1, generator=args.generator, track=args.track, origin='generative_completion',
                       point_share=args.point_share, parameters=dict(zip(fitter.names, values.tolist())),
                       at_limit=at_limit, fit_iou=dict(zip(map(str, frames), fitted)),
                       held_iou=dict(zip(map(str, args.hold), held)),
                       registration=dict(scale=scale, rotation=rotation.tolist(), translation=shift.tolist()),
                       parts=parts), stream)
    print(json.dumps(dict(fit=float(np.mean(fitted)), held=dict(zip(args.hold, held)), at_limit=at_limit)))


if __name__ == '__main__':
    main()
