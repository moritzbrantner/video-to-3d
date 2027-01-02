"""Library generators stay closed within their bounds, and the fitter recovers known sizes from masks."""
import importlib
import importlib.util
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest

HERE = Path(__file__).resolve().parents[1] / 'generators'
LIBRARY = sorted(p.stem for p in (HERE / 'library').glob('*.py'))
sys.path[:0] = [str(HERE), str(HERE / 'library')]


def missing(*modules):
    return [m for m in modules if importlib.util.find_spec(m) is None]


@unittest.skipIf(missing('numpy'), 'numpy is not installed')
class Library(unittest.TestCase):
    def test_every_part_is_closed_and_named_at_the_defaults_and_both_bounds(self):
        import numpy as np
        for name in LIBRARY:
            generator = importlib.import_module(name)
            for column in range(3):
                with self.subTest(generator=name, column=column):
                    model = generator.build({k: v[column] for k, v in generator.PARAMETERS.items()})
                    names = [p.name for p in model.parts]
                    self.assertEqual(len(names), len(set(names)))
                    for part in model.parts:
                        self.assertTrue(np.isfinite(part.vertices).all())
                        edges = np.concatenate([part.faces[:, [a, b]] for a, b in ((0, 1), (1, 2), (2, 0))])
                        forward = sorted(map(tuple, edges))
                        # A closed, consistently wound surface uses each edge once in each direction.
                        self.assertEqual(forward, sorted((b, a) for a, b in forward), part.name)
                        self.assertEqual(len(forward), len(set(forward)), part.name)

    def test_defaults_lie_within_their_bounds(self):
        for name in LIBRARY:
            for key, (value, low, high) in importlib.import_module(name).PARAMETERS.items():
                self.assertTrue(low <= value <= high and low < high, f'{name}.{key}')


@unittest.skipIf(missing('numpy', 'numba', 'cv2', 'scipy'), 'the fitter needs its uv environment')
class Fitting(unittest.TestCase):
    def evidence(self, generator, truth):
        """Eight synthetic cameras around a known object."""
        import numpy as np
        import fit
        size = 200
        evidence = fit.Evidence.__new__(fit.Evidence)
        evidence.focal, evidence.width, evidence.height, evidence.views = 260., size, size, {}
        vertices, faces, owner = generator.build(truth).arrays()
        vertices = fit.Fitter.place(truth, vertices)
        colors = np.array([p.color for p in generator.build(truth).parts])
        evidence.landmarks = vertices[faces].mean(1)
        middle = vertices.mean(0)
        for k in range(8):
            angle = k * np.pi / 4
            eye = middle + np.array([7 * np.cos(angle), 7 * np.sin(angle), 3.5])
            forward = (middle - eye) / np.linalg.norm(middle - eye)
            right = np.cross(forward, [0, 0, 1.])
            right /= np.linalg.norm(right)
            view = dict(rotation=np.array([right, np.cross(forward, right), forward]), eye=eye,
                        known=np.ones((size, size), np.float32))
            part, _ = evidence.render(view, vertices, faces, owner)
            view['mask'] = (part >= 0).astype(np.float32)
            view['image'] = np.where(part[..., None] >= 0, colors[part], .5).astype(np.float32)
            evidence.views[k] = view
        return evidence

    def test_recovers_size_pose_and_an_unseen_silhouette(self):
        import bottle
        import fit
        truth = {k: v[0] for k, v in bottle.PARAMETERS.items()}
        truth |= dict(x=.4, y=-.3, z=.2, yaw=.5, scale=1.1, pitch=0., roll=0., depth=.7, body=3., cap_height=1.3)
        evidence = self.evidence(bottle, truth)
        fitter = fit.Fitter(bottle, evidence, [0, 1, 2, 4, 5, 6, 7], threads=2)
        values, _ = fitter.run(lambda _: None)
        found = SimpleNamespace(**dict(zip(fitter.names, values)))
        self.assertAlmostEqual(found.scale, 1.1, delta=.05)
        self.assertAlmostEqual(found.depth, .7, delta=.05)
        # A wide neck and cap continue the wall, so masks fix the total height better than its split.
        self.assertAlmostEqual((found.body + found.shoulder + found.cap_height) * found.scale, 1.1 * 4.45, delta=.03)
        self.assertGreater(fitter.scores(values, [evidence.views[3]])[0], .95)

    def test_pixels_claimed_by_another_object_do_not_count(self):
        import bottle
        import fit
        import numpy as np
        truth = {k: v[0] for k, v in bottle.PARAMETERS.items()} | dict(x=0, y=0, z=0, yaw=0, scale=1, pitch=0, roll=0)
        evidence = self.evidence(bottle, truth)
        view = evidence.views[0]
        vertices, faces, owner = bottle.build(truth).arrays()
        part, _ = evidence.render(view, vertices, faces, owner)
        view['mask'][:100] = 0
        self.assertLess(fit.Evidence.iou(view, part), .9)
        view['known'][:100] = 0
        self.assertEqual(fit.Evidence.iou(view, part), 1.)
        self.assertTrue(np.isfinite(fit.Fitter(bottle, evidence, [1, 2, 3], threads=1).cloud).all())


if __name__ == '__main__':
    unittest.main()
