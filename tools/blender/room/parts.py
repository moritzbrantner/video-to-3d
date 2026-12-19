"""Small-scale joinery and metalwork for reviewed, inferred catalog meshes."""
from math import cos, pi, sin

import bpy
import numpy as np
from mathutils import Vector


def texture(name, rgb, stone=False):
    """Tileable, deterministic albedo. UVs are in metres, independent of part size."""
    n = 512
    y, x = np.mgrid[:n, :n] / n
    rng = np.random.default_rng(42)

    def noise(u, v):
        grid = rng.normal(size=(v, u))
        a, b = x * u, y * v
        i, j = a.astype(int), b.astype(int)
        h, k = (i + 1) % u, (j + 1) % v
        return ((grid[j, i] * (1 - a + i) + grid[j, h] * (a - i)) * (1 - b + j)
                + (grid[k, i] * (1 - a + i) + grid[k, h] * (a - i)) * (b - j))

    if stone:
        field = .06 * noise(6, 6) + .13 * noise(30, 30) + .20 * noise(120, 120) + .23 * noise(400, 400)
        field += .38 * (noise(170, 170) > 1.) - .45 * (noise(200, 200) > 1.)
    else:
        phase = x * 53 + .7 * noise(6, 2) + .3 * noise(12, 4)
        field = (.043 * np.sin(2 * pi * phase) + .048 * noise(27, 3) + .04 * noise(140, 5)
                 + .05 * noise(330, 16) + .015 * noise(512, 512))
    rgba = np.ones((n, n, 4), dtype=np.float32)
    rgba[:, :, :3] = np.clip(np.array(rgb) * (1 + field[:, :, None]), 0, 1)
    image = bpy.data.images.new(name, n, n, alpha=False)
    image.pixels.foreach_set(rgba.ravel())
    image.pack()
    return image


def material(name, color, rough=.42, metal=0, grain=None, glow=0):
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    shader = mat.node_tree.nodes.get('Principled BSDF')
    rgb = tuple(bytes.fromhex(color))
    linear = tuple((v / 255.) ** 2.2 for v in rgb) + (1.,)
    shader.inputs['Base Color'].default_value = linear
    mat.diffuse_color = linear
    shader.inputs['Roughness'].default_value = rough
    shader.inputs['Metallic'].default_value = metal
    if glow:
        shader.inputs['Emission Color'].default_value = linear
        shader.inputs['Emission Strength'].default_value = glow
    if grain:
        node = mat.node_tree.nodes.new('ShaderNodeTexImage')
        node.image = texture(name, [v / 255 for v in rgb], grain == 'stone')
        mat.node_tree.links.new(node.outputs['Color'], shader.inputs['Base Color'])
    return mat


def finishes():
    return {
        'wood': material('Sapele • satin', '502a1d', .32, grain='wood'),
        'inset': material('Sapele • field', '582f21', .36, grain='wood'),
        'trim': material('Sapele • edge', '3d2118', .39, grain='wood'),
        'stone': material('Granite • umber', '605544', .22, grain='stone'),
        'maple': material('Butcher block', 'deb789', .35, grain='wood'),
        'steel': material('Satin nickel', 'c5c6c6', .29, .83),
        'chrome': material('Polished chrome', 'dee2e4', .16, .94),
        'black': material('Enamel', '171b20', .23, .36),
        'glass': material('Smoked glass', '202c35', .105, .52),
        'rubber': material('Shadow line', '161413', .68),
        'ring': material('Ceramic etch', '717579', .32, .52),
        'white': material('Lacquered trim', 'eee6da', .4),
        'wall': material('Mushroom paint', '80766b', .79),
        'ceiling': material('Ceiling', 'f4f0e9', .86),
        'light': material('Opal glass', 'fff1cd', .22, glow=2.1),
        'led': material('LED', '85e7dd', .32, glow=1.6),
        'sky': material('Daylight', 'd4eaff', .38, glow=2.6),
        **{f'board{i}': material(f'Oak {i}', c, .33, grain='wood')
           for i, c in enumerate(['ae6c40', 'bb7745', 'c08351', 'af6c3e', 'b97647', 'b9794c'])},
        **{f'tile{i}': material(f'Tumbled stone {i}', c, .47)
           for i, c in enumerate(['c0af99', 'd1c5b4', 'b39f89', 'd8caba', 'c4b29e'])},
    }


class Workshop:
    def __init__(self):
        self.materials = finishes()
        self.meshes = {}
        self.root = None

    def assembly(self, name, location, angle, label, provenance):
        self.root = bpy.data.objects.new(name, None)
        bpy.context.scene.collection.objects.link(self.root)
        self.root.location = location
        self.root.rotation_euler.z = angle
        self.root['description'] = label
        self.root['provenance'] = provenance
        return self.root

    def part(self, name, location, mat, key, build, bevel=0):
        if key not in self.meshes:
            mesh = bpy.data.meshes.new(name)
            build(mesh)
            mesh.materials.append(self.materials[mat])
            mesh.update()
            self.meshes[key] = mesh
        obj = bpy.data.objects.new(name, self.meshes[key])
        bpy.context.scene.collection.objects.link(obj)
        obj.parent = self.root
        obj.location = location
        if bevel:
            modifier = obj.modifiers.new('Eased edges', 'BEVEL')
            modifier.width = bevel
            modifier.segments = 3
            modifier.harden_normals = True
        return obj

    def box(self, name, center, size, mat, bevel=.002):
        a, b, c = size
        if min(size) <= 0:
            raise ValueError(f'Invalid dimensions for {name} {size}')

        def build(mesh):
            mesh.from_pydata([(i*a/2, j*b/2, k*c/2) for k in (-1, 1)
                              for i, j in [(-1, -1), (1, -1), (1, 1), (-1, 1)]], [],
                             [(3, 2, 1, 0), (4, 5, 6, 7), (0, 1, 5, 4), (1, 2, 6, 5),
                              (2, 3, 7, 6), (3, 0, 4, 7)])
            mesh.update()
            uv = mesh.uv_layers.new()
            for face in mesh.polygons:
                axes = [i for i in range(3) if abs(face.normal[i]) < .5]
                axes.sort(key=lambda i: size[i])
                for index in face.loop_indices:
                    p = mesh.vertices[mesh.loops[index].vertex_index].co
                    uv.data[index].uv = p[axes[0]] + .5, p[axes[1]] * .65 + .5

        key = ('box', mat, tuple(round(v, 5) for v in size))
        return self.part(name, center, mat, key, build, min(bevel, min(size)*.4))

    def lathe(self, name, center, profile, mat, front=False, steps=48):
        """Revolve a radius/height profile, from bottom to top."""
        def build(mesh):
            vertices = [(r*cos(i*2*pi/steps), r*sin(i*2*pi/steps), z)
                        for r, z in profile for i in range(steps)]
            last = len(vertices) - steps
            faces = [(j+i, j+(i+1) % steps, j+(i+1) % steps+steps, j+i+steps)
                     for j in range(0, last, steps) for i in range(steps)]
            faces += [tuple(reversed(range(steps))), tuple(range(last, last+steps))]
            mesh.from_pydata(vertices, [], faces)
            for p in list(mesh.polygons)[:-2]:
                p.use_smooth = True

        obj = self.part(name, center, mat, ('lathe', mat, tuple(profile), steps), build)
        if front:
            obj.rotation_euler.x = pi / 2
        return obj

    def tube(self, name, points, r, mat='chrome', closed=False):
        pts = [Vector(p) for p in points]
        base = pts[0].copy()
        pts = [p-base for p in pts]

        def build(mesh):
            vertices, faces = [], []
            n = 12
            for i, p in enumerate(pts):
                prev = pts[i-1] if i or closed else p
                nxt = pts[(i+1) % len(pts)] if i+1 < len(pts) or closed else p
                tangent = (nxt-prev).normalized()
                if not i:
                    axis = min((Vector(v) for v in [(1,0,0), (0,1,0), (0,0,1)]),
                               key=lambda v: abs(tangent.dot(v)))
                side = tangent.cross(axis).normalized()
                axis = side.cross(tangent).normalized()
                for j in range(n):
                    t = 2*pi*j/n
                    vertices.append(p + r*(cos(t)*axis + sin(t)*side))
                    if i or closed:
                        u, v = ((i-1) % len(pts))*n, i*n
                        k = (j+1) % n
                        faces.append((u+j, u+k, v+k, v+j))
            if not closed:
                faces.extend([tuple(reversed(range(n))), tuple(range(len(vertices)-n, len(vertices)))])
            mesh.from_pydata(vertices, [], faces)
            for p in mesh.polygons:
                p.use_smooth = len(p.vertices) == 4

        key = ('tube', mat, r, closed, tuple(tuple(round(v, 5) for v in p) for p in pts))
        return self.part(name, base, mat, key, build)

    def ring(self, name, center, radius, thickness, mat='ring', front=False):
        x, y, z = center
        angles = [i*2*pi/64 for i in range(64)]
        self.tube(name, [(x+radius*cos(a), y if front else y+radius*sin(a),
                          z+radius*sin(a) if front else z) for a in angles], thickness, mat, True)

    def pull(self, center, length=.126, vertical=False, r=.006):
        x, y, z = center
        points = []
        for i in range(13):
            t = i * pi/12
            offset = length * cos(t)/2
            points.append((x if vertical else x+offset, y-.031*sin(t), z+offset if vertical else z))
        self.tube('Arched pull', points, r)
