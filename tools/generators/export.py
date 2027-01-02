"""Write a fitted generator as a .blend and a .glb with one movable object per part.

blender -b --factory-startup --python-exit-code 1 --python export.py -- FIT_JSON OUTPUT_STEM
"""
import json
from pathlib import Path
import sys

import bpy
from mathutils import Vector


def material(name, color):
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    shader = next(n for n in mat.node_tree.nodes if n.type == 'BSDF_PRINCIPLED')
    linear = (*(v / 12.92 if v <= .04045 else ((v + .055) / 1.055) ** 2.4 for v in color), 1)
    shader.inputs['Base Color'].default_value = linear
    shader.inputs['Roughness'].default_value = .4
    mat.diffuse_color = linear
    return mat


def main():
    source, stem = map(Path, sys.argv[sys.argv.index('--') + 1:])
    fit = json.loads(source.read_text())
    bpy.ops.wm.read_factory_settings(use_empty=True)
    collection = bpy.context.scene.collection
    root = bpy.data.objects.new(fit['track'], None)
    collection.objects.link(root)
    root['generator'] = fit['generator']
    root['geometry_origin'] = fit['origin']
    root['parameters'] = json.dumps(fit['parameters'])
    for part in fit['parts']:
        points = [Vector(v) for v in part['vertices']]
        center = sum(points, Vector()) / len(points)
        mesh = bpy.data.meshes.new(part['name'])
        mesh.from_pydata([v - center for v in points], [], part['faces'])
        mesh.validate()
        mesh.materials.append(material(part['name'], part['color']))
        obj = bpy.data.objects.new(part['name'], mesh)
        obj.location = center
        obj.parent = root
        obj['geometry_origin'] = fit['origin']
        collection.objects.link(obj)
    bpy.ops.wm.save_as_mainfile(filepath=str(stem.with_suffix('.blend').resolve()))
    bpy.ops.export_scene.gltf(filepath=str(stem.with_suffix('.glb').resolve()), export_format='GLB', export_extras=True)


if __name__ == '__main__':
    main()
