"""Reopen the delivered scenes and test identity, removal and independent transforms."""
import json
from pathlib import Path
import sys

import bpy
from mathutils import Vector


def check_scene(recipe, bare):
    scene = bpy.context.scene
    shell = {s['id'] for s in recipe['objects'] if s['layer'] == 'shell'}
    objects = {s['id'] for s in recipe['objects'] if s['layer'] == 'object'}
    textured = {s['id'] for s in recipe['objects'] if (s.get('params') or {}).get('atlas')}
    for key in shell | objects:
        obj = scene.objects.get(key)
        if bare and key in objects:
            if obj:
                raise ValueError(f'Empty delivery still contains {key}')
            continue
        if not obj or not obj.children or not obj.get('provenance'):
            raise ValueError(f'Missing assembly or provenance for {key}')
        if any(m.type != 'MESH' or not m.data.materials for m in obj.children):
            raise ValueError(f'Missing geometry or materials under {key}')
        if key in textured:
            for child in obj.children:
                nodes = child.data.materials[0].node_tree.nodes
                if not child.data.uv_layers or not any(
                    n.type == 'TEX_IMAGE' and n.image and n.image.packed_file for n in nodes
                ):
                    raise ValueError(f'Missing packed face texture or UVs under {key}')
    if bare:
        return
    for key in sorted(objects):
        group = scene.objects[key]
        anchor = group.children[0]
        before = anchor.matrix_world.translation.copy()
        outside = {k: scene.objects[k].children[0].matrix_world.copy() for k in shell | objects if k != key}
        offset = Vector((.1, 0, 0))
        group.location += offset
        bpy.context.view_layer.update()
        if (anchor.matrix_world.translation-before-offset).length > .0001:
            raise ValueError(f'{key} did not move with its parent')
        if any(scene.objects[k].children[0].matrix_world != value for k, value in outside.items()):
            raise ValueError(f'{key} moved another assembly')
        group.location -= offset
        bpy.context.view_layer.update()


def main():
    source, directory = map(Path, sys.argv[sys.argv.index('--')+1:])
    recipe = json.loads(source.read_text())
    for name in ['furnished', 'empty']:
        for ext in ['glb', 'blend']:
            path = str(directory.resolve() / f'{name}.{ext}')
            bpy.ops.wm.read_factory_settings(use_empty=True)
            if ext == 'glb':
                bpy.ops.import_scene.gltf(filepath=path)
            else:
                bpy.ops.wm.open_mainfile(filepath=path, load_ui=False)
            check_scene(recipe, name == 'empty')
            print(f'Validated {name}.{ext}')


if __name__ == '__main__':
    main()
