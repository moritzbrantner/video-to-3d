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
    backings = {s['id']: s['params']['backing'] for s in recipe['objects']
                if (s.get('params') or {}).get('backing')}
    uprights = {s['id']: s['params']['uprights'] for s in recipe['objects']
                if (s.get('params') or {}).get('uprights')}
    relief = {s['id']: s['params']['relief'] for s in recipe['objects']
              if (s.get('params') or {}).get('relief')}
    patches = {s['id']: s['params']['patch'] for s in recipe['objects']
               if (s.get('params') or {}).get('patch')}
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
        parts = [m for m in obj.children if m.get('component') == 'backing']
        if len(parts) != int(key in backings):
            raise ValueError(f'Unexpected backing count under {key}')
        if parts:
            spec = backings[key]
            if parts[0].get('geometry_origin') != spec['origin']:
                raise ValueError(f'Backing provenance lost under {key}')
        panels = [m for m in obj.children if m.get('component') == 'wall_patch']
        if len(panels) != int(key in patches):
            raise ValueError(f'Unexpected wall patch count under {key}')
        if panels:
            spec = patches[key]
            if (panels[0].get('geometry_origin') != spec['origin']
                    or panels[0].get('held_frame') != spec['held_frame']):
                raise ValueError(f'Wall patch provenance lost under {key}')
        posts = [m for m in obj.children if m.get('component') == 'upright']
        if len(posts) != len(uprights.get(key, [])):
            raise ValueError(f'Unexpected upright count under {key}')
        for post, source in zip(posts, uprights.get(key, []), strict=True):
            if post.get('geometry_origin') != source['origin'] or len(post.data.polygons) != len(source['faces']):
                raise ValueError(f'Changed upright geometry or provenance under {key}')
        details = sorted((m for m in obj.children if m.get('component') == 'relief'),
                         key=lambda m: m['detail_index'])
        if len(details) != len(relief.get(key, [])):
            raise ValueError(f'Unexpected relief count under {key}')
        for index, (detail, part) in enumerate(zip(details, relief.get(key, []), strict=True)):
            if (detail.get('detail_index') != index or not detail.get('depth_inferred')
                    or detail.get('geometry_origin') != part['origin']
                    or detail.get('held_frame') != part['held_frame']
                    or abs(detail.get('held_support', -1) - part['held_support']) > 1e-6
                    or len(set(part['fit_frames'])) < 3 or part['held_support'] < .72
                    or list(detail.get('fit_frames', [])) != part['fit_frames']
                    or part['held_frame'] in part['fit_frames']
                    or len(detail.data.polygons) != len(part['faces'])):
                raise ValueError(f'Changed detail or evidence under {key}')
            fit = part.get('parallax_fit')
            if (detail.get('profile_method') != ('parallax' if fit else 'proportions')
                    or detail.get('profile') != part['profile']
                    or abs(detail.get('centerline_rise', -1) - part['rise']) > 1e-6
                    or abs(detail.get('section_radius', -1) - part['radius']) > 1e-6
                    or abs(detail.get('contact_span', -1) - part['contact_span']) > 1e-6):
                raise ValueError(f'Changed detail profile under {key}')
            if fit and (list(detail.get('profile_frames', [])) != fit['frames']
                        or part['held_frame'] in fit['frames']
                        or detail.get('held_contrast_gain', 0) <= 0):
                raise ValueError(f'Invalid parallax evidence under {key}')
            before = {m: m.matrix_world.copy() for m in obj.children}
            detail.location.x += .05
            bpy.context.view_layer.update()
            if any((m.matrix_world != matrix) != (m == detail) for m, matrix in before.items()):
                raise ValueError(f'Detail is not independently editable under {key}')
            detail.location.x -= .05
            bpy.context.view_layer.update()
        if key in textured:
            surfaces = [m for m in obj.children if m.get('component') not in ('backing', 'upright', 'relief')]
            if not surfaces:
                raise ValueError(f'Missing fitted surface under {key}')
        for child in (surfaces + parts if key in textured else panels):
            nodes = child.data.materials[0].node_tree.nodes
            if not child.data.uv_layers or not any(
                n.type == 'TEX_IMAGE' and n.image and n.image.packed_file for n in nodes
            ):
                raise ValueError(f'Missing packed face texture or UVs under {key}')
    if bare:
        return
    for key in sorted(objects):
        group = scene.objects[key]
        before = [(child, child.matrix_world.translation.copy()) for child in group.children]
        outside = {k: scene.objects[k].children[0].matrix_world.copy() for k in shell | objects if k != key}
        offset = Vector((.1, 0, 0))
        group.location += offset
        bpy.context.view_layer.update()
        if any((child.matrix_world.translation-pos-offset).length > .0001 for child, pos in before):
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
