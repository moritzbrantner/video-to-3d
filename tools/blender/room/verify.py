"""Reopen the delivered scenes and test identity, removal and independent transforms."""
import json
from pathlib import Path
import sys

import bmesh
import bpy
from mathutils import Vector


def verify_parts(root, expected):
    parts = [m for m in root.children if m.get('component') == 'segmented_part']
    if len(parts) != len(expected):
        raise ValueError(f'Unexpected part count under {root.name}')
    for part in parts:
        source = expected.pop(part['part_number'])
        center = Vector([sum(v)/len(v) for v in zip(*source['vertices'])])
        if (part.get('depth_status') != 'parallax_refined'
                or part.get('geometry_origin') != source['origin']
                or json.loads(part['surface_repair']) != source['attachment']
                or len(part.data.polygons) != len(source['faces'])
                or (part.matrix_world.translation-center).length > .0001):
            raise ValueError(f'Changed part placement, geometry or provenance under {root.name}')
        others = [(m, m.matrix_world.copy()) for m in [root, *root.children] if m != part]
        initial = part.location.copy()
        part.location += Vector((.1, 0, 0))
        bpy.context.view_layer.update()
        if (part.matrix_world.translation-center).length < .09 or any(m.matrix_world != v for m, v in others):
            raise ValueError(f'Part is not independently editable under {root.name}')
        part.location = initial
        bpy.context.view_layer.update()


def check_scene(recipe, bare):
    scene = bpy.context.scene
    shell = {s['id'] for s in recipe['objects'] if s['layer'] == 'shell'}
    objects = {s['id'] for s in recipe['objects'] if s['layer'] == 'object'}
    textured = {s['id'] for s in recipe['objects'] if (s.get('params') or {}).get('atlas')}
    backings = {s['id']: s['params']['backing'] for s in recipe['objects']
                if (s.get('params') or {}).get('backing')}
    uprights = {s['id']: s['params']['uprights'] for s in recipe['objects']
                if (s.get('params') or {}).get('uprights')}
    patches = {s['id']: s['params']['patch'] for s in recipe['objects']
               if (s.get('params') or {}).get('patch')}
    details = {row['track']: {i+1: m for i, m in enumerate(row['parts']['meshes']) if m.get('attachment')}
               for row in recipe.get('diagnostics', []) if row.get('parts')}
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
        verify_parts(obj, details.get(key, {}))
        if key in textured:
            surfaces = [m for m in obj.children if m.get('component') not in ('backing', 'upright', 'segmented_part')]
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


def verify_candidate(path, source):
    """Recheck the downloaded GLB independently of the solver's lattice."""
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.import_scene.gltf(filepath=str(path))
    root = bpy.context.scene.objects.get(path.stem)
    if not root or root.get('surface_topology') != source['topology']['status']:
        raise ValueError(f'Missing topology metadata in {path.name}')
    surfaces = [child for child in root.children if child.type == 'MESH']
    if len(surfaces) != 1 or len(surfaces[0].data.polygons) != len(source['faces']):
        raise ValueError(f'Changed candidate geometry in {path.name}')
    if root['surface_topology'] == 'unresolved':
        return
    mesh = bmesh.new()
    try:
        mesh.from_mesh(surfaces[0].data)
        if (not mesh.verts or any(not v.is_manifold for v in mesh.verts)
                or any(not e.is_contiguous for e in mesh.edges)):
            raise ValueError(f'Invalid surface connections in {path.name}')
        mesh.verts.ensure_lookup_table()
        pending = [mesh.verts[0]]
        seen = set()
        while pending:
            vertex = pending.pop()
            if vertex not in seen:
                seen.add(vertex)
                pending.extend(edge.other_vert(vertex) for edge in vertex.link_edges)
        if len(seen) != len(mesh.verts):
            raise ValueError(f'Disconnected candidate in {path.name}')
    finally:
        mesh.free()


def main():
    source, directory = map(Path, sys.argv[sys.argv.index('--')+1:])
    recipe = json.loads(source.read_text())
    for row in recipe.get('diagnostics', []):
        for i, part in enumerate(row.get('parts', {}).get('meshes', [])):
            if 'topology' in part:
                name = f"part-{row['track']}-{i + 1}"
                if not name.isascii() or not name.replace('-', '').isalnum():
                    raise ValueError('Unsafe part identifier')
                verify_candidate(directory.resolve() / 'parts' / f'{name}.glb', part)
                print(f'Validated {name}.glb')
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
