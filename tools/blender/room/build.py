"""Generate editable assemblies, portable GLBs and matched views from reviewed placements."""
import hashlib
import json
from math import radians
from pathlib import Path
import sys

import bpy
from mathutils import Matrix, Vector

sys.path.insert(0, str(Path(__file__).parent.resolve()))
import appliances
import envelope
import millwork
from sampled import sampled
from check_assets import check_assets, check_glb
from parts import Workshop

CATALOG = {f.__name__: f for f in [
    appliances.microwave, appliances.range_cooker, appliances.refrigerator,
    sampled, millwork.display_cabinet, millwork.counter, millwork.bank, millwork.island, millwork.pendant, millwork.sideboard, millwork.bridge,
    envelope.panel, envelope.floor, envelope.slab, envelope.wall, envelope.casing, envelope.downlight,
]}


def part_metadata(obj, mesh):
    evidence = mesh.get('parallax') or {}
    refined = (evidence.get('geometry') or {}).get('accepted', False)
    obj['depth_status'] = ('parallax_refined' if refined else 'flat_patch_also_fits'
                           if (mesh.get('flat') or {}).get('ambiguous') else 'unverified')
    obj['depth_evidence'] = json.dumps(evidence)
    if mesh.get('topology'):
        obj['surface_topology'] = mesh['topology']['status']
    if (mesh.get('temporal') or {}).get('accepted'):
        obj['video_mask_frames'] = mesh['temporal']['frames']
        obj['video_mask_added_pixels'] = mesh['temporal']['added']
    if (mesh.get('alignment') or {}).get('accepted'):
        obj['silhouette_scale'] = mesh['alignment']['scale']
        obj['silhouette_shift'] = mesh['alignment']['shift']
    if mesh.get('contrast_frames'):
        obj['contrast_frames'] = mesh['contrast_frames']
    obj['geometry_origin'] = mesh['origin']
    obj['held_frame'] = mesh['held_frame']
    obj['held_iou'] = mesh['held_iou']
    obj['mask_observations'] = json.dumps(mesh['observations'])
    if mesh.get('attachment'):
        obj['surface_repair'] = json.dumps(mesh['attachment'])


def build(recipe, identity):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    shop = Workshop()
    scene = bpy.context.scene
    scene['source'] = recipe['source']
    scene['assumption'] = recipe['assumption']
    roots = {}
    for spec in recipe['objects']:
        key = spec['id']
        if not key.isascii() or not key.replace('-', '').isalnum() or key in roots:
            raise ValueError(f'Bad or repeated identifier {key}')
        root = shop.assembly(key, spec['position'], radians(spec['angle']), spec['label'],
                             recipe.get('provenance', 'Reviewed catalog completion • inferred'))
        root['layer'] = spec['layer']
        if 'geometry_origin' in spec:
            root['geometry_origin'] = spec['geometry_origin']
            root['check_metric'] = spec['metric']
            root['source_label'] = spec['source_label']
        root['recipe_hash'] = identity
        root['source'] = recipe['source']
        root['assumption'] = recipe['assumption']
        if spec.get('mirror'):
            root.scale.x = -1
        CATALOG[spec['kind']](shop, **spec['params'])
        roots[key] = root
    bpy.context.view_layer.update()
    for row in recipe.get('diagnostics', []):
        for index, mesh in enumerate(row.get('parts', {}).get('meshes', [])):
            if not mesh.get('attachment'):
                continue
            root = roots[row['track']]
            shop.root = root
            center = Vector([sum(v)/len(v) for v in zip(*mesh['vertices'])])
            part = sampled(shop, mesh['vertices'], mesh['faces'], mesh['colors'], smooth=True)
            part.data.transform(Matrix.Translation(-center))
            part.matrix_basis = root.matrix_world.inverted() @ Matrix.Translation(center)
            part.name = f"Detail {index + 1} of {row['track']}"
            part['component'] = 'segmented_part'
            part['part_number'] = index + 1
            part_metadata(part, mesh)
    bpy.context.view_layer.update()
    return roots


def export(path, groups):
    for obj in bpy.context.selected_objects:
        obj.select_set(False)
    for group in groups:
        for obj in [group, *group.children]:
            obj.select_set(True)
    result = bpy.ops.export_scene.gltf(filepath=str(path), use_selection=True, export_format='GLB',
                                      export_apply=True, export_extras=True, export_yup=True,
                                      export_cameras=False, export_lights=False)
    if 'FINISHED' not in result:
        raise RuntimeError(f'GLB export failed for {path}')


def write_models(roots, out):
    shell = [r for r in roots.values() if r['layer'] == 'shell']
    export(out/'furnished.glb', roots.values())
    export(out/'empty.glb', shell)
    for key, group in roots.items():
        if group['layer'] != 'object':
            continue
        location, rotation = group.location.copy(), group.rotation_euler.copy()
        group.location = (0, 0, 0)
        group.rotation_euler.z = 0
        bpy.context.view_layer.update()
        export(out/f'{key}.glb', [group])
        group.location, group.rotation_euler = location, rotation
        bpy.context.view_layer.update()


def export_parts(recipe, out, identity):
    # Every candidate remains inspectable on its own, including any
    # independently movable parts that passed the contact checks.
    directory = out / 'parts'
    shop = Workshop()
    for row in recipe.get('diagnostics', []):
        for index, mesh in enumerate(row.get('parts', {}).get('meshes', [])):
            directory.mkdir(exist_ok=True)
            name = f"part-{row['track']}-{index + 1}"
            if not name.isascii() or not name.replace('-', '').isalnum():
                raise ValueError('Unsafe part identifier')
            center = [sum(v)/len(v) for v in zip(*mesh['vertices'])]
            root = shop.assembly(name, (0, 0, 0), 0, 'Segmented part', mesh['origin'])
            root['recipe_hash'] = identity
            root['parent_track'] = row['track']
            root['room_position'] = center
            part_metadata(root, mesh)
            part = sampled(shop, mesh['vertices'], mesh['faces'], mesh['colors'], smooth=True)
            part.location = [-v for v in center]
            bpy.context.view_layer.update()
            path = directory / f'{name}.glb'
            export(path, [root])
            check_glb(path, {name}, identity)
            bpy.data.objects.remove(part, do_unlink=True)
            bpy.data.objects.remove(root, do_unlink=True)


def main():
    args = sys.argv[sys.argv.index('--')+1:]
    data = Path(args[0]).read_bytes()
    recipe = json.loads(data)
    out = Path(args[1]).resolve()
    out.mkdir(parents=True, exist_ok=True)
    if recipe['version'] != 1:
        raise ValueError('Expected reviewed scene version 1')
    for view in recipe['views']:
        if not view['id'].isascii() or not view['id'].replace('-', '').isalnum():
            raise ValueError('Unsafe view name')
    identity = 'sha256:' + hashlib.sha256(data).hexdigest()
    roots = build(recipe, identity)
    if args[2] == 'export':
        write_models(roots, out)
        check_assets(Path(args[0]), out)
        export_parts(recipe, out, identity)
    else:
        import studio
        studio.render(roots, recipe, out, args[2:])


if __name__ == '__main__':
    main()
