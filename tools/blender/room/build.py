"""Generate editable assemblies, portable GLBs and matched views from reviewed placements."""
import hashlib
import json
from math import radians
from pathlib import Path
import sys

import bpy

sys.path.insert(0, str(Path(__file__).parent.resolve()))
import appliances
import envelope
import millwork
from sampled import sampled
from check_assets import check_assets
from parts import Workshop

CATALOG = {f.__name__: f for f in [
    appliances.microwave, appliances.range_cooker, appliances.refrigerator,
    sampled, millwork.display_cabinet, millwork.counter, millwork.bank, millwork.island, millwork.pendant, millwork.sideboard, millwork.bridge,
    envelope.panel, envelope.floor, envelope.slab, envelope.wall, envelope.casing, envelope.downlight,
]}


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
    roots = build(recipe, 'sha256:' + hashlib.sha256(data).hexdigest())
    if args[2] == 'export':
        write_models(roots, out)
        check_assets(Path(args[0]), out)
    else:
        import studio
        studio.render(roots, recipe, out, args[2:])


if __name__ == '__main__':
    main()
