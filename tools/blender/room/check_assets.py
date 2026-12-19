"""Verify self-contained glTF assets before packaging or opening Blender."""
import hashlib
import json
from pathlib import Path
import struct
import sys


def check_glb(path, expected, identity):
    with path.open('rb') as stream:
        magic, version, size, length, kind = struct.unpack('<4sIIII', stream.read(20))
        if (magic, version, size, kind) != (b'glTF', 2, path.stat().st_size, 0x4E4F534A):
            raise ValueError(f'Invalid glTF header in {path}')
        data = json.loads(stream.read(length))
    if any('uri' in item for item in data['buffers'] + data.get('images', [])):
        raise ValueError(f'Unexpected external dependency in {path}')
    roots = [data['nodes'][i] for i in data['scenes'][data['scene']]['nodes']]
    if len(roots) != len(expected) or {r['name'] for r in roots} != expected:
        raise ValueError(f'Unexpected set of assemblies in {path}')
    for root in roots:
        if root.get('extras', {}).get('recipe_hash') != identity or not root.get('children'):
            raise ValueError(f'Missing geometry or mismatched recipe in {path}')
    if not data['meshes'] or not data['materials']:
        raise ValueError(f'No textured geometry in {path}')


def check_assets(source, directory):
    data = source.read_bytes()
    identity = 'sha256:' + hashlib.sha256(data).hexdigest()
    recipe = json.loads(data)
    shell = {s['id'] for s in recipe['objects'] if s['layer'] == 'shell'}
    objects = {s['id'] for s in recipe['objects'] if s['layer'] == 'object'}
    if not shell or not objects or len(shell | objects) != len(recipe['objects']):
        raise ValueError('Expected disjoint shell and object assemblies')
    check_glb(directory/'furnished.glb', shell | objects, identity)
    check_glb(directory/'empty.glb', shell, identity)
    for name in objects:
        if not name.isascii() or not name.replace('-', '').isalnum():
            raise ValueError('Unsafe assembly identifier')
        check_glb(directory/f'{name}.glb', {name}, identity)
    print(f'Validated {len(objects)} local assemblies and both rooms')


if __name__ == '__main__':
    check_assets(*map(Path, sys.argv[1:]))
