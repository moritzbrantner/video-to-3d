"""Write a standalone main file with only architecture and its lighting."""
from pathlib import Path
import sys

import bpy


def save_empty(path):
    scene = bpy.context.scene
    removed = [obj for obj in scene.objects if obj.get('layer') == 'object']
    if not removed or not any(obj.get('layer') == 'shell' for obj in scene.objects):
        raise ValueError('Expected both shell and object assemblies')
    parts = [child for obj in removed for child in obj.children_recursive]
    bpy.data.batch_remove(ids=parts + removed)
    bpy.data.orphans_purge(do_recursive=True)
    bpy.ops.wm.save_as_mainfile(filepath=str(path))


if __name__ == '__main__':
    source, destination = map(Path, sys.argv[sys.argv.index('--')+1:])
    if destination.exists():
        raise FileExistsError(destination)
    bpy.ops.wm.open_mainfile(filepath=str(source.resolve()), load_ui=False)
    save_empty(destination.resolve())
