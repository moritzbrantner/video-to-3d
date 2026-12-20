"""Cycles presentation rig. The furniture never contributes to the bare-room pass."""

import bpy
from mathutils import Vector

from empty import save_empty
from parts import material


def area(name, position, target, power, size, tint=(1, 1, 1), height=None):
    data = bpy.data.lights.new(name, 'AREA')
    data.energy = power
    data.color = tint
    data.shape = 'RECTANGLE' if height else 'DISK'
    data.size = size
    if height:
        data.size_y = height
    light = bpy.data.objects.new(name, data)
    bpy.context.scene.collection.objects.link(light)
    light.location = position
    light.rotation_euler = (Vector(target)-Vector(position)).to_track_quat('-Z', 'Y').to_euler()
    return light


def setup(samples):
    scene = bpy.context.scene
    scene.render.engine = 'CYCLES'
    prefs = bpy.context.preferences.addons['cycles'].preferences
    for backend in ['OPTIX', 'CUDA']:
        try:
            prefs.compute_device_type = backend
            prefs.refresh_devices()
            if any(d.type == backend for d in prefs.devices):
                for device in prefs.devices:
                    device.use = device.type == backend
                scene.cycles.device = 'GPU'
                break
        except TypeError:
            continue
    scene.cycles.samples = samples
    scene.cycles.max_bounces = 6
    scene.cycles.use_denoising = True
    scene.cycles.denoiser = 'OPENIMAGEDENOISE'
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = 'PNG'
    scene.render.image_settings.color_mode = 'RGB'
    scene.render.film_transparent = False
    scene.render.image_settings.color_depth = '8'
    scene.world = bpy.data.worlds.new('Studio sky')
    scene.world.color = (.34, .375, .43)
    scene.view_settings.view_transform = 'AgX'
    scene.view_settings.look = 'AgX - Medium High Contrast'
    bpy.ops.object.camera_add()
    scene.camera = bpy.context.object
    scene.camera.data.clip_start = .016
    scene.camera.data.clip_end = 200
    return scene


def frame(scene, position, target, width, height, lens):
    scene.render.resolution_x = width
    scene.render.resolution_y = height
    scene.camera.location = position
    scene.camera.rotation_euler = (Vector(target) - Vector(position)).to_track_quat('-Z', 'Y').to_euler()
    scene.camera.data.lens = lens


def save(scene, out, stem):
    scene.render.filepath = str(out/f'{stem}.png')
    bpy.ops.render.render(write_still=True)


def visible(root, show):
    for part in root.children:
        part.hide_render = not show
        part.hide_viewport = not show


def room(scene, roots, recipe, out, options):
    lights = []
    for spec in recipe['lights']:
        light = area(**spec['light'])
        light['layer'] = spec['layer']
        lights.append((light, spec['layer']))
    scene.view_settings.exposure = recipe.get('exposure', 0)
    for view in recipe['views']:
        if options and view['id'] not in options:
            continue
        frame(scene, **view['camera'])
        for furnished in [True, False]:
            for root in roots.values():
                visible(root, furnished or root['layer'] == 'shell')
            for lamp, layer in lights:
                lamp.hide_render = not (furnished or layer == 'shell')
                lamp.hide_viewport = lamp.hide_render
            state = 'furnished' if furnished else 'empty'
            save(scene, out, view['id']+'-'+state)
    if not options or recipe['views'][0]['id'] in options:
        frame(scene, **recipe['views'][0]['camera'])
        for root in roots.values():
            visible(root, True)
        for lamp, _ in lights:
            lamp.hide_render = False
            lamp.hide_viewport = False
        bpy.ops.wm.save_as_mainfile(filepath=str(out/'furnished.blend'), copy=True)
        save_empty(out/'empty.blend')


def viewing_direction(span, sources, meshes):
    angle = .62 if span.z < span.x else .36
    if not sources:
        return Vector((.59, -1, angle)).normalized()
    # UV tiles follow the negative and positive sides of X, Y, Z.
    x = -1 if sources[0] is not None and sources[1] is None else 1
    y = 1 if sources[3] is not None and sources[2] is None else -1
    face_x = any(f is not None for f in sources[:2])
    face_y = any(f is not None for f in sources[2:4])
    # Show the photographed face with the most repeated details. A silhouette
    # can guide a preview even when its depth was too uncertain to attach.
    votes = [0] * 4
    for mesh in meshes:
        normal = mesh.get('parallax', {}).get('normal')
        if normal:
            for tile, component in enumerate((-normal[0], normal[0], -normal[1], normal[1])):
                if component > .9 and sources[tile] is not None:
                    votes[tile] += 1
    if max(votes) * 2 > sum(votes):
        tile = votes.index(max(votes))
        sign = 1 if tile % 2 else -1
        if tile < 2:
            return Vector((sign, .48*y, angle)).normalized()
        return Vector((.48*x, sign, angle)).normalized()
    if face_x and (not face_y or span.y > span.x):
        return Vector((x, .48*y, angle)).normalized()
    return Vector((.48*x, y, angle)).normalized()


def isolate(scene, roots, out, options, recipe):
    faces = {o['id']: o['params'].get('atlas', {}).get('primary_frames')
             for o in recipe['objects']}
    details = {row['track']: row['parts']['meshes'] for row in recipe.get('diagnostics', [])
               if row.get('parts', {}).get('meshes')}
    for root in roots.values():
        visible(root, False)
    scene.camera.data.clip_end = 800
    bpy.ops.mesh.primitive_plane_add(size=1100, location=(0, 0, -.002))
    ground = bpy.context.object
    ground.data.materials.append(material('Studio sweep', 'bcb8b1', .85))
    rig = [area('Key', (-2.4, -3.1, 4.1), (0, 0, .66), 410, 3.2, (1, .92, .82)),
           area('Rim', (1.7, 1.8, 3), (0, 0, .9), 360, 2.8, (.8, .89, 1)),
           area('Strip', (2.7, -2.3, 1.65), (0, 0, .8), 135, 1.0, height=3.1),
           area('Card', (-2.3, .7, 1.75), (0, 0, .5), 75, 1., height=2.2)]
    for key, root in roots.items():
        if root['layer'] != 'object' or (options and key not in options):
            continue
        visible(root, True)
        root.location = (0, 0, 0)
        root.rotation_euler.z = 0
        bpy.context.view_layer.update()
        corners = [child.matrix_world @ Vector(p) for child in root.children for p in child.bound_box]
        lo = Vector(tuple(map(min, zip(*corners))))
        hi = Vector(tuple(map(max, zip(*corners))))
        center = (hi+lo)/2
        span = hi-lo
        length = max(span)
        scale = 1.55/length
        root.scale *= scale
        root.location = Vector((-center.x, -center.y, -lo.z)) * scale
        target = Vector((0, 0, span.z*scale*.48))
        direction = viewing_direction(span, faces[key], details.get(key, []))
        rotation = (-direction).to_track_quat('-Z', 'Y').inverted()
        distance = 0
        for p in corners:
            local = rotation @ (p * scale + root.location - target)
            distance = max(distance, local.z+max(abs(local.x), abs(local.y))*2*61/36*1.21)
        frame(scene, target+direction*distance, target, 1040, 1040, 61)
        save(scene, out, key)
        visible(root, False)


def render(roots, recipe, out, args):
    scene = setup(int(args[1]))
    if args[0] == 'room':
        room(scene, roots, recipe, out, args[2:])
    elif args[0] == 'isolate':
        isolate(scene, roots, out, args[2:], recipe)
    else:
        raise ValueError('Expected room or isolate')
