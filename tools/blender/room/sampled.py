"""Materialize a fitted surface with locally projected appearance."""
from pathlib import Path
from tempfile import TemporaryDirectory

import bpy


def projected_image(mesh, tree, atlas):
    uv = mesh.uv_layers.new(name='Source')
    for loop, point in zip(uv.data, atlas['uv'], strict=True):
        loop.uv = point
    with TemporaryDirectory() as directory:
        path = Path(directory) / 'projection.png'
        path.write_bytes(bytes(atlas['png']))
        image = bpy.data.images.load(str(path), check_existing=False)
        image.pack()
    node = tree.nodes.new('ShaderNodeTexImage')
    node.image = image
    return node


def sampled(w, vertices, faces, colors, smooth=False, atlas=None, backing=None, uprights=()):
    mesh = bpy.data.meshes.new('Sampled surface')
    mesh.from_pydata(vertices, [], faces)
    mesh.update()
    if smooth:
        mesh.polygons.foreach_set('use_smooth', [True] * len(mesh.polygons))
    material = bpy.data.materials.new('Sampled appearance')
    material.use_nodes = True
    tree = material.node_tree
    if atlas:
        node = projected_image(mesh, tree, atlas)
    else:
        colors_attr = mesh.color_attributes.new(name='Source', type='BYTE_COLOR', domain='POINT')
        for item, rgb in zip(colors_attr.data, colors, strict=True):
            item.color_srgb = tuple(channel/255 for channel in rgb) + (1.,)
        node = tree.nodes.new('ShaderNodeVertexColor')
        node.layer_name = colors_attr.name
    tree.links.new(node.outputs['Color'], tree.nodes['Principled BSDF'].inputs['Base Color'])
    mesh.materials.append(material)
    obj = bpy.data.objects.new('Sampled shape', mesh)
    obj.parent = w.root
    bpy.context.scene.collection.objects.link(obj)
    for part in uprights:
        upright = sampled(w, part['vertices'], part['faces'], part['colors'])
        upright.name = 'Inferred upright'
        upright['component'] = 'upright'
        upright['geometry_origin'] = part['origin']
    if backing:
        support = sampled(w, backing['vertices'], backing['faces'], None, atlas=backing['atlas'])
        support.name = 'Inferred backing'
        support['component'] = 'backing'
        support['geometry_origin'] = backing['origin']
        support['frame_samples'] = backing['checked']
        support['matching_samples'] = backing['matching']
    return obj
