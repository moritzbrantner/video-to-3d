"""Materialize a fitted catalog surface with locally projected appearance."""
import bpy


def sampled(w, vertices, faces, colors):
    mesh = bpy.data.meshes.new('Catalog surface')
    mesh.from_pydata(vertices, [], faces)
    mesh.update()
    colors_attr = mesh.color_attributes.new(name='Source', type='BYTE_COLOR', domain='POINT')
    for item, rgb in zip(colors_attr.data, colors, strict=True):
        item.color_srgb = tuple(channel/255 for channel in rgb) + (1.,)
    material = bpy.data.materials.new('Sampled appearance')
    material.use_nodes = True
    tree = material.node_tree
    node = tree.nodes.new('ShaderNodeVertexColor')
    node.layer_name = colors_attr.name
    tree.links.new(node.outputs['Color'], tree.nodes['Principled BSDF'].inputs['Base Color'])
    mesh.materials.append(material)
    obj = bpy.data.objects.new('Catalog shape', mesh)
    obj.parent = w.root
    bpy.context.scene.collection.objects.link(obj)
