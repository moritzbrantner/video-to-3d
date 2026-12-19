"""Pack a native surface GLB and its source camera path into an editable Blender scene."""
import argparse
import json
import math
import os
from pathlib import Path
import struct
import sys
import tempfile

import bpy
from mathutils import Matrix, Vector


def read_surface(path):
    with path.open("rb") as stream:
        magic, version, size, length, kind = struct.unpack("<4s4I", stream.read(20))
        if (magic, version, size, kind) != (b"glTF", 2, path.stat().st_size, 0x4E4F534A):
            raise ValueError("expected a binary glTF surface")
        document = json.loads(stream.read(length))
    meta = document["asset"]["extras"]["video_to_3d"]
    outlines = (meta.get("schema") == "video-to-3d/mask-outlines"
                and meta["provider"]["id"] == "mask-depth-outline"
                and meta["provider"]["class"] == "generative_completion")
    if not outlines and meta["provider"]["class"] not in {"learned_multi_view", "geometric_multi_view"}:
        raise ValueError("expected a native multi-view surface")
    lens = meta["calibration"]
    width, height = lens["source_image_size"]
    if not all(math.isfinite(x) and x > 0 for x in (width, height, lens["focal_pixels"])):
        raise ValueError("invalid surface calibration")
    if outlines:
        return meta, meta["initial_frame"]
    references = [m["extras"]["video_to_3d"] for m in document["materials"]]
    textured = [r for r in references if "reference_frame" in r]
    return meta, max(textured, key=lambda r: r["triangles"])["reference_frame"]


def add_camera(scene, meta, initial):
    lens = meta["calibration"]
    width, height = lens["source_image_size"]
    scene.render.resolution_x, scene.render.resolution_y = width, height
    scene.render.resolution_percentage = 100
    data = bpy.data.cameras.new("Source camera")
    data.sensor_fit = "HORIZONTAL"
    data.lens = lens["focal_pixels"] * data.sensor_width / width
    data.clip_start = 0.001
    data.clip_end = 10000
    camera = bpy.data.objects.new(data.name, data)
    scene.collection.objects.link(camera)
    scene.camera = camera
    camera.rotation_mode = "QUATERNION"
    # Solver world Y down, Z forward. The glTF importer has already rotated
    # the exported surface into Blender's Z-up coordinate system.
    basis = Matrix(((1, 0, 0), (0, 0, 1), (0, -1, 0)))
    poses = sorted(meta["accepted_camera_evidence"], key=lambda p: p["frame_index"])
    previous = None
    for pose in poses:
        frame = pose["frame_index"] + 1
        inverse = Matrix([pose["rotation"][i:i+3] for i in (0, 3, 6)]).transposed()
        orientation = (basis @ inverse @ Matrix.Diagonal((1, -1, -1))).to_quaternion()
        if previous is not None:
            orientation.make_compatible(previous)
        previous = orientation.copy()
        camera.rotation_quaternion = orientation
        camera.location = basis @ inverse @ -Vector(pose["translation"])
        for prop in ("location", "rotation_quaternion"):
            camera.keyframe_insert(data_path=prop, frame=frame)
    scene.frame_start = poses[0]["frame_index"] + 1
    scene.frame_end = poses[-1]["frame_index"] + 1
    scene.frame_set(min(poses, key=lambda p: abs(p["frame_index"] - initial))["frame_index"] + 1)


def pack(path, destination, frame):
    if destination.exists() or destination.suffix != ".blend":
        raise ValueError("choose a new .blend destination")
    meta, strongest = read_surface(path)
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.import_scene.gltf(filepath=str(path))
    scene = bpy.context.scene
    meshes = [obj for obj in scene.objects if obj.type == "MESH"]
    if sum(len(obj.data.polygons) for obj in meshes) != meta["triangles"]:
        raise ValueError("imported surface face count differs from the export")
    for obj in meshes:
        role = obj.get("video_to_3d", {}).get("role")
        if role in {"segmented_surface", "observed_object_surface", "learned_object_surface", "catalog_object_surface"}:
            if obj.data.users != 1 or obj.parent:
                raise ValueError("expected an independent object mesh")
            center = sum((Vector(c) for c in obj.bound_box), Vector()) / 8
            children = [(child, child.matrix_world.copy()) for child in obj.children]
            obj.data.transform(Matrix.Translation(-center))
            obj.matrix_world = obj.matrix_world @ Matrix.Translation(center)
            if children:
                bpy.context.view_layer.update()
                for child, world in children:
                    child.matrix_world = world
    outlines = meta.get("schema") == "video-to-3d/mask-outlines"
    if outlines:
        scene["outline_review_required"] = True
        scene["generated_triangles"] = meta["triangles"]
    scene["reconstruction_provider"] = meta["provider"]["id"]
    scene["geometry_origin"] = meta.get("geometry_origin", meta["provider"]["class"])
    if "catalog" in meta:
        scene["catalog_review_required"] = True
        scene["generated_triangles"] = meta["catalog"]["generated_triangles"]
    scene["reconstruction_version"] = meta["provider"]["version"] or ""
    scene["scale"] = str(meta["scale"])
    add_camera(scene, meta, strongest if frame is None else frame)
    for screen in bpy.data.screens:
        for area in screen.areas:
            if area.type == "VIEW_3D":
                view = area.spaces.active
                view.region_3d.view_perspective = "CAMERA"
                view.shading.color_type = "VERTEX" if outlines else "TEXTURE"
                view.shading.light = "FLAT"
                view.overlay.show_overlays = False
    bpy.ops.object.select_all(action="DESELECT")
    bpy.ops.file.pack_all()
    with tempfile.TemporaryDirectory(dir=destination.parent) as temp:
        partial = Path(temp) / destination.name
        bpy.ops.wm.save_as_mainfile(filepath=str(partial), copy=True)
        os.link(partial, destination)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("surface", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--frame", type=int, help="nearest sampled frame index, zero based")
    args = parser.parse_args(sys.argv[sys.argv.index("--") + 1:])
    pack(args.surface.resolve(), args.output.absolute(), args.frame)
