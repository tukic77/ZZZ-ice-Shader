"""Whole-body shadow controller (ZZZ_KeyLight) and independent Face SDF shadow controller (ZZZ_FaceLight)."""
import math

import bpy
from mathutils import Matrix, Vector

from . import detect

FACE_LIGHT_NAME = "ZZZ_FaceLight"


def angles_to_dir(azimuth_deg: float, elevation_deg: float) -> Vector:
    """Convert intuitive character-space angles to a unit world direction vector TOWARD the light.
    azimuth_deg = 0 -> straight from front (-Y); +90 -> camera right (+X); -90 -> camera left (-X); +/-180 -> back (+Y).
    elevation_deg = 0 -> horizon; +90 -> straight above (+Z); -90 -> below (-Z).
    """
    az = math.radians(float(azimuth_deg))
    el = math.radians(float(elevation_deg))
    ce = math.cos(el)
    x = math.sin(az) * ce
    y = -math.cos(az) * ce
    z = math.sin(el)
    v = Vector((x, y, z))
    return v.normalized() if v.length > 1e-6 else Vector((0.0, -1.0, 0.3)).normalized()


def dir_to_angles(direction) -> tuple:
    """Inverse of angles_to_dir -> (azimuth_deg, elevation_deg)."""
    v = Vector(direction)
    if v.length < 1e-6:
        return 0.0, 20.0
    v.normalize()
    el = math.degrees(math.asin(max(-1.0, min(1.0, v.z))))
    az = math.degrees(math.atan2(v.x, -v.y))
    return az, el


def ensure_face_light(scene, direction=None, arm=None):
    """Create or update the dedicated ZZZ_FaceLight controller object (whose local +Z points toward the light)."""
    fl = bpy.data.objects.get(FACE_LIGHT_NAME)
    if fl is None:
        fl = bpy.data.objects.new(FACE_LIGHT_NAME, None)
        scene.collection.objects.link(fl)
    fl.empty_display_type = "SINGLE_ARROW"
    fl.empty_display_size = 0.35
    fl.hide_render = True
    fl.parent = None

    # Place near character head for convenient 3D viewport manipulation
    if arm is not None and fl.location.length < 1e-4:
        fl.location = arm.matrix_world @ Vector((0.0, -0.35, 1.45))

    if direction is not None:
        d = Vector(direction).normalized()
        rot = d.to_track_quat("Z", "Y").to_matrix().to_4x4()
        loc = fl.location.copy()
        fl.matrix_world = Matrix.Translation(loc) @ rot
    return fl


def _set_gn_input(md, ident, value):
    props = getattr(md, "properties", None)
    if props is not None and hasattr(props, "inputs"):
        getattr(props.inputs, ident).value = value
    else:
        md[ident] = value


def _rebind_face_vectors_sun(scene, sun_obj, arm=None):
    """Point every ZZZ_FaceVectors modifier on the character's meshes to sun_obj (either ZZZ_KeyLight or ZZZ_FaceLight)."""
    targets = detect.get_armature_meshes(arm) if arm is not None else [o for o in scene.objects if o.type == "MESH"]
    updated = 0
    for ob in targets:
        for md in ob.modifiers:
            if md.type == "NODES" and md.name.startswith("ZZZ_FaceVectors") and md.node_group:
                for item in md.node_group.interface.items_tree:
                    if getattr(item, "in_out", "") == "INPUT" and item.name == "Sun":
                        _set_gn_input(md, item.identifier, sun_obj)
                        updated += 1
                        break
        ob.data.update()
    return updated


def apply_body_shadow(scene, settings):
    """Update whole-body shadow light direction (ZZZ_KeyLight + shader zzz_key_input nodes)."""
    d = angles_to_dir(settings.body_shadow_azimuth, settings.body_shadow_elevation)
    try:
        from .engine import character
        sun = character.ensure_key_light(scene, tuple(d))
    except Exception:
        sun = bpy.data.objects.get("ZZZ_KeyLight")
        if sun is None:
            sun = bpy.data.objects.new("ZZZ_KeyLight", bpy.data.lights.new("ZZZ_KeyLight", "SUN"))
            scene.collection.objects.link(sun)
        sun.matrix_world = d.to_track_quat("Z", "Y").to_matrix().to_4x4()

    # Keep face shadow coupled when separate face light is OFF
    if not settings.use_separate_face_light:
        _rebind_face_vectors_sun(scene, sun, settings.target_armature)
    scene.update_tag()
    return sun


def apply_face_shadow(scene, settings):
    """Update independent Face SDF shadow controller (ZZZ_FaceLight) or re-link to ZZZ_KeyLight."""
    arm = settings.target_armature
    if settings.use_separate_face_light:
        d = angles_to_dir(settings.face_shadow_azimuth, settings.face_shadow_elevation)
        fl = ensure_face_light(scene, d, arm=arm)
        _rebind_face_vectors_sun(scene, fl, arm)
        scene.update_tag()
        return fl
    else:
        sun = bpy.data.objects.get("ZZZ_KeyLight") or apply_body_shadow(scene, settings)
        _rebind_face_vectors_sun(scene, sun, arm)
        scene.update_tag()
        return sun


def sync_angles_from_3d_controllers(scene, settings):
    """Read back current 3D viewport rotations of ZZZ_KeyLight and ZZZ_FaceLight into N-panel sliders."""
    sun = bpy.data.objects.get("ZZZ_KeyLight")
    if sun is not None:
        d = (sun.matrix_world.to_3x3() @ Vector((0.0, 0.0, 1.0))).normalized()
        az, el = dir_to_angles(d)
        settings.body_shadow_azimuth = az
        settings.body_shadow_elevation = el
    fl = bpy.data.objects.get(FACE_LIGHT_NAME)
    if fl is not None:
        d = (fl.matrix_world.to_3x3() @ Vector((0.0, 0.0, 1.0))).normalized()
        az, el = dir_to_angles(d)
        settings.face_shadow_azimuth = az
        settings.face_shadow_elevation = el
    return sun is not None or fl is not None
