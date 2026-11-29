"""Showcase cameras, lights (Yuzuha reference setup), and 3-layer looping scrolling background builder."""
import math
from pathlib import Path

import bpy
from mathutils import Matrix, Vector

from . import detect, lighting

BG_ASSETS_DIR = Path(__file__).with_name("assets") / "background"
SCROLL_GROUP_NAME = "ZZZ_Shader_ScrollingBG"
CAM_FULL_NAME = "ZZZ_Showcase_Cam"
CAM_CLOSE_NAME = "ZZZ_Closeup_Cam"
HAIR_SHADOW_LIGHT_NAME = "ZZZ_HairShadowLight"

# Exact verified ZZZ RoleSelectPageV2 / Yuzuha reference scrolling layout constants
_COS15 = math.cos(math.radians(15.0))
_SIN15 = math.sin(math.radians(15.0))
_SPEED_PX_S = -29.9951171875
_ROWS = (
    # (label, img_file, phase_at_zero, period, width, low, height)
    ("large", "large.png", 5947.736328125, 6234.0, 6144.0, 174.4005126953125, 1075.2000732421875),
    ("small", "small.png", 1559.695068359375, 4232.0, 4112.00048828125, -160.00030517578125, 256.0),
    ("large", "large.png", 3866.8724365234375, 6234.0, 6144.0, -1317.599853515625, 1075.2000732421875),
)


def _visible_character_bbox(meshes):
    deps = bpy.context.evaluated_depsgraph_get()
    pts = []
    for ob in meshes:
        if ob.type != "MESH" or ob.hide_render or ob.hide_viewport:
            continue
        low = ob.name.lower()
        if "hairshadow" in low or "weapon" in low or "phone" in low:
            continue
        ev = ob.evaluated_get(deps)
        if len(ev.data.vertices) == 0:
            continue
        for corner in ev.bound_box:
            pts.append(ev.matrix_world @ Vector(corner))
    if not pts:
        return Vector((-0.3, -0.2, 0.0)), Vector((0.3, 0.2, 1.65))
    min_v = Vector((min(p.x for p in pts), min(p.y for p in pts), min(p.z for p in pts)))
    max_v = Vector((max(p.x for p in pts), max(p.y for p in pts), max(p.z for p in pts)))
    return min_v, max_v


def _frame_camera(cam, target_pos: Vector, distance: float, elevation_z: float, lens: float = 50.0, scale_factor: float = 1.0):
    eye = Vector((target_pos.x, target_pos.y - distance, target_pos.z + elevation_z))
    direction = (target_pos - eye).normalized()
    rot_quat = direction.to_track_quat("-Z", "Y")
    cam.matrix_world = Matrix.Translation(eye) @ rot_quat.to_matrix().to_4x4()
    cam.data.lens = lens
    cam.data.sensor_width = 36.0
    cam.data.clip_start = max(0.05 * scale_factor, 0.01)
    cam.data.clip_end = max(100.0 * scale_factor, 100.0)


def _ensure_camera(scene, name: str):
    cam = bpy.data.objects.get(name)
    if cam is None or cam.type != "CAMERA":
        cam_data = bpy.data.cameras.new(name)
        cam = bpy.data.objects.new(name, cam_data)
        scene.collection.objects.link(cam)
    elif cam.name not in scene.collection.objects and not any(cam.name in c.objects for c in scene.collection.children_recursive):
        scene.collection.objects.link(cam)
    return cam


def ensure_hair_shadow_light(scene, cam, face_obs, hairshadow_obs):
    """Create/update the camera-parented HairShadow spot light matching Yuzuha reference project."""
    from .engine import core

    if cam is None or not face_obs or not hairshadow_obs:
        return None

    # Clean up old duplicate HairShadow lights
    for old in [o for o in list(bpy.data.objects) if o.name.startswith("ZZZ_HairShadowLight") and o.name != HAIR_SHADOW_LIGHT_NAME]:
        bpy.data.objects.remove(old, do_unlink=True)

    hl = bpy.data.objects.get(HAIR_SHADOW_LIGHT_NAME)
    if hl is None or hl.type != "LIGHT":
        ldata = bpy.data.lights.new(HAIR_SHADOW_LIGHT_NAME, "SPOT")
        hl = bpy.data.objects.new(HAIR_SHADOW_LIGHT_NAME, ldata)
        scene.collection.objects.link(hl)

    hl.parent = cam
    hl.matrix_parent_inverse.identity()
    hl.matrix_basis.identity()
    hl.data.energy = core.HS_POWER  # 4 * pi^2 * 10 = 394.784
    hl.data.color = (1.0, 1.0, 1.0)
    hl.data.shadow_soft_size = 0.0
    hl.data.spot_size = math.radians(70.0)
    hl.data.spot_blend = 0.0
    try:
        hl.data.use_soft_falloff = False
    except AttributeError:
        pass
    hl.data.use_shadow = True

    recv = core.ll_coll("ZZZ_LL_FaceOnly", face_obs, "INCLUDE")
    block = core.ll_coll("ZZZ_LL_HairShadowCaster", hairshadow_obs, "INCLUDE")
    hl.light_linking.receiver_collection = recv
    hl.light_linking.blocker_collection = block
    return hl


def setup_showcase_cameras_and_lights(scene, arm, meshes, face_obs, hairshadow_obs, settings):
    """Automatically configure Yuzuha-reference render settings, showcase/close-up cameras,
    ZZZ_KeyLight, and ZZZ_HairShadowLight scaled to the character's bounding box.
    """
    # 1. Showcase EEVEE render defaults (matching 柚叶参考工程.blend)
    try:
        scene.render.engine = "BLENDER_EEVEE"
    except TypeError:
        scene.render.engine = "BLENDER_EEVEE_NEXT"
    scene.render.film_transparent = True
    scene.view_settings.view_transform = "Standard"
    scene.view_settings.look = "None"
    scene.view_settings.exposure = 0.0
    scene.view_settings.gamma = 1.0
    if hasattr(scene.eevee, "taa_render_samples"):
        scene.eevee.taa_render_samples = 32
    if scene.render.resolution_x == 1920 and scene.render.resolution_y == 1080:
        scene.render.resolution_x = 2560
        scene.render.resolution_y = 1440
        scene.render.resolution_percentage = 100

    # 2. Compute bounding box & scale-aware full-body + close-up showcase cameras
    min_v, max_v = _visible_character_bbox(meshes)
    height = max(max_v.z - min_v.z, 0.2)
    scale_factor = height / 1.65
    cx = (min_v.x + max_v.x) * 0.5
    cy = (min_v.y + max_v.y) * 0.5

    center_full = Vector((cx, cy, min_v.z + height * 0.50))
    target_face = Vector((cx, cy, min_v.z + height * 0.85))

    cam_full = _ensure_camera(scene, CAM_FULL_NAME)
    _frame_camera(cam_full, center_full, distance=height * 2.70, elevation_z=height * 0.012, lens=50.0, scale_factor=scale_factor)

    cam_close = _ensure_camera(scene, CAM_CLOSE_NAME)
    _frame_camera(cam_close, target_face, distance=height * 0.82, elevation_z=0.0, lens=50.0, scale_factor=scale_factor)

    scene.camera = cam_full

    # 3. Lights: Whole-body Key Sun + Camera-linked HairShadow Spot (when HairShadow exists)
    sun = lighting.apply_body_shadow(scene, settings)
    hl = ensure_hair_shadow_light(scene, cam_full, face_obs, hairshadow_obs)

    return cam_full, cam_close, sun, hl


def switch_camera(scene, mode: str):
    """Switch active camera between full-body ('FULL') and close-up ('CLOSEUP'),
    keeping ZZZ_HairShadowLight parented to the active camera.
    """
    name = CAM_CLOSE_NAME if mode == "CLOSEUP" else CAM_FULL_NAME
    cam = bpy.data.objects.get(name)
    if cam is None or cam.type != "CAMERA":
        return None
    scene.camera = cam
    hl = bpy.data.objects.get(HAIR_SHADOW_LIGHT_NAME)
    if hl is not None:
        hl.parent = cam
        hl.matrix_parent_inverse.identity()
        hl.matrix_basis.identity()
    scene.update_tag()
    return cam


def _load_bg_image(filename: str, colorspace: str):
    path = BG_ASSETS_DIR / filename
    if not path.is_file():
        raise FileNotFoundError(f"内置循环背景素材缺失: {path}")
    tag = f"zzz_bg_{filename}"
    for im in bpy.data.images:
        if im.get("zzz_bg_tag") == tag and im.packed_file:
            im.colorspace_settings.name = colorspace
            return im
    im = bpy.data.images.load(str(path), check_existing=False)
    im.name = f"ZZZ_BG_{filename}"
    im["zzz_bg_tag"] = tag
    im.colorspace_settings.name = colorspace
    im.pack()
    return im


def build_scrolling_background_group(scene):
    """Build the exact Yuzuha-reference 3-layer 15-degree infinite scrolling background compositor group.
    Preserves premultiplied character + additive Bloom halo over the animated background.
    """
    if SCROLL_GROUP_NAME in bpy.data.node_groups:
        bpy.data.node_groups.remove(bpy.data.node_groups[SCROLL_GROUP_NAME])

    ng = bpy.data.node_groups.new(SCROLL_GROUP_NAME, "CompositorNodeTree")
    ng.interface.new_socket(name="Preview", in_out="OUTPUT", socket_type="NodeSocketColor")
    ng.interface.new_socket(name="Character and Bloom", in_out="INPUT", socket_type="NodeSocketColor")
    ng.interface.new_socket(name="滚动速度", in_out="INPUT", socket_type="NodeSocketFloat")

    N, L = ng.nodes, ng.links
    gin = N.new("NodeGroupInput")
    gin.location = (-1200, 0)
    gout = N.new("NodeGroupOutput")
    gout.location = (1100, 0)

    def _m(op, a, b, loc=(0, 0)):
        n = N.new("ShaderNodeMath")
        n.operation = op
        n.location = loc
        for i, v in enumerate((a, b)):
            if isinstance(v, (int, float)):
                n.inputs[i].default_value = float(v)
            else:
                L.new(v, n.inputs[i])
        return n.outputs[0]

    # Normalized screen coordinates -> centered 1920x1080 -> rotated 15 deg
    ic = N.new("CompositorNodeImageCoordinates")
    ic.label = "Screen coordinates"
    ic.location = (-980, 260)
    L.new(gin.outputs["Character and Bloom"], ic.inputs["Image"])

    sep = N.new("ShaderNodeSeparateXYZ")
    sep.location = (-780, 260)
    L.new(ic.outputs["Normalized"], sep.inputs["Vector"])

    sx = _m("MULTIPLY", _m("SUBTRACT", sep.outputs["X"], 0.5, (-600, 360)), 1920.0, (-440, 360))
    sy = _m("MULTIPLY", _m("SUBTRACT", sep.outputs["Y"], 0.5, (-600, 220)), 1080.0, (-440, 220))

    rx = _m("ADD", _m("MULTIPLY", sx, _COS15, (-260, 400)), _m("MULTIPLY", sy, _SIN15, (-260, 280)), (-80, 340))
    ry = _m("SUBTRACT", _m("MULTIPLY", sy, _COS15, (-260, 140)), _m("MULTIPLY", sx, _SIN15, (-260, 20)), (-80, 80))

    # Timeline seconds driven by scene frame/fps, scaled by user speed slider
    t_val = N.new("ShaderNodeValue")
    t_val.label = "Timeline seconds"
    t_val.location = (-440, -180)
    drv = t_val.outputs[0].driver_add("default_value").driver
    drv.type = "SCRIPTED"
    for vname, dpath in (("fps", "render.fps"), ("base", "render.fps_base"), ("start", "frame_start")):
        v = drv.variables.new()
        v.name = vname
        v.targets[0].id_type = "SCENE"
        v.targets[0].id = scene
        v.targets[0].data_path = dpath
    drv.expression = "(frame-start)*base/fps"

    t_eff = _m("MULTIPLY", t_val.outputs[0], gin.outputs["滚动速度"], (-240, -180))

    # Sample the 3 infinite-scrolling rows (top large, middle small, bottom large)
    row_outs = []
    for idx, (lbl, fname, phase0, period, width, low, height) in enumerate(_ROWS):
        y_off = 320 - idx * 320
        shift = _m("ADD", phase0, _m("MULTIPLY", t_eff, _SPEED_PX_S, (80, y_off)), (220, y_off))
        u_coord = _m("DIVIDE", _m("FLOORED_MODULO", _m("SUBTRACT", rx, shift, (340, y_off)), period, (460, y_off)), width, (580, y_off))
        v_coord = _m("SUBTRACT", 1.0, _m("DIVIDE", _m("SUBTRACT", ry, low, (340, y_off - 120)), height, (460, y_off - 120)), (580, y_off - 120))

        cuv = N.new("ShaderNodeCombineXYZ")
        cuv.location = (700, y_off)
        L.new(u_coord, cuv.inputs["X"])
        L.new(v_coord, cuv.inputs["Y"])
        cuv.inputs["Z"].default_value = 1.0

        im_node = N.new("CompositorNodeImage")
        im_node.label = lbl
        im_node.image = _load_bg_image(fname, "Non-Color")
        im_node.location = (700, y_off - 140)

        muv = N.new("CompositorNodeMapUV")
        muv.location = (860, y_off)
        muv.inputs["Interpolation"].default_value = "Bilinear"
        muv.inputs["Extension X"].default_value = "Clip"
        muv.inputs["Extension Y"].default_value = "Clip"
        L.new(im_node.outputs["Image"], muv.inputs["Image"])
        L.new(cuv.outputs["Vector"], muv.inputs["UV"])
        row_outs.append(muv.outputs["Image"])

    rows_sum = _m("ADD", _m("ADD", row_outs[0], row_outs[1], (520, -480)), row_outs[2], (660, -480))

    # Screen shade gradient / vignette
    shade_uv = N.new("ShaderNodeCombineXYZ")
    shade_uv.location = (420, -680)
    L.new(sep.outputs["X"], shade_uv.inputs["X"])
    L.new(sep.outputs["Y"], shade_uv.inputs["Y"])
    shade_uv.inputs["Z"].default_value = 1.0

    shade_im = N.new("CompositorNodeImage")
    shade_im.label = "screen_shade"
    shade_im.image = _load_bg_image("screen_shade.png", "sRGB")
    shade_im.location = (420, -820)

    shade_map = N.new("CompositorNodeMapUV")
    shade_map.location = (600, -700)
    shade_map.inputs["Interpolation"].default_value = "Bilinear"
    shade_map.inputs["Extension X"].default_value = "Clip"
    shade_map.inputs["Extension Y"].default_value = "Clip"
    L.new(shade_im.outputs["Image"], shade_map.inputs["Image"])
    L.new(shade_uv.outputs["Vector"], shade_map.inputs["UV"])

    bg_val = _m("MULTIPLY", rows_sum, shade_map.outputs["Image"], (780, -560))

    # Premultiplied-preserving over composite: final = Character_and_Bloom + bg * (1 - Alpha)
    sep_col = N.new("CompositorNodeSeparateColor")
    sep_col.location = (620, -240)
    L.new(gin.outputs["Character and Bloom"], sep_col.inputs["Image"])

    inv_alpha = _m("SUBTRACT", 1.0, sep_col.outputs["Alpha"], (780, -280))

    bg_scaled = N.new("ShaderNodeVectorMath")
    bg_scaled.operation = "SCALE"
    bg_scaled.location = (880, -420)
    L.new(bg_val, bg_scaled.inputs[0])
    L.new(inv_alpha, bg_scaled.inputs["Scale"])

    add_rgb = N.new("ShaderNodeVectorMath")
    add_rgb.operation = "ADD"
    add_rgb.label = "Preserve character and halo RGB"
    add_rgb.location = (940, -120)
    L.new(gin.outputs["Character and Bloom"], add_rgb.inputs[0])
    L.new(bg_scaled.outputs["Vector"], add_rgb.inputs[1])

    sa = N.new("CompositorNodeSetAlpha")
    sa.location = (1020, 0)
    sa.inputs["Alpha"].default_value = 1.0
    sa.inputs["Type"].default_value = "Replace Alpha"
    L.new(add_rgb.outputs["Vector"], sa.inputs["Image"])
    L.new(sa.outputs["Image"], gout.inputs["Preview"])

    return ng
