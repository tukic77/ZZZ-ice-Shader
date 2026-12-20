"""One-click real-capture Compositor (Eye-Through -> Real Character LUT -> Real 4-Layer NAP Bloom -> Background)
with live non-driver socket sync for Blender 5.2.2 NPR Port.
"""
import bpy

from . import eye_pass, presets, render_passes, showcase

TREE_NAME = "ZZZ_SHADER_Compositor"
EYE_GROUP_NAME = "ZZZ_Shader_EyeThrough"
LUT_GROUP_NAME = "ZZZ_Shader_RealLUT"
BLOOM_GROUP_NAME = "ZZZ_Shader_RealBloom"

NODE_EYE = "ZZZ_NODE_EYE"
NODE_LUT = "ZZZ_NODE_LUT"
NODE_BLOOM = "ZZZ_NODE_BLOOM"
NODE_BLOOM_SW = "ZZZ_NODE_BLOOM_SW"
NODE_BG_MIX = "ZZZ_NODE_BG_MIX"
NODE_BG_DARK_SW = "ZZZ_NODE_BG_DARK_SW"
NODE_BG_SCROLL = "ZZZ_NODE_BG_SCROLL"
NODE_BG_SCROLL_SW = "ZZZ_NODE_BG_SCROLL_SW"


def has_zzz_compositor(scene) -> bool:
    tree = getattr(scene, "compositing_node_group", None)
    return tree is not None and tree.get("zzz_shader_compositor", False)


def _post_engine():
    from .engine import native_bloom, native_color
    return native_color, native_bloom


def _build_eye_group():
    if EYE_GROUP_NAME in bpy.data.node_groups:
        bpy.data.node_groups.remove(bpy.data.node_groups[EYE_GROUP_NAME])
    eg = bpy.data.node_groups.new(EYE_GROUP_NAME, "CompositorNodeTree")
    for sname, sdir, stype in [
        ("结果", "OUTPUT", "NodeSocketColor"),
        ("主画面", "INPUT", "NodeSocketColor"),
        ("主Alpha", "INPUT", "NodeSocketFloat"),
        ("头发透光", "INPUT", "NodeSocketFloat"),
        ("眼部画面", "INPUT", "NodeSocketColor"),
        ("眼睛遮罩", "INPUT", "NodeSocketFloat"),
        ("眉毛遮罩", "INPUT", "NodeSocketFloat"),
        ("启用", "INPUT", "NodeSocketFloat"),
        ("眼透强度", "INPUT", "NodeSocketFloat"),
        ("眉透强度", "INPUT", "NodeSocketFloat"),
    ]:
        eg.interface.new_socket(name=sname, in_out=sdir, socket_type=stype)

    gin = eg.nodes.new("NodeGroupInput")
    gout = eg.nodes.new("NodeGroupOutput")

    def mnode(op, a, b):
        n = eg.nodes.new("ShaderNodeMath")
        n.operation = op
        n.use_clamp = True
        eg.links.new(a, n.inputs[0])
        eg.links.new(b, n.inputs[1])
        return n.outputs[0]

    fe = mnode("MULTIPLY", gin.outputs["眼睛遮罩"], gin.outputs["眼透强度"])
    fb = mnode("MULTIPLY", gin.outputs["眉毛遮罩"], gin.outputs["眉透强度"])
    feat = mnode("MAXIMUM", fe, fb)
    mask0 = mnode("MULTIPLY", gin.outputs["头发透光"], feat)
    mask = mnode("MULTIPLY", mask0, gin.outputs["启用"])

    mx = eg.nodes.new("ShaderNodeMix")
    mx.data_type = "RGBA"
    mx.clamp_factor = True
    eg.links.new(mask, mx.inputs[0])
    eg.links.new(gin.outputs["主画面"], mx.inputs[6])
    eg.links.new(gin.outputs["眼部画面"], mx.inputs[7])

    sa = eg.nodes.new("CompositorNodeSetAlpha")
    sa.inputs["Type"].default_value = "Replace Alpha"
    eg.links.new(mx.outputs[2], sa.inputs["Image"])
    eg.links.new(gin.outputs["主Alpha"], sa.inputs["Alpha"])
    eg.links.new(sa.outputs["Image"], gout.inputs["结果"])
    return eg


def _build_lut_group(native_color, profile):
    """Build real DeferredShadingForCharacter PS26 LUT compositor group with live Strength & Exposure sockets."""
    if LUT_GROUP_NAME in bpy.data.node_groups:
        bpy.data.node_groups.remove(bpy.data.node_groups[LUT_GROUP_NAME])
    lg = bpy.data.node_groups.new(LUT_GROUP_NAME, "CompositorNodeTree")
    for sname, sdir, stype in [
        ("结果", "OUTPUT", "NodeSocketColor"),
        ("角色", "INPUT", "NodeSocketColor"),
        ("权重", "INPUT", "NodeSocketFloat"),
        ("透明度", "INPUT", "NodeSocketFloat"),
        ("强度", "INPUT", "NodeSocketFloat"),
        ("曝光", "INPUT", "NodeSocketFloat"),
    ]:
        lg.interface.new_socket(name=sname, in_out=sdir, socket_type=stype)

    gin = lg.nodes.new("NodeGroupInput")
    gout = lg.nodes.new("NodeGroupOutput")

    # Effective weight = zzz_lut_weight * LUT_Strength (when disabled, Strength is synced to 0.0)
    w_mul = lg.nodes.new("ShaderNodeMath")
    w_mul.operation = "MULTIPLY"
    w_mul.use_clamp = True
    lg.links.new(gin.outputs["权重"], w_mul.inputs[0])
    lg.links.new(gin.outputs["强度"], w_mul.inputs[1])

    grade_out = native_color.build(lg, gin.outputs["角色"], w_mul.outputs[0], gin.outputs["透明度"], profile)
    lg.links.new(grade_out, gout.inputs["结果"])

    # Wire live Exposure socket into the 3 RGB pre-log multiply nodes created by native_color.build:
    # sep = ShaderNodeSeparateXYZ linked from gin.outputs["角色"] -> 3x ShaderNodeMath(MULTIPLY, exposure * 5.55555582)
    sep_nodes = [
        n for n in lg.nodes
        if n.bl_idname == "ShaderNodeSeparateXYZ"
        and n.inputs[0].is_linked
        and n.inputs[0].links[0].from_node == gin
    ]
    if sep_nodes:
        exp_scale = lg.nodes.new("ShaderNodeMath")
        exp_scale.operation = "MULTIPLY"
        exp_scale.label = "Exposure * 5.55555582"
        lg.links.new(gin.outputs["曝光"], exp_scale.inputs[0])
        exp_scale.inputs[1].default_value = 5.55555582
        for ch_out in sep_nodes[0].outputs:
            for lk in list(ch_out.links):
                mul_n = lk.to_node
                if mul_n.bl_idname == "ShaderNodeMath" and mul_n.operation == "MULTIPLY":
                    lg.links.new(exp_scale.outputs[0], mul_n.inputs[1])

    return lg


def _build_bloom_group(scene, native_bloom, profile):
    """Build real 4-layer NAP Bloom compositor group with live Intensity, Threshold, and Prefilter Gain sockets."""
    if BLOOM_GROUP_NAME in bpy.data.node_groups:
        bpy.data.node_groups.remove(bpy.data.node_groups[BLOOM_GROUP_NAME])
    bg = bpy.data.node_groups.new(BLOOM_GROUP_NAME, "CompositorNodeTree")
    for sname, sdir, stype in [
        ("结果", "OUTPUT", "NodeSocketColor"),
        ("角色", "INPUT", "NodeSocketColor"),
        ("强度", "INPUT", "NodeSocketFloat"),
        ("阈值", "INPUT", "NodeSocketFloat"),
        ("预增益", "INPUT", "NodeSocketFloat"),
    ]:
        bg.interface.new_socket(name=sname, in_out=sdir, socket_type=stype)

    gin = bg.nodes.new("NodeGroupInput")
    gout = bg.nodes.new("NodeGroupOutput")

    # Use canonical threshold 0.45 during build so we locate the exact SUBTRACT node reliably
    build_prof = dict(profile, threshold=0.45, prefilter_gain=1.0, intensity=1.0, enabled=True)
    processed = native_bloom.build(scene, bg, gin.outputs["角色"], build_prof)
    bg.links.new(processed, gout.inputs["结果"])

    # 1. Wire live Threshold -> SUBTRACT vector (threshold, threshold, threshold)
    sub_nodes = [
        n for n in bg.nodes
        if n.bl_idname == "ShaderNodeVectorMath"
        and n.operation == "SUBTRACT"
        and not n.inputs[1].is_linked
        and abs(n.inputs[1].default_value[0] - 0.45) < 0.01
    ]
    if sub_nodes:
        thresh_node = sub_nodes[0]
        cxyz = bg.nodes.new("ShaderNodeCombineXYZ")
        cxyz.label = "Live Threshold"
        for i in range(3):
            bg.links.new(gin.outputs["阈值"], cxyz.inputs[i])
        bg.links.new(cxyz.outputs["Vector"], thresh_node.inputs[1])

        # 2. Wire live Prefilter Gain -> downstream MAXIMUM -> SCALE
        if thresh_node.outputs[0].links:
            max_node = thresh_node.outputs[0].links[0].to_node
            if max_node.outputs[0].links:
                gain_node = max_node.outputs[0].links[0].to_node
                if gain_node.bl_idname == "ShaderNodeVectorMath" and gain_node.operation == "SCALE":
                    bg.links.new(gin.outputs["预增益"], gain_node.inputs["Scale"])

    # 3. Wire live Intensity -> final 3 RGB MULTIPLY nodes before ADD
    try:
        set_alpha = gout.inputs["结果"].links[0].from_node
        sat_combine = set_alpha.inputs["Image"].links[0].from_node
        sat0 = sat_combine.inputs[0].links[0].from_node
        sep_rgb = sat0.inputs[0].links[0].from_node
        add_node = sep_rgb.inputs[0].links[0].from_node
        vec_addition = add_node.inputs[1].links[0].from_node
        for ch_idx in range(3):
            mul_node = vec_addition.inputs[ch_idx].links[0].from_node
            if mul_node.bl_idname == "ShaderNodeMath" and mul_node.operation == "MULTIPLY":
                bg.links.new(gin.outputs["强度"], mul_node.inputs[1])
    except Exception:
        pass

    return bg


def build_compositor(scene, settings, *, reuse_bloom=False):
    """Build or refresh the full ZZZ-SHADER real-capture compositor cleanly."""
    native_color, native_bloom = _post_engine()
    native_color.register_passes(scene)
    scene.render.film_transparent = True
    try:
        scene.use_nodes = True
    except Exception:
        pass

    lut_profile = presets.build_lut_profile(
        settings.lut_preset,
        bpy.path.abspath(settings.custom_lut_path) if settings.custom_lut_path else "",
        settings.lut_exposure,
        enabled=True,
    )
    native_color.validate(lut_profile)
    bloom_profile = native_bloom.validate(presets.load_bloom_profile(enabled=True))

    # Create or reuse our managed compositor node group
    tree = getattr(scene, "compositing_node_group", None)
    if tree is None or not tree.get("zzz_shader_compositor", False):
        tree = bpy.data.node_groups.get(TREE_NAME)
        if tree is None:
            tree = bpy.data.node_groups.new(TREE_NAME, "CompositorNodeTree")
        tree["zzz_shader_compositor"] = True
        scene.compositing_node_group = tree

    # Reconnecting the eye layer doesn't change the 1,000+ node Bloom graph.
    # Keep explicit compositor refreshes as a way to rebuild it from scratch.
    old_bloom = tree.nodes.get(NODE_BLOOM) if reuse_bloom else None
    cached_bloom = getattr(old_bloom, "node_tree", None)
    tree.nodes.clear()
    if not any(getattr(i, "in_out", "") == "OUTPUT" for i in tree.interface.items_tree):
        tree.interface.new_socket("Image", in_out="OUTPUT", socket_type="NodeSocketColor")

    N, L = tree.nodes, tree.links
    main_vl = scene.view_layers[0]
    rl_main = N.new("CompositorNodeRLayers")
    rl_main.scene = scene
    rl_main.layer = main_vl.name
    rl_main.label = "主视图层 (Character)"
    rl_main.location = (-700, 100)

    src = rl_main.outputs["Image"]
    alpha_sock = rl_main.outputs["Alpha"]

    # 1. Optional Eye-Through-Hair (before LUT & Bloom, matching real game order!)
    eye_vl = scene.view_layers.get(eye_pass.EYE_LAYER)
    if eye_vl is not None and "zzz_hair" in rl_main.outputs:
        rl_eye = N.new("CompositorNodeRLayers")
        rl_eye.scene = scene
        rl_eye.layer = eye_vl.name
        rl_eye.label = "眼透视图层 (ZZZ_EyePass)"
        rl_eye.location = (-700, -340)

        eg = _build_eye_group()
        eye_node = N.new("CompositorNodeGroup")
        eye_node.name = NODE_EYE
        eye_node.label = "实机眼透 / 眉透"
        eye_node.node_tree = eg
        eye_node.location = (-400, 100)
        L.new(src, eye_node.inputs["主画面"])
        L.new(alpha_sock, eye_node.inputs["主Alpha"])
        L.new(rl_main.outputs["zzz_hair"], eye_node.inputs["头发透光"])
        L.new(rl_eye.outputs["Image"], eye_node.inputs["眼部画面"])
        if "zzz_eyes" in rl_eye.outputs:
            L.new(rl_eye.outputs["zzz_eyes"], eye_node.inputs["眼睛遮罩"])
        if "zzz_brows" in rl_eye.outputs:
            L.new(rl_eye.outputs["zzz_brows"], eye_node.inputs["眉毛遮罩"])
        src = eye_node.outputs["结果"]

    # 2. Real Captured Character LUT (with live Strength & Exposure)
    lg = _build_lut_group(native_color, lut_profile)
    lut_node = N.new("CompositorNodeGroup")
    lut_node.name = NODE_LUT
    lut_node.label = "实机角色 LUT (PS26)"
    lut_node.node_tree = lg
    lut_node.location = (-130, 100)
    L.new(src, lut_node.inputs["角色"])
    if "zzz_lut_weight" in rl_main.outputs:
        L.new(rl_main.outputs["zzz_lut_weight"], lut_node.inputs["权重"])
    else:
        L.new(alpha_sock, lut_node.inputs["权重"])
    L.new(alpha_sock, lut_node.inputs["透明度"])
    src = lut_node.outputs["结果"]

    # 3. Real Captured 4-Layer NAP Bloom (with live Intensity / Threshold / Prefilter Gain + Switch)
    bg = cached_bloom or _build_bloom_group(scene, native_bloom, bloom_profile)
    bloom_node = N.new("CompositorNodeGroup")
    bloom_node.name = NODE_BLOOM
    bloom_node.label = "实机 4 层 NAP Bloom"
    bloom_node.node_tree = bg
    bloom_node.location = (150, 100)
    L.new(src, bloom_node.inputs["角色"])

    sw = N.new("CompositorNodeSwitch")
    sw.name = NODE_BLOOM_SW
    sw.label = "Bloom 开关"
    sw.location = (400, 100)
    L.new(src, sw.inputs["Off"])
    L.new(bloom_node.outputs["结果"], sw.inputs["On"])
    src = sw.outputs[0]

    # 4. Background modes: Transparent / Dark Studio / 3-Layer Looping Scrolling Showcase BG
    bg_mix = N.new("CompositorNodeAlphaOver")
    bg_mix.name = NODE_BG_MIX
    bg_mix.label = "纯色暗棚背景"
    bg_mix.location = (620, 220)
    bg_mix.inputs["Background"].default_value = (0.045, 0.050, 0.065, 1.0)
    bg_mix.inputs["Factor"].default_value = 1.0
    L.new(src, bg_mix.inputs["Foreground"])

    dark_sw = N.new("CompositorNodeSwitch")
    dark_sw.name = NODE_BG_DARK_SW
    dark_sw.label = "透明/暗棚切换"
    dark_sw.location = (820, 180)
    L.new(src, dark_sw.inputs["Off"])
    L.new(bg_mix.outputs["Image"], dark_sw.inputs["On"])

    scroll_ng = showcase.build_scrolling_background_group(scene)
    scroll_node = N.new("CompositorNodeGroup")
    scroll_node.name = NODE_BG_SCROLL
    scroll_node.label = "三层循环滚动背景"
    scroll_node.node_tree = scroll_ng
    scroll_node.location = (620, -80)
    L.new(src, scroll_node.inputs["Character and Bloom"])

    scroll_sw = N.new("CompositorNodeSwitch")
    scroll_sw.name = NODE_BG_SCROLL_SW
    scroll_sw.label = "循环背景开关"
    scroll_sw.location = (1020, 100)
    L.new(dark_sw.outputs[0], scroll_sw.inputs["Off"])
    L.new(scroll_node.outputs["Preview"], scroll_sw.inputs["On"])

    go = N.new("NodeGroupOutput")
    go.location = (1220, 100)
    L.new(scroll_sw.outputs[0], go.inputs[0])

    sync_compositor_params(scene)
    sync_eye_layer(scene)
    bg_label = " + 循环滚动背景" if settings.bg_mode == "SCROLLING_BG" else ""
    settings.last_status = "实机后处理合成器已就绪（LUT + 4层 Bloom" + (" + 眼透" if eye_vl else "") + bg_label + "）"
    return tree


def sync_lut_texture(scene):
    """Hot-swap the LUT image inside the existing compositor when user switches preset or custom path."""
    if not has_zzz_compositor(scene):
        return
    settings = scene.zzz_shader
    try:
        native_color, _ = _post_engine()
        lut_profile = presets.build_lut_profile(
            settings.lut_preset,
            bpy.path.abspath(settings.custom_lut_path) if settings.custom_lut_path else "",
            settings.lut_exposure,
            enabled=True,
        )
        im = native_color._image(lut_profile)
        lg = bpy.data.node_groups.get(LUT_GROUP_NAME)
        if lg is not None:
            for n in lg.nodes:
                if n.type == "IMAGE":
                    n.image = im
        scene.update_tag()
        settings.last_status = f"已切换 LUT: {lut_profile['scope']}"
    except Exception as exc:
        settings.last_status = f"LUT 加载失败: {exc}"


def sync_eye_layer(scene):
    if has_zzz_compositor(scene):
        node = scene.compositing_node_group.nodes.get(NODE_EYE)
        render_passes.sync_eye(scene, node, scene.zzz_shader.enable_eye_through)
    else:
        render_passes.resume_eye(scene)


def sync_compositor_params(scene):
    """Push all N-panel LUT / Bloom / Eye-Through / Background sliders directly into compositor nodes."""
    if not has_zzz_compositor(scene):
        return
    tree = scene.compositing_node_group
    s = scene.zzz_shader

    eye_node = tree.nodes.get(NODE_EYE)
    if eye_node is not None:
        eye_node.inputs["启用"].default_value = 1.0 if s.enable_eye_through else 0.0
        eye_node.inputs["眼透强度"].default_value = float(s.eye_through_strength)
        eye_node.inputs["眉透强度"].default_value = float(s.brow_through_strength)

    lut_node = tree.nodes.get(NODE_LUT)
    if lut_node is not None:
        lut_node.inputs["强度"].default_value = float(s.lut_strength) if s.enable_lut else 0.0
        lut_node.inputs["曝光"].default_value = float(s.lut_exposure)

    bloom_node = tree.nodes.get(NODE_BLOOM)
    if bloom_node is not None:
        bloom_node.inputs["强度"].default_value = float(s.bloom_intensity)
        bloom_node.inputs["阈值"].default_value = float(s.bloom_threshold)
        bloom_node.inputs["预增益"].default_value = float(s.bloom_prefilter_gain)

    sw = tree.nodes.get(NODE_BLOOM_SW)
    if sw is not None:
        sw.inputs["Switch"].default_value = bool(s.enable_bloom)

    dark_sw = tree.nodes.get(NODE_BG_DARK_SW)
    if dark_sw is not None:
        dark_sw.inputs["Switch"].default_value = (s.bg_mode == "DARK_STUDIO")

    scroll_node = tree.nodes.get(NODE_BG_SCROLL)
    if scroll_node is not None:
        scroll_node.inputs["滚动速度"].default_value = float(s.bg_scroll_speed)

    scroll_sw = tree.nodes.get(NODE_BG_SCROLL_SW)
    if scroll_sw is not None:
        scroll_sw.inputs["Switch"].default_value = (s.bg_mode == "SCROLLING_BG")

    scene.update_tag()


def remove_compositor(scene):
    """Remove the ZZZ-SHADER managed compositor cleanly."""
    render_passes.resume_eye(scene)
    if has_zzz_compositor(scene):
        tree = scene.compositing_node_group
        scene.compositing_node_group = None
        if tree and tree.users == 0:
            bpy.data.node_groups.remove(tree)
    for gname in (EYE_GROUP_NAME, LUT_GROUP_NAME, BLOOM_GROUP_NAME, showcase.SCROLL_GROUP_NAME):
        g = bpy.data.node_groups.get(gname)
        if g and g.users == 0:
            bpy.data.node_groups.remove(g)
    scene.update_tag()
