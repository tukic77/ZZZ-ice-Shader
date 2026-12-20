"""Render passes used by the standalone compositor. No changes on file load."""
import bpy

from .engine import native_resolve

EYE_LAYER = "ZZZ_EyePass"
HAIR = {"zzz_hair": "VALUE"}
FEATURES = {"zzz_eyes": "VALUE", "zzz_brows": "VALUE"}
MASKS = {**HAIR, **FEATURES}
LUT = {"zzz_lut_weight": "VALUE"}
FULL = "zzz_shader_full_passes"
PAUSED = "zzz_shader_paused_eye_layer"


def requires_full(scene):
    tree = scene.compositing_node_group
    return (scene.render.image_settings.media_type == "MULTI_LAYER_IMAGE"
            or (tree is not None and not tree.get("zzz_shader_compositor")))


def use_full(scene):
    return scene.get(FULL, False) or requires_full(scene)


def _ensure(layer, passes):
    for name, kind in passes.items():
        if name not in layer.aovs:
            aov = layer.aovs.add()
            aov.name = name
            aov.type = kind


def _restore(layer, complete):
    # In EEVEE 5.2 appending COLOR passes after the LUT/eye VALUE passes can
    # change the rendered masks. Restore the original order before Blender
    # updates Render Layers sockets. Leave custom layouts in place.
    if (list(layer.aovs.keys()) != list(complete)
            and all(complete.get(a.name) == a.type and a.is_valid for a in layer.aovs)):
        for aov in list(layer.aovs):
            layer.aovs.remove(aov)
    _ensure(layer, complete)


def register_main(scene):
    main = scene.view_layers[0]
    if use_full(scene):
        masks = MASKS if EYE_LAYER in scene.view_layers else {}
        _restore(main, {**native_resolve.AOVS, **LUT, **masks})
    else:
        _ensure(main, LUT)


def register_masks(scene, eye):
    if use_full(scene):
        _ensure(scene.view_layers[0], MASKS)
        _restore(eye, MASKS)
    else:
        _ensure(scene.view_layers[0], HAIR)
        _ensure(eye, FEATURES)


def _render_nodes(scene, layer):
    # Include other scenes and nested compositor groups that read this scene.
    for tree in bpy.data.node_groups:
        if tree.bl_idname != "CompositorNodeTree":
            continue
        for node in tree.nodes:
            if (node.bl_idname == "CompositorNodeRLayers" and node.layer == layer.name
                    and (node.scene is None or node.scene == scene)):
                yield node


def set_layout(scene, full):
    """Explicit, undoable migration for existing standalone projects."""
    if requires_full(scene) and not full:
        raise ValueError("自定义合成器或多层 EXR 输出需要保留完整通道")
    main = scene.view_layers[0]
    eye = scene.view_layers.get(EYE_LAYER)
    if eye == main or "zzz_lut_weight" not in main.aovs:
        raise ValueError("请先生成独立版角色材质并选择正确的主视图层")

    compact_main = {**LUT, **HAIR} if eye else LUT
    full_main = {**native_resolve.AOVS, **LUT, **(MASKS if eye else {})}
    layouts = [(main, compact_main, full_main)]
    if eye:
        layouts.append((eye, FEATURES, MASKS))

    # Preflight both layers before touching either. Never rewrite custom AOVs.
    for layer, compact, complete in layouts:
        if any(complete.get(a.name) != a.type or not a.is_valid for a in layer.aovs):
            raise ValueError(f"{layer.name} 含自定义或冲突的 AOV，已保留现有配置")
        if not full:
            for node in _render_nodes(scene, layer):
                for output in node.outputs:
                    if output.is_linked and output.name in complete and output.name not in compact:
                        raise ValueError(f"{layer.name} 的 {output.name} 仍被合成器使用，已保留")

    for layer, compact, complete in layouts:
        if full:
            _restore(layer, complete)
        else:
            for aov in list(layer.aovs):
                if aov.name not in compact:
                    layer.aovs.remove(aov)
            _ensure(layer, compact)
    scene[FULL] = full
    return sum(len(layer.aovs) for layer, _, _ in layouts)


def resume_eye(scene):
    eye = scene.view_layers.get(EYE_LAYER)
    if eye is not None and eye.get(PAUSED):
        eye.use = True
        del eye[PAUSED]


def sync_eye(scene, node, enabled):
    """Only resume layers we paused. Preserve external consumers and manual settings."""
    eye = scene.view_layers.get(EYE_LAYER)
    if eye is None or eye == scene.view_layers[0]:
        return
    if (enabled or node is None or use_full(scene) or node.inputs["启用"].is_linked
            or any(a.name not in MASKS for a in eye.aovs)):
        resume_eye(scene)
        return
    found = False
    for render in _render_nodes(scene, eye):
        for out in render.outputs:
            for link in out.links:
                if link.to_node != node:
                    resume_eye(scene)
                    return
                found = True
    if not found:
        resume_eye(scene)
    elif eye.use:
        eye[PAUSED] = True
        eye.use = False
