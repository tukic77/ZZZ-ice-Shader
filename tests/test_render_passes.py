"""Run with blender -b --factory-startup --python-exit-code 1 -P tests/test_render_passes.py."""
from pathlib import Path
import sys

import bpy

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import zzz_shader
from zzz_shader import compositor, render_passes as passes


def layout(scene):
    return [[(a.name, a.type) for a in layer.aovs] for layer in scene.view_layers]


def expect_protected(scene):
    before = layout(scene)
    try:
        passes.set_layout(scene, False)
    except ValueError:
        assert layout(scene) == before
    else:
        raise AssertionError("Expected to preserve the existing render passes")


def run():
    scene = bpy.context.scene
    settings = scene.zzz_shader
    main = scene.view_layers[0]
    eye = scene.view_layers.new(passes.EYE_LAYER)
    passes.register_main(scene)
    passes.register_masks(scene, eye)
    compact = layout(scene)
    assert list(main.aovs.keys()) == ["zzz_lut_weight", "zzz_hair"]
    assert list(eye.aovs.keys()) == ["zzz_eyes", "zzz_brows"]
    tree = compositor.build_compositor(scene, settings)
    eye_node = tree.nodes[compositor.NODE_EYE]
    source = eye_node.inputs["眼部画面"].links[0].from_node

    settings.enable_eye_through = False
    assert not eye.use
    settings.enable_eye_through = True
    assert eye.use
    eye.use = False
    settings.enable_eye_through = False
    settings.enable_eye_through = True
    assert not eye.use  # Don't undo an artist's manual disable.
    eye.use = True

    extra = tree.nodes.new("CompositorNodeViewer")
    link = tree.links.new(source.outputs["Image"], extra.inputs["Image"])
    settings.enable_eye_through = False
    assert eye.use
    tree.links.remove(link)
    settings.enable_eye_through = True

    assert bpy.ops.zzz_shader.render_passes(full=True) == {"FINISHED"}
    full = layout(scene)
    assert [len(aovs) for aovs in full] == [11, 3]
    assert full[0][0] == ("zzz_rim", "COLOR")
    bpy.context.view_layer.update()
    for socket in ("眼睛遮罩", "眉毛遮罩", "头发透光"):
        assert eye_node.inputs[socket].is_linked
    assert tree.nodes[compositor.NODE_LUT].inputs["权重"].is_linked

    scene.render.image_settings.media_type = "MULTI_LAYER_IMAGE"
    expect_protected(scene)
    scene.render.image_settings.media_type = "IMAGE"
    foreign = eye.aovs.add()
    foreign.name = "user_mask"
    expect_protected(scene)
    eye.aovs.remove(foreign)

    other = bpy.data.scenes.new("Other")
    group = bpy.data.node_groups.new("Other compositor", "CompositorNodeTree")
    other.compositing_node_group = group
    layers = group.nodes.new("CompositorNodeRLayers")
    layers.scene = scene
    layers.layer = main.name
    viewer = group.nodes.new("CompositorNodeViewer")
    group.links.new(layers.outputs["zzz_rim"], viewer.inputs["Image"])
    expect_protected(scene)
    group.nodes.remove(layers)
    assert bpy.ops.zzz_shader.render_passes(full=False) == {"FINISHED"}
    assert layout(scene) == compact
    assert passes.set_layout(scene, False) == 4
    assert layout(scene) == compact

    scene.render.image_settings.media_type = "MULTI_LAYER_IMAGE"
    passes.register_main(scene)
    passes.register_masks(scene, eye)
    assert layout(scene) == full
    scene.render.image_settings.media_type = "IMAGE"
    passes.set_layout(scene, False)

    bloom = tree.nodes[compositor.NODE_BLOOM].node_tree
    compositor.build_compositor(scene, settings, reuse_bloom=True)
    assert tree.nodes[compositor.NODE_BLOOM].node_tree == bloom
    settings.enable_eye_through = False
    assert not eye.use
    compositor.remove_compositor(scene)
    assert eye.use
    print("Standalone render pass tests passed")


if __name__ == "__main__":
    zzz_shader.register()
    try:
        run()
    finally:
        zzz_shader.unregister()
