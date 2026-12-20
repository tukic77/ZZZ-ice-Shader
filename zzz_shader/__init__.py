"""ZZZ-SHADER: Standalone Zenless Zone Zero character shader, eye-through, and real-capture post-process addon."""

bl_info = {
    "name": "ZZZ-SHADER (独立版)",
    "author": "ZZZ-SHADER Tooling",
    "version": (1, 4, 3),
    "blender": (5, 2, 0),
    "location": "3D View > Sidebar (N) > zzz-Ice*",
    "description": "零外部依赖独立版：选定目录一键导入 PMX/FBX 并自动匹配全部路径、离线 .blk 自动回填 UV/顶点色、一键生成实机材质/相机灯源/眼透/循环背景与 LUT+Bloom 合成器",
    "category": "Material",
}

import importlib
from . import render_passes

if "bpy" in locals():
    for _mod in (
        user_config,
        presets,
        detect,
        scanner,
        transfer,
        blk_extractor,
        importer,
        lighting,
        showcase,
        render_passes,
        eye_pass,
        compositor,
        builder,
        props,
        operators,
        ui,
    ):
        importlib.reload(_mod)
else:
    import bpy
    from . import (
        blk_extractor,
        builder,
        compositor,
        detect,
        eye_pass,
        importer,
        lighting,
        operators,
        presets,
        props,
        scanner,
        showcase,
        transfer,
        ui,
        user_config,
    )

from bpy.app.handlers import persistent
from bpy.props import PointerProperty


@persistent
def _on_load_post(_dummy):
    user_config.apply_saved_paths_to_scenes()


_CLASSES = (
    props.ZZZShaderSlotItem,
    props.ZZZShaderSettings,
    *operators.CLASSES,
    *ui.CLASSES,
)


def register():
    for cls in _CLASSES:
        bpy.utils.register_class(cls)
    bpy.types.Scene.zzz_shader = PointerProperty(type=props.ZZZShaderSettings)
    if _on_load_post not in bpy.app.handlers.load_post:
        bpy.app.handlers.load_post.append(_on_load_post)


def unregister():
    if _on_load_post in bpy.app.handlers.load_post:
        bpy.app.handlers.load_post.remove(_on_load_post)
    if hasattr(bpy.types.Scene, "zzz_shader"):
        del bpy.types.Scene.zzz_shader
    for cls in reversed(_CLASSES):
        bpy.utils.unregister_class(cls)


if __name__ == "__main__":
    register()
