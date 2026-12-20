"""Blender Operators for ZZZ-SHADER N-Panel."""
import bpy

from . import blk_extractor, builder, compositor, detect, eye_pass, importer, lighting, presets, render_passes, scanner, showcase, transfer


class ZZZSHADER_OT_pick_armature(bpy.types.Operator):
    bl_idname = "zzz_shader.pick_armature"
    bl_label = "从当前选中拾取骨骼"
    bl_description = "从当前选中的骨架或角色网格自动识别并绑定目标角色骨骼"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context):
        s = context.scene.zzz_shader
        arm = None
        for ob in context.selected_objects:
            if ob.type == "ARMATURE":
                arm = ob
                break
        if arm is None:
            for ob in context.selected_objects:
                if ob.type == "MESH":
                    a = ob.find_armature()
                    if a is not None:
                        arm = a
                        break
                    if ob.parent and ob.parent.type == "ARMATURE":
                        arm = ob.parent
                        break
        if arm is None:
            self.report({"WARNING"}, "当前选中的物体中未找到角色骨骼 (Armature)")
            return {"CANCELLED"}
        s.target_armature = arm
        fmt = detect.resolve_model_format(s)
        self.report({"INFO"}, f"已绑定骨骼 '{arm.name}' (识别为 {fmt})")
        return {"FINISHED"}


class ZZZSHADER_OT_scan_textures(bpy.types.Operator):
    bl_idname = "zzz_shader.scan_textures"
    bl_label = "自动扫描并匹配贴图"
    bl_description = "递归扫描贴图目录与材质 JSON，并自动配对目标骨骼下每个材质槽的贴图和眼透角色"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context):
        s = context.scene.zzz_shader
        try:
            matched, total = scanner.scan_character_slots(context, s)
        except Exception as exc:
            s.last_status = f"扫描失败: {exc}"
            self.report({"ERROR"}, str(exc))
            return {"CANCELLED"}
        self.report({"INFO"}, f"贴图扫描完成：{matched}/{total} 个材质已自动匹配")
        return {"FINISHED"}


class ZZZSHADER_OT_build_materials(bpy.types.Operator):
    bl_idname = "zzz_shader.build_materials"
    bl_label = "一键生成 / 更新材质"
    bl_description = "按扫描匹配清单为目标角色一键生成 ZZZ GAME 材质、描边与面部 SDF 绑定"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context):
        s = context.scene.zzz_shader
        try:
            count, summary = builder.build_character_shaders(context, s)
        except Exception as exc:
            s.last_status = f"材质生成失败: {exc}"
            self.report({"ERROR"}, str(exc))
            return {"CANCELLED"}
        self.report({"INFO"}, summary)
        return {"FINISHED"}


class ZZZSHADER_OT_setup_eye_through(bpy.types.Operator):
    bl_idname = "zzz_shader.setup_eye_through"
    bl_label = "一键生成 / 更新眼透管线"
    bl_description = "无需外部文件：自动配置前刘海视角衰减 AOV、眼/眉遮罩 AOV 与 ZZZ_EyePass 视图层"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context):
        s = context.scene.zzz_shader
        try:
            info = eye_pass.setup_eye_through_pipeline(context, s)
        except Exception as exc:
            s.last_status = f"眼透生成失败: {exc}"
            self.report({"ERROR"}, str(exc))
            return {"CANCELLED"}
        self.report({"INFO"}, info)
        return {"FINISHED"}


class ZZZSHADER_OT_build_compositor(bpy.types.Operator):
    bl_idname = "zzz_shader.build_compositor"
    bl_label = "一键搭建 / 刷新后处理合成器"
    bl_description = "一键在合成器中构建 眼透 -> 实机角色 LUT (PS26) -> 实机 4 层 NAP Bloom 管线"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context):
        s = context.scene.zzz_shader
        try:
            compositor.build_compositor(context.scene, s)
        except Exception as exc:
            s.last_status = f"合成器搭建失败: {exc}"
            self.report({"ERROR"}, str(exc))
            return {"CANCELLED"}
        self.report({"INFO"}, s.last_status)
        return {"FINISHED"}


class ZZZSHADER_OT_render_passes(bpy.types.Operator):
    bl_idname = "zzz_shader.render_passes"
    bl_label = "配置 ZZZ 渲染通道"
    bl_description = "精简独立版未使用的 AOV，或恢复完整通道供多层 EXR 和自定义合成使用"
    bl_options = {"REGISTER", "UNDO"}

    full: bpy.props.BoolProperty(name="完整通道", default=False)

    def execute(self, context):
        scene = context.scene
        try:
            count = render_passes.set_layout(scene, self.full)
        except ValueError as exc:
            self.report({"WARNING"}, str(exc))
            return {"CANCELLED"}
        compositor.sync_eye_layer(scene)
        mode = "完整" if self.full else "精简"
        scene.zzz_shader.last_status = f"已应用{mode}渲染通道，共 {count} 个 AOV"
        self.report({"INFO"}, scene.zzz_shader.last_status)
        return {"FINISHED"}


class ZZZSHADER_OT_toggle_viewport_compositor(bpy.types.Operator):
    bl_idname = "zzz_shader.toggle_viewport_compositor"
    bl_label = "切换视口实时合成预览"
    bl_description = "开启或关闭 3D 视口的实时合成器预览，便于拖动 LUT / Bloom 滑块时即时看到效果"

    def execute(self, context):
        space = context.space_data
        if space is None or space.type != "VIEW_3D":
            self.report({"WARNING"}, "请在 3D 视图中点击此按钮")
            return {"CANCELLED"}
        shading = space.shading
        cur = getattr(shading, "use_compositor", "DISABLED")
        shading.use_compositor = "DISABLED" if cur != "DISABLED" else "ALWAYS"
        state = "开启 (Always)" if shading.use_compositor != "DISABLED" else "关闭"
        self.report({"INFO"}, f"3D 视口实时合成预览已{state}")
        return {"FINISHED"}


class ZZZSHADER_OT_reset_post_defaults(bpy.types.Operator):
    bl_idname = "zzz_shader.reset_post_defaults"
    bl_label = "恢复实机默认参数"
    bl_description = "将 LUT、Bloom 和眼透滑块恢复为 frame5386 实机抓取默认值"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context):
        s = context.scene.zzz_shader
        s.enable_lut = True
        s.lut_strength = presets.DEFAULT_LUT_STRENGTH
        s.lut_exposure = presets.DEFAULT_LUT_EXPOSURE
        s.enable_bloom = True
        s.bloom_intensity = 0.55
        s.bloom_threshold = 0.45
        s.bloom_prefilter_gain = 1.0
        s.enable_eye_through = True
        s.eye_through_strength = 0.50
        s.brow_through_strength = 0.50
        compositor.sync_compositor_params(context.scene)
        self.report({"INFO"}, "已恢复默认后处理参数 (LUT 0.30 / 曝光 0.67 / Bloom 0.55)")
        return {"FINISHED"}


class ZZZSHADER_OT_remove_compositor(bpy.types.Operator):
    bl_idname = "zzz_shader.remove_compositor"
    bl_label = "移除后处理"
    bl_description = "清除 ZZZ-SHADER 创建的合成器节点树"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context):
        compositor.remove_compositor(context.scene)
        context.scene.zzz_shader.last_status = "已移除 ZZZ-SHADER 合成器"
        self.report({"INFO"}, "已移除 ZZZ-SHADER 合成器")
        return {"FINISHED"}


class ZZZSHADER_OT_select_body_light(bpy.types.Operator):
    bl_idname = "zzz_shader.select_body_light"
    bl_label = "选中全身阴影灯"
    bl_description = "创建或选中全身阴影主光控制器 (ZZZ_KeyLight)，可在 3D 视口直接按 R 旋转"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context):
        s = context.scene.zzz_shader
        sun = lighting.apply_body_shadow(context.scene, s)
        bpy.ops.object.select_all(action="DESELECT")
        sun.hide_viewport = False
        sun.select_set(True)
        context.view_layer.objects.active = sun
        self.report({"INFO"}, "已选中全身阴影控制器 ZZZ_KeyLight（可按 R 旋转，转完点“读取3D角度”同步）")
        return {"FINISHED"}


class ZZZSHADER_OT_select_face_light(bpy.types.Operator):
    bl_idname = "zzz_shader.select_face_light"
    bl_label = "选中面部阴影控制器"
    bl_description = "启用并选中面部独立阴影控制器 (ZZZ_FaceLight)，在 3D 视口直接按 R 即可单独调整面部阴影"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context):
        s = context.scene.zzz_shader
        if not s.use_separate_face_light:
            s.use_separate_face_light = True
        fl = lighting.apply_face_shadow(context.scene, s)
        bpy.ops.object.select_all(action="DESELECT")
        fl.hide_viewport = False
        fl.select_set(True)
        context.view_layer.objects.active = fl
        self.report({"INFO"}, "已选中面部独立阴影控制器 ZZZ_FaceLight（可按 R 单独旋转面部阴影）")
        return {"FINISHED"}


class ZZZSHADER_OT_sync_face_to_body_light(bpy.types.Operator):
    bl_idname = "zzz_shader.sync_face_to_body_light"
    bl_label = "同步全身角度"
    bl_description = "将面部阴影角度复制为当前全身阴影角度，方便在此基础上微调"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context):
        s = context.scene.zzz_shader
        s.face_shadow_azimuth = s.body_shadow_azimuth
        s.face_shadow_elevation = s.body_shadow_elevation
        lighting.apply_face_shadow(context.scene, s)
        self.report({"INFO"}, "已将面部阴影角度同步为当前全身阴影角度")
        return {"FINISHED"}


class ZZZSHADER_OT_sync_from_3d_lights(bpy.types.Operator):
    bl_idname = "zzz_shader.sync_from_3d_lights"
    bl_label = "读取3D角度"
    bl_description = "将 3D 视口中手动旋转后的 ZZZ_KeyLight / ZZZ_FaceLight 角度同步回 N 面板滑块并刷新材质"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context):
        s = context.scene.zzz_shader
        ok = lighting.sync_angles_from_3d_controllers(context.scene, s)
        if not ok:
            self.report({"WARNING"}, "场景中尚未生成阴影控制器，请先一键生成材质")
            return {"CANCELLED"}
        self.report({"INFO"}, "已从 3D 控制器同步阴影角度")
        return {"FINISHED"}


class ZZZSHADER_OT_setup_showcase_scene(bpy.types.Operator):
    bl_idname = "zzz_shader.setup_showcase_scene"
    bl_label = "一键添加相机与灯源"
    bl_description = "参考柚叶参考工程：自动按角色身高框选生成全身/近景相机、主平行光与刘海阴影灯"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context):
        s = context.scene.zzz_shader
        arm = s.target_armature
        if arm is None:
            self.report({"WARNING"}, "请先选择角色骨骼 (Armature)")
            return {"CANCELLED"}
        meshes = detect.get_armature_meshes(arm)
        face_obs = [
            ob for ob in meshes
            if any(m and m.get("zzz_shader_kind") == "face" for m in ob.data.materials)
            or "face" in ob.name.lower()
        ]
        hs_obs = [ob for ob in meshes if "hairshadow" in ob.name.lower()]
        cam_full, cam_close, _sun, hl = showcase.setup_showcase_cameras_and_lights(
            context.scene, arm, meshes, face_obs, hs_obs, s
        )
        msg = f"已生成展示相机 ({cam_full.name} / {cam_close.name}) 与灯源" + (" + 刘海阴影灯" if hl else "")
        s.last_status = msg
        self.report({"INFO"}, msg)
        return {"FINISHED"}


class ZZZSHADER_OT_switch_camera_full(bpy.types.Operator):
    bl_idname = "zzz_shader.switch_camera_full"
    bl_label = "全身相机"
    bl_description = "切换活动相机到全身展示视角，并同步刘海阴影灯"

    def execute(self, context):
        cam = showcase.switch_camera(context.scene, "FULL")
        if cam is None:
            self.report({"WARNING"}, "尚未生成全身相机，请先点击“一键添加相机与灯源”")
            return {"CANCELLED"}
        self.report({"INFO"}, f"已切换到全身相机: {cam.name}")
        return {"FINISHED"}


class ZZZSHADER_OT_switch_camera_closeup(bpy.types.Operator):
    bl_idname = "zzz_shader.switch_camera_closeup"
    bl_label = "近景特写"
    bl_description = "切换活动相机到面部近景特写视角，并同步刘海阴影灯"

    def execute(self, context):
        cam = showcase.switch_camera(context.scene, "CLOSEUP")
        if cam is None:
            self.report({"WARNING"}, "尚未生成近景相机，请先点击“一键添加相机与灯源”")
            return {"CANCELLED"}
        self.report({"INFO"}, f"已切换到近景相机: {cam.name}")
        return {"FINISHED"}


class ZZZSHADER_OT_import_model_dir(bpy.types.Operator):
    bl_idname = "zzz_shader.import_model_dir"
    bl_label = "一键导入模型并匹配路径"
    bl_description = "从选定的模型目录自动查找主模型（PMX 调用 mmd_tools / FBX 原生导入），自动填写全部贴图/材质路径并完成扫描"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context):
        s = context.scene.zzz_shader
        try:
            model_path, fmt, matched, total = importer.import_from_model_folder(context, s)
        except Exception as exc:
            s.last_status = f"导入失败: {exc}"
            self.report({"ERROR"}, str(exc))
            return {"CANCELLED"}
        self.report({"INFO"}, f"已导入 {model_path.name} ({fmt}) 并匹配 {matched}/{total} 贴图槽")
        return {"FINISHED"}


class ZZZSHADER_OT_autofill_paths(bpy.types.Operator):
    bl_idname = "zzz_shader.autofill_paths"
    bl_label = "仅匹配路径"
    bl_description = "不重复导入模型，仅从模型目录自动识别并填写贴图目录、材质JSON、参考FBX、.npz 与 Face Lightmap SDF"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context):
        s = context.scene.zzz_shader
        if not s.model_dir:
            self.report({"WARNING"}, "请先选择模型目录")
            return {"CANCELLED"}
        try:
            info = importer.fill_paths_from_folder(s, s.model_dir)
            if s.target_armature is not None:
                matched, total = scanner.scan_character_slots(context, s)
                msg = f"路径已自动匹配 · 贴图 {matched}/{total}"
            else:
                msg = f"路径已自动匹配: 贴图={info['tex_dir'].name if info['tex_dir'] else '-'}"
            s.last_status = msg
        except Exception as exc:
            s.last_status = f"路径匹配失败: {exc}"
            self.report({"ERROR"}, str(exc))
            return {"CANCELLED"}
        self.report({"INFO"}, msg)
        return {"FINISHED"}


class ZZZSHADER_OT_extract_from_blk(bpy.types.Operator):
    bl_idname = "zzz_shader.extract_from_blk"
    bl_label = "从游戏目录提取回填 UV/顶点色"
    bl_description = "读取本地游戏目录 res-index.dat 与 .blk，自动按网格名提取原版 UV1~3 和顶点色并回填到当前模型"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context):
        s = context.scene.zzz_shader
        arm = s.target_armature
        if arm is None:
            self.report({"WARNING"}, "请先选择角色骨骼 (Armature)")
            return {"CANCELLED"}
        if not s.game_data_dir:
            self.report({"WARNING"}, "请先填写游戏离线目录 (ZenlessZoneZero_Data)")
            return {"CANCELLED"}
        try:
            meshes = detect.get_armature_meshes(arm)
            npz_out, ext_cnt = blk_extractor.extract_streams_from_game_dir(
                meshes, s.game_data_dir, s.header_probe_exe
            )
            s.npz_streams_path = npz_out
            u_cnt, c_cnt = transfer.restore_npz_streams(meshes, npz_out)
            mode_tag = "精确拓扑"
            if u_cnt == 0 and c_cnt == 0:
                u_cnt, c_cnt = transfer.transfer_from_npz_spatial(context, meshes, npz_out)
                mode_tag = "空间对齐迁移"
            msg = f"已从 .blk 提取 {ext_cnt} 网格并回填 ({mode_tag}) UV:{u_cnt} / 顶点色:{c_cnt}"
            s.last_status = msg
        except Exception as exc:
            s.last_status = f"BLK 提取失败: {exc}"
            self.report({"ERROR"}, str(exc))
            return {"CANCELLED"}
        self.report({"INFO"}, msg)
        return {"FINISHED"}


CLASSES = (
    ZZZSHADER_OT_import_model_dir,
    ZZZSHADER_OT_autofill_paths,
    ZZZSHADER_OT_extract_from_blk,
    ZZZSHADER_OT_pick_armature,
    ZZZSHADER_OT_scan_textures,
    ZZZSHADER_OT_build_materials,
    ZZZSHADER_OT_setup_eye_through,
    ZZZSHADER_OT_build_compositor,
    ZZZSHADER_OT_render_passes,
    ZZZSHADER_OT_toggle_viewport_compositor,
    ZZZSHADER_OT_reset_post_defaults,
    ZZZSHADER_OT_remove_compositor,
    ZZZSHADER_OT_select_body_light,
    ZZZSHADER_OT_select_face_light,
    ZZZSHADER_OT_sync_face_to_body_light,
    ZZZSHADER_OT_sync_from_3d_lights,
    ZZZSHADER_OT_setup_showcase_scene,
    ZZZSHADER_OT_switch_camera_full,
    ZZZSHADER_OT_switch_camera_closeup,
)
