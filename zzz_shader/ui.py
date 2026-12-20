"""3D View Sidebar N-Panel UI for ZZZ-SHADER."""
import bpy

from . import compositor, detect, eye_pass


def _section_header(layout, settings, prop_name, title, icon):
    box = layout.box()
    row = box.row(align=True)
    is_open = getattr(settings, prop_name)
    row.prop(
        settings,
        prop_name,
        text=title,
        icon="TRIA_DOWN" if is_open else "TRIA_RIGHT",
        emboss=False,
    )
    row.label(text="", icon=icon)
    return box, is_open


class ZZZSHADER_PT_main(bpy.types.Panel):
    bl_label = "ZZZ-SHADER"
    bl_idname = "ZZZSHADER_PT_main"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "zzz-Ice*"
    bl_order = 0
    bl_options = {"DEFAULT_CLOSED"}

    def draw(self, context):
        layout = self.layout
        scene = context.scene
        s = scene.zzz_shader
        arm = s.target_armature
        if arm is None:
            fmt = "NONE"
        elif s.model_format_override in ("PMX", "FBX"):
            fmt = s.model_format_override
        else:
            fmt = s.detected_format if s.detected_format in ("PMX", "FBX") else "FBX"

        # Status bar at top if available
        if s.last_status:
            info_box = layout.box()
            info_box.scale_y = 0.85
            info_box.label(text=s.last_status, icon="INFO")

        # ================================================================
        # Section 1: One-Click Model Directory Import, Armature & Paths
        # ================================================================
        box, opened = _section_header(layout, s, "ui_sec_assets", "1. 模型导入与资源路径", "ARMATURE_DATA")
        if opened:
            # One-click folder import (calls mmd_tools for PMX / native importer for FBX + autofills all paths)
            imp_box = box.box()
            imp_box.prop(s, "model_dir", text="模型目录")
            imp_box.prop(s, "auto_separate_pmx")
            imp_row = imp_box.row(align=True)
            imp_row.scale_y = 1.25
            imp_row.enabled = bool(s.model_dir)
            imp_row.operator("zzz_shader.import_model_dir", text="一键导入并匹配路径", icon="IMPORT")
            imp_row.operator("zzz_shader.autofill_paths", text="仅匹配路径", icon="LINKED")

            row = box.row(align=True)
            row.prop(s, "target_armature", text="角色骨骼")
            row.operator("zzz_shader.pick_armature", text="", icon="EYEDROPPER")

            if arm is not None:
                auto_tag = s.detected_format if s.detected_format in ("PMX", "FBX") else "FBX"
                sub = box.row(align=True)
                sub.label(text=f"识别: {auto_tag} · {s.detected_mesh_count} 个网格", icon="CHECKMARK")
                sub.prop(s, "model_format_override", text="")

            box.prop(s, "tex_dir", text="贴图目录")

            # Highlight Face SDF picker automatically when scanned face slots lack an SDF texture
            missing_sdf = any(it.kind == "face" and not it.tex_n for it in s.slots)
            if missing_sdf or s.custom_face_sdf:
                sdf_box = box.box()
                if missing_sdf:
                    sdf_box.label(text="未扫描到面部 SDF (Face Lightmap)，可手动指定：", icon="ERROR")
                else:
                    sdf_box.label(text="已指定面部 SDF (Face Lightmap)", icon="CHECKMARK")
                sdf_box.prop(s, "custom_face_sdf", text="面部 SDF")

            # PMX-only optional Reference FBX path
            if arm is not None and fmt == "PMX":
                pmx_box = box.box()
                pmx_box.label(text="PMX 增强 (可选，留空也可直接生成)", icon="MOD_DATA_TRANSFER")
                pmx_box.prop(s, "ref_fbx_path", text="参考 FBX")

            # Collapsible advanced paths (including offline game directory .blk UV/vcol auto-extraction)
            adv_row = box.row()
            adv_row.prop(
                s,
                "show_advanced_paths",
                text="进阶资源与游戏离线提取 (可选)",
                icon="TRIA_DOWN" if s.show_advanced_paths else "TRIA_RIGHT",
                emboss=False,
            )
            if s.show_advanced_paths:
                adv = box.box()
                adv.prop(s, "mat_dir", text="材质 JSON")
                if not missing_sdf and not s.custom_face_sdf:
                    adv.prop(s, "custom_face_sdf", text="面部 SDF")
                if fmt != "PMX":
                    adv.prop(s, "npz_streams_path", text="原版流 .npz")
                adv.separator(factor=0.4)
                adv.label(text="游戏离线 .blk 自动回填 UV / 顶点色:", icon="FILE_FOLDER")
                adv.prop(s, "game_data_dir", text="游戏目录")
                adv.prop(s, "header_probe_exe", text="解析工具")
                blk_row = adv.row(align=True)
                blk_row.enabled = (arm is not None and bool(s.game_data_dir))
                blk_row.operator("zzz_shader.extract_from_blk", text="立即从 .blk 提取回填 UV/顶点色", icon="MESH_DATA")

            scan_row = box.row()
            scan_row.scale_y = 1.2
            scan_row.enabled = arm is not None
            scan_row.operator("zzz_shader.scan_textures", icon="VIEWZOOM")

        # ================================================================
        # Section 2: Scanned Texture Mapping List
        # ================================================================
        slot_title = f"2. 贴图匹配清单 ({len(s.slots)})"
        box, opened = _section_header(layout, s, "ui_sec_slots", slot_title, "TEXTURE")
        if opened:
            if not s.slots:
                box.label(text="点击上方「自动扫描并匹配贴图」填充清单", icon="INFO")
            else:
                if s.scan_summary:
                    box.label(text=s.scan_summary)
                for item in s.slots:
                    sbox = box.box()
                    head = sbox.row(align=True)
                    head.prop(
                        item,
                        "expanded",
                        text="",
                        icon="TRIA_DOWN" if item.expanded else "TRIA_RIGHT",
                        emboss=False,
                    )
                    if item.kind == "hairshadow":
                        ic = "SHADING_BBOX"
                    elif not item.tex_d:
                        ic = "ERROR"
                    elif item.kind == "face" and not item.tex_n:
                        ic = "INFO"
                    else:
                        ic = "CHECKMARK"
                    label_txt = item.display_name + (" (缺SDF)" if (item.kind == "face" and not item.tex_n) else "")
                    head.label(text=label_txt, icon=ic)
                    head.prop(item, "kind", text="")

                    if item.expanded:
                        col = sbox.column(align=True)
                        if item.status_note:
                            col.label(text=item.status_note)
                        col.prop(item, "eye_through_role", text="眼透角色")
                        if item.kind != "hairshadow":
                            col.prop(item, "mat_json", text="材质JSON")
                            col.prop(item, "tex_d", text="底色 _D")
                            col.prop(item, "tex_n", text="SDF图" if item.kind == "face" else "法线 _N")
                            if item.kind not in ("face", "eye", "brow"):
                                col.prop(item, "tex_m", text="遮罩 _M")
                                col.prop(item, "tex_a", text="附加 _A")
                            if item.kind == "eye":
                                col.prop(item, "tex_eye_lut", text="眼LUT _E")

        # ================================================================
        # Section 3: One-Click Shader Build & Quick Controls
        # ================================================================
        box, opened = _section_header(layout, s, "ui_sec_build", "3. 一键生成材质", "SHADING_RENDERED")
        if opened:
            col = box.column(align=True)
            row = col.row(align=True)
            row.prop(s, "use_outlines")
            row.prop(s, "bind_face_rig")
            row2 = col.row(align=True)
            row2.prop(s, "skin_smooth")
            row2.prop(s, "hide_weapon")
            row3 = col.row(align=True)
            row3.prop(s, "auto_setup_camera_lights")
            row3.prop(s, "auto_scrolling_bg")

            if fmt == "PMX" and s.ref_fbx_path:
                col.prop(s, "transfer_from_fbx")
            elif fmt == "FBX" and s.npz_streams_path:
                col.prop(s, "restore_npz_streams")

            btn = box.row()
            btn.scale_y = 1.35
            btn.enabled = arm is not None
            btn.operator("zzz_shader.build_materials", icon="MATERIAL")

            # Showcase camera & light shortcuts
            cam_row = box.row(align=True)
            cam_row.enabled = arm is not None
            cam_row.operator("zzz_shader.setup_showcase_scene", text="重建相机灯源", icon="CAMERA_DATA")
            cam_row.operator("zzz_shader.switch_camera_full", text="全身", icon="OUTLINER_OB_CAMERA")
            cam_row.operator("zzz_shader.switch_camera_closeup", text="近景", icon="VIEW_ZOOM")

            box.separator(factor=0.5)
            ctrl = box.column(align=True)
            ctrl.prop(s, "outline_scale", slider=True)

            # Whole-body shadow controller
            sbox = box.box()
            sbox.label(text="全身阴影位置控制 (ZZZ_KeyLight)", icon="LIGHT_SUN")
            scol = sbox.column(align=True)
            scol.prop(s, "body_shadow_azimuth", text="水平角度 (°)", slider=True)
            scol.prop(s, "body_shadow_elevation", text="俯仰角度 (°)", slider=True)
            srow = sbox.row(align=True)
            srow.operator("zzz_shader.select_body_light", text="选中3D控制器", icon="RESTRICT_SELECT_OFF")
            srow.operator("zzz_shader.sync_from_3d_lights", text="读取3D角度", icon="FILE_REFRESH")

            # Independent Face SDF shadow controller
            fbox = box.box()
            fbox.prop(s, "use_separate_face_light", icon="USER")
            fcol = fbox.column(align=True)
            fcol.active = s.use_separate_face_light
            fcol.prop(s, "face_shadow_azimuth", text="面部水平角 (°)", slider=True)
            fcol.prop(s, "face_shadow_elevation", text="面部俯仰角 (°)", slider=True)
            frow = fbox.row(align=True)
            frow.active = s.use_separate_face_light
            frow.operator("zzz_shader.select_face_light", text="选中面部控制器", icon="RESTRICT_SELECT_OFF")
            frow.operator("zzz_shader.sync_face_to_body_light", text="同步全身角度", icon="UV_SYNC_SELECT")

        # ================================================================
        # Section 4: One-Click Eye-Through-Hair (Zero External Files)
        # ================================================================
        eye_ready = eye_pass.EYE_LAYER in scene.view_layers
        eye_title = "4. 一键眼透 / 眉透" + (" (已就绪)" if eye_ready else "")
        box, opened = _section_header(layout, s, "ui_sec_eye", eye_title, "HIDE_OFF")
        if opened:
            col = box.column(align=True)
            if arm is not None:
                col.prop_search(s, "head_bone", arm.data, "bones", text="头部骨骼")
            else:
                col.prop(s, "head_bone", text="头部骨骼")
            col.prop(s, "bangs_front_threshold", slider=True)

            # Quick summary of detected eye-through roles
            hairs = [it.display_name for it in s.slots if it.eye_through_role == "HAIR"]
            eyes = [it.display_name for it in s.slots if it.eye_through_role in ("EYE", "BROW", "FACE_AUTO")]
            sub = box.box()
            sub.scale_y = 0.85
            sub.label(text="前刘海: " + (", ".join(hairs[:2]) if hairs else "未指定 (请在清单设)"), icon="OUTLINER_OB_CURVES")
            sub.label(text="被透层: " + (", ".join(eyes[:3]) if eyes else "未指定 (请在清单设)"), icon="RESTRICT_VIEW_OFF")

            ebtn = box.row()
            ebtn.scale_y = 1.25
            ebtn.enabled = arm is not None
            ebtn.operator("zzz_shader.setup_eye_through", icon="HIDE_OFF")

            ec = box.column(align=True)
            ec.prop(s, "enable_eye_through")
            sub_ec = ec.column(align=True)
            sub_ec.active = s.enable_eye_through
            sub_ec.prop(s, "eye_through_strength", slider=True)
            sub_ec.prop(s, "brow_through_strength", slider=True)

        # ================================================================
        # Section 5: Real-Capture Compositor (LUT + 4-Layer NAP Bloom)
        # ================================================================
        has_comp = compositor.has_zzz_compositor(scene)
        post_title = "5. 实机后处理合成器" + (" (已就绪)" if has_comp else "")
        box, opened = _section_header(layout, s, "ui_sec_post", post_title, "NODE_COMPOSITING")
        if opened:
            top_row = box.row(align=True)
            top_row.scale_y = 1.3
            top_row.operator("zzz_shader.build_compositor", icon="NODE_COMPOSITING")

            passes = box.row(align=True)
            passes.enabled = "zzz_lut_weight" in scene.view_layers[0].aovs
            passes.operator("zzz_shader.render_passes", text="精简渲染通道").full = False
            passes.operator("zzz_shader.render_passes", text="恢复完整通道").full = True

            # Viewport live compositor toggle
            space = context.space_data
            vp_on = bool(space and space.type == "VIEW_3D" and getattr(space.shading, "use_compositor", "DISABLED") != "DISABLED")
            vp_row = box.row(align=True)
            vp_row.operator(
                "zzz_shader.toggle_viewport_compositor",
                text="视口实时合成预览: 开" if vp_on else "视口实时合成预览: 关",
                icon="RESTRICT_VIEW_OFF" if vp_on else "RESTRICT_VIEW_ON",
                depress=vp_on,
            )

            # Real Character LUT block
            lbox = box.box()
            lbox.prop(s, "enable_lut")
            lcol = lbox.column(align=True)
            lcol.active = s.enable_lut
            lcol.prop(s, "lut_preset", text="预设")
            if s.lut_preset == "CUSTOM":
                lcol.prop(s, "custom_lut_path", text="文件")
            lcol.prop(s, "lut_strength", slider=True)
            lcol.prop(s, "lut_exposure", slider=True)

            # Real 4-Layer NAP Bloom block
            bbox = box.box()
            bbox.prop(s, "enable_bloom")
            bcol = bbox.column(align=True)
            bcol.active = s.enable_bloom
            bcol.prop(s, "bloom_intensity", slider=True)
            bcol.prop(s, "bloom_threshold", slider=True)
            bcol.prop(s, "bloom_prefilter_gain", slider=True)

            # Background (Transparent / Dark Studio / 3-Layer Looping Scrolling BG) & utilities
            bgbox = box.box()
            bgbox.prop(s, "bg_mode", text="背景")
            if s.bg_mode == "SCROLLING_BG":
                bgbox.prop(s, "bg_scroll_speed", slider=True)
            foot = box.row(align=True)
            foot.operator("zzz_shader.reset_post_defaults", icon="LOOP_BACK")
            foot.operator("zzz_shader.remove_compositor", icon="TRASH")


CLASSES = (ZZZSHADER_PT_main,)
