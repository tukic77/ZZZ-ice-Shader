"""PropertyGroups and live-update callbacks for ZZZ-SHADER."""
import bpy
from bpy.props import (
    BoolProperty,
    CollectionProperty,
    EnumProperty,
    FloatProperty,
    FloatVectorProperty,
    IntProperty,
    PointerProperty,
    StringProperty,
)

from . import detect, presets, user_config


def _poll_armature(self, obj):
    return obj is not None and obj.type == "ARMATURE"


def _on_armature_changed(self, context):
    arm = self.target_armature
    if arm is None:
        self.detected_format = "NONE"
        self.detected_mesh_count = 0
        self.head_bone = ""
        return
    fmt = detect.detect_model_format(arm)
    self.detected_format = fmt
    self.detected_mesh_count = len(detect.get_armature_meshes(arm))
    hb = detect.find_head_bone(arm)
    if hb:
        self.head_bone = hb


def _on_compositor_param_changed(self, context):
    from . import compositor
    compositor.sync_compositor_params(self.id_data)


def _on_eye_enabled_changed(self, context):
    from . import compositor
    compositor.sync_compositor_params(self.id_data)
    compositor.sync_eye_layer(self.id_data)


def _on_lut_source_changed(self, context):
    from . import compositor
    scene = context.scene
    if compositor.has_zzz_compositor(scene):
        compositor.sync_lut_texture(scene)


def _on_body_shadow_changed(self, context):
    from . import lighting
    lighting.apply_body_shadow(context.scene, self)


def _on_face_shadow_changed(self, context):
    from . import lighting
    lighting.apply_face_shadow(context.scene, self)


def _on_outline_scale_changed(self, context):
    arm = self.target_armature
    if arm is None:
        return
    scale = float(self.outline_scale)
    for ob in detect.get_armature_meshes(arm):
        for md in ob.modifiers:
            if md.type == "NODES" and md.name.startswith("ZZZ_Outline") and md.node_group:
                base_w = ob.get(f"zzz_base_w_{md.name}")
                if base_w is None:
                    continue
                for item in md.node_group.interface.items_tree:
                    if getattr(item, "in_out", "") == "INPUT" and item.name == "Width":
                        p_in = getattr(md, "properties", None)
                        if p_in is not None and hasattr(p_in, "inputs"):
                            getattr(p_in.inputs, item.identifier).value = float(base_w) * scale
                        else:
                            md[item.identifier] = float(base_w) * scale
                        break
        ob.data.update()


def _on_custom_face_sdf_changed(self, context):
    if not self.custom_face_sdf:
        return
    for item in self.slots:
        if item.kind == "face" and not item.tex_n:
            item.tex_n = self.custom_face_sdf
            if "SDF" not in item.status_note:
                item.status_note = (item.status_note + "/SDF(手动)") if item.status_note else "已匹配: SDF(手动)"


def _on_game_data_dir_changed(self, context):
    if self.game_data_dir:
        user_config.save_key("game_data_dir", self.game_data_dir)


def _on_header_probe_changed(self, context):
    if self.header_probe_exe:
        user_config.save_key("header_probe_exe", self.header_probe_exe)


def _on_hide_weapon_changed(self, context):
    arm = self.target_armature
    if arm is None:
        return
    hide = bool(self.hide_weapon)
    for ob in detect.get_armature_meshes(arm):
        if detect.infer_kind_from_name(ob.name, ob.name) == "weapon":
            ob.hide_viewport = hide
            ob.hide_render = hide


class ZZZShaderSlotItem(bpy.types.PropertyGroup):
    """One discovered material slot on the target character with auto-matched textures and eye-through role."""

    slot_key: StringProperty(name="Slot Key")
    display_name: StringProperty(name="材质槽名称")
    object_name: StringProperty(name="所属网格")
    slot_index: IntProperty(name="槽位索引", default=0)
    kind: EnumProperty(
        name="材质类型",
        items=[
            ("body", "Body / 服装", "身体与服装通用卡通材质"),
            ("hair", "Hair / 头发", "头发/刘海材质"),
            ("face", "Face / 脸部", "脸部 SDF 材质"),
            ("eye", "Eye / 眼睛睫毛", "眼球与睫毛材质"),
            ("brow", "Brow / 眉毛", "眉毛材质"),
            ("hairshadow", "HairShadow / 刘海投影", "仅用于投射刘海阴影的隐藏网格"),
            ("weapon", "Weapon / 道具武器", "武器或手持道具"),
            ("skip", "Skip / 跳过", "不修改此材质"),
        ],
        default="body",
    )
    eye_through_role: EnumProperty(
        name="眼透角色",
        items=[
            ("NONE", "不参与", "不参与眼透合成"),
            ("HAIR", "前刘海 (透光层)", "作为透出眉眼的前刘海材质"),
            ("EYE", "眼睛/睫毛 (被透层)", "在刘海后方透出的眼睛或睫毛"),
            ("BROW", "眉毛 (被透层)", "在刘海后方透出的眉毛"),
            ("FACE_AUTO", "脸部自动识别", "从原版脸部顶点色 A 通道 + 挑眉形态键自动识别眼眉"),
        ],
        default="NONE",
    )
    mat_json: StringProperty(name="材质 JSON", subtype="FILE_PATH")
    tex_d: StringProperty(name="底色 (_D)", subtype="FILE_PATH")
    tex_n: StringProperty(name="法线/SDF (_N)", subtype="FILE_PATH")
    tex_m: StringProperty(name="遮罩 (_M)", subtype="FILE_PATH")
    tex_a: StringProperty(name="附加 (_A)", subtype="FILE_PATH")
    tex_eye_lut: StringProperty(name="眼部LUT (Eye_E)", subtype="FILE_PATH")
    mmd_alpha: FloatProperty(name="原材质透明度", default=1.0, min=0.0, max=1.0)
    expanded: BoolProperty(name="展开详情", default=False)
    status_note: StringProperty(name="匹配说明", default="")


class ZZZShaderSettings(bpy.types.PropertyGroup):
    # ---- 0. One-Click Model Directory Import
    model_dir: StringProperty(
        name="模型目录",
        subtype="DIR_PATH",
        description="选择角色文件夹（如 薇薇安泳装 / Belle - Default），可一键调用 mmd_tools/FBX 导入模型并自动匹配所有路径",
    )
    auto_separate_pmx: BoolProperty(
        name="导入PMX自动按材质拆分",
        default=True,
        description="调用 mmd_tools 导入 PMX 后自动按材质拆分网格（贴合 MMD 常用工作流）",
    )

    # ---- 1. Target Armature & Paths
    target_armature: PointerProperty(
        name="角色骨骼",
        type=bpy.types.Object,
        poll=_poll_armature,
        update=_on_armature_changed,
        description="选择要应用 ZZZ Shader 的角色骨架 (Armature)",
    )
    detected_format: StringProperty(name="自动识别格式", default="NONE")
    detected_mesh_count: IntProperty(name="网格数量", default=0)
    model_format_override: EnumProperty(
        name="模型类型",
        items=[
            ("AUTO", "自动识别", "自动判断选中骨架属于 PMX (MMD) 还是 FBX (游戏原模)"),
            ("FBX", "强制 FBX (原模)", "按游戏原版拆分 FBX 网格处理"),
            ("PMX", "强制 PMX (MMD)", "按 MMD PMX 模型处理（支持多材质槽单网格与参考 FBX 投射）"),
        ],
        default="AUTO",
    )
    tex_dir: StringProperty(
        name="贴图目录",
        subtype="DIR_PATH",
        description="包含角色贴图（_D/_N/_M/_A/_SDF/Eye_E 等）的目录，支持子目录递归扫描",
    )
    custom_face_sdf: StringProperty(
        name="面部 SDF 贴图",
        subtype="FILE_PATH",
        update=_on_custom_face_sdf_changed,
        description="当贴图目录中未扫描到面部 SDF（如 Female_Face_Lightmap.png）时，可在此手动指定路径",
    )
    mat_dir: StringProperty(
        name="材质 JSON 目录",
        subtype="DIR_PATH",
        description="可选：游戏解包 Materials/*.json 目录，留空时自动套用通用实机参数",
    )
    ref_fbx_path: StringProperty(
        name="参考原模型 FBX",
        subtype="FILE_PATH",
        description="可选（PMX 增强）：指定同角色游戏原版 FBX，通过空间最近面投射 UV2/UV3 描边法线与原版顶点色",
    )
    npz_streams_path: StringProperty(
        name="原版网格流 (.npz)",
        subtype="FILE_PATH",
        description="可选（FBX 增强）：离线从游戏 .blk 提取的 .npz 几何流，100% 精确回填 UV1~3 与原版顶点色",
    )
    game_data_dir: StringProperty(
        name="游戏离线目录",
        subtype="DIR_PATH",
        default=user_config.get_saved("game_data_dir", ""),
        update=_on_game_data_dir_changed,
        description="本地客户端 ZenlessZoneZero_Data 目录（填写一次后会自动记忆，后续新建工程/重启默认复用）",
    )
    header_probe_exe: StringProperty(
        name="HeaderProbe 工具",
        subtype="FILE_PATH",
        default=user_config.get_saved("header_probe_exe", ""),
        update=_on_header_probe_changed,
        description="用于解析 .blk 的本地 HeaderProbe.exe 路径（填写一次后自动记忆）",
    )
    auto_extract_blk: BoolProperty(
        name="从游戏目录自动提取回填 UV/顶点色",
        default=True,
        description="填写了游戏离线目录时，生成材质前自动按网格名检索 .blk 并回填原版 UV1~3 与顶点色",
    )
    show_advanced_paths: BoolProperty(name="进阶资源路径", default=False)

    # ---- 2. Scanned Slots
    slots: CollectionProperty(type=ZZZShaderSlotItem)
    scan_summary: StringProperty(name="扫描摘要", default="尚未扫描贴图")

    # ---- 3. Build Options & Live Shader Controls
    use_outlines: BoolProperty(name="生成角色描边", default=True)
    bind_face_rig: BoolProperty(name="绑定面部 SDF 朝向", default=True)
    auto_setup_camera_lights: BoolProperty(
        name="自动添加相机与灯源",
        default=True,
        description="参考柚叶展示工程：一键生成材质时自动创建全身/近景相机、主平行光与刘海阴影聚光灯，并配置 EEVEE 渲染参数",
    )
    auto_scrolling_bg: BoolProperty(
        name="自动生成循环滚动背景",
        default=False,
        description="开启后在一键生成材质时自动搭建绝区零三层 15° 循环滚动展示背景（也可随时在下方合成器切换）",
    )
    transfer_from_fbx: BoolProperty(
        name="从参考 FBX 投射 UV/顶点色",
        default=True,
        description="PMX 模式下若填写了参考 FBX，生成材质前自动对齐并投射原版 UV2/UV3 与顶点色",
    )
    restore_npz_streams: BoolProperty(
        name="回填 .npz 原版 UV/顶点色",
        default=True,
        description="FBX 模式下若填写了 .npz 文件，生成材质前精确回填原版 UV1~3 与顶点色",
    )
    skin_smooth: BoolProperty(
        name="皮肤细分平滑 (高耗能)",
        default=False,
        description="开启后会对皮肤网格执行几何细分（会显著增加面数与内存，默认关闭以防卡顿闪烁）",
    )
    hide_weapon: BoolProperty(name="隐藏武器/手机道具", default=True, update=_on_hide_weapon_changed)
    body_shadow_azimuth: FloatProperty(
        name="全身阴影水平角",
        default=62.7,
        min=-180.0,
        max=180.0,
        soft_min=-180.0,
        soft_max=180.0,
        step=100,
        precision=1,
        update=_on_body_shadow_changed,
        description="控制全身阴影（ZZZ_KeyLight）的水平光源方向（0°=正前，+90°=右侧，-90°=左侧）",
    )
    body_shadow_elevation: FloatProperty(
        name="全身阴影俯仰角",
        default=24.3,
        min=-89.0,
        max=89.0,
        soft_min=-60.0,
        soft_max=85.0,
        step=100,
        precision=1,
        update=_on_body_shadow_changed,
        description="控制全身阴影（ZZZ_KeyLight）的上下俯仰角",
    )
    use_separate_face_light: BoolProperty(
        name="单独控制面部阴影",
        default=False,
        update=_on_face_shadow_changed,
        description="开启后面部 SDF 阴影改由独立控制器 ZZZ_FaceLight 驱动，不再受全身主光影响",
    )
    face_shadow_azimuth: FloatProperty(
        name="面部阴影水平角",
        default=25.0,
        min=-180.0,
        max=180.0,
        soft_min=-180.0,
        soft_max=180.0,
        step=100,
        precision=1,
        update=_on_face_shadow_changed,
        description="独立控制面部 SDF 阴影的左右位置（0°=正面无阴影，正/负=左右侧影）",
    )
    face_shadow_elevation: FloatProperty(
        name="面部阴影俯仰角",
        default=15.0,
        min=-89.0,
        max=89.0,
        soft_min=-60.0,
        soft_max=85.0,
        step=100,
        precision=1,
        update=_on_face_shadow_changed,
        description="独立控制面部 SDF 阴影的上下俯仰角",
    )
    outline_scale: FloatProperty(
        name="描边总倍率",
        default=1.0,
        min=0.0,
        max=4.0,
        soft_min=0.0,
        soft_max=2.0,
        update=_on_outline_scale_changed,
    )

    # ---- 4. One-Click Eye-Through-Hair
    head_bone: StringProperty(
        name="头部骨骼",
        default="",
        description="自动识别的头部骨骼（用于面部 SDF 与前刘海视角衰减）",
    )
    bangs_front_threshold: FloatProperty(
        name="刘海前侧范围",
        default=0.35,
        min=0.0,
        max=1.0,
        soft_min=0.1,
        soft_max=0.8,
        description="控制头发从前额往后的透光范围（值越大范围越靠前，防止后脑勺穿帮）",
    )
    enable_eye_through: BoolProperty(
        name="启用眼透 / 眉透",
        default=True,
        update=_on_eye_enabled_changed,
    )
    eye_through_strength: FloatProperty(
        name="眼透强度",
        default=0.50,
        min=0.0,
        max=1.0,
        soft_min=0.0,
        soft_max=1.0,
        subtype="FACTOR",
        update=_on_compositor_param_changed,
    )
    brow_through_strength: FloatProperty(
        name="眉透强度",
        default=0.50,
        min=0.0,
        max=1.0,
        soft_min=0.0,
        soft_max=1.0,
        subtype="FACTOR",
        update=_on_compositor_param_changed,
    )

    # ---- 5. Real Capture Compositor (LUT + 4-Layer NAP Bloom)
    enable_lut: BoolProperty(
        name="启用实机角色 LUT",
        default=True,
        update=_on_compositor_param_changed,
    )
    lut_preset: EnumProperty(
        name="LUT 预设",
        items=[
            ("DEFAULT_GAME", "内置实机 LUT (大世界/录像店)", "frame5386 实机提取的 InternalLut_Char (1024x32 RGBA16F)"),
            ("CUSTOM", "自定义外部 LUT (.dds / .exr)", "指定自己从 RenderDoc 抓取的 1024x32 角色 LUT"),
        ],
        default="DEFAULT_GAME",
        update=_on_lut_source_changed,
    )
    custom_lut_path: StringProperty(
        name="自定义 LUT",
        subtype="FILE_PATH",
        update=_on_lut_source_changed,
        description="支持 RenderDoc 直接导出的 DX10 DDS、legacy113 DDS 或 1024x32 EXR",
    )
    lut_strength: FloatProperty(
        name="LUT 强度",
        default=presets.DEFAULT_LUT_STRENGTH,
        min=0.0,
        max=1.0,
        soft_min=0.0,
        soft_max=1.0,
        subtype="FACTOR",
        update=_on_compositor_param_changed,
    )
    lut_exposure: FloatProperty(
        name="LUT 曝光",
        default=presets.DEFAULT_LUT_EXPOSURE,
        min=0.2,
        max=3.0,
        soft_min=0.5,
        soft_max=2.0,
        update=_on_compositor_param_changed,
    )

    enable_bloom: BoolProperty(
        name="启用实机 4 层 Bloom",
        default=True,
        update=_on_compositor_param_changed,
    )
    bloom_intensity: FloatProperty(
        name="Bloom 强度",
        default=0.55,
        min=0.0,
        max=3.0,
        soft_min=0.0,
        soft_max=2.0,
        update=_on_compositor_param_changed,
    )
    bloom_threshold: FloatProperty(
        name="Bloom 阈值",
        default=0.45,
        min=0.0,
        max=3.0,
        soft_min=0.0,
        soft_max=1.5,
        update=_on_compositor_param_changed,
    )
    bloom_prefilter_gain: FloatProperty(
        name="Bloom 预增益",
        default=1.0,
        min=0.0,
        max=3.0,
        soft_min=0.0,
        soft_max=2.0,
        update=_on_compositor_param_changed,
    )

    bg_mode: EnumProperty(
        name="合成背景",
        items=[
            ("TRANSPARENT", "透明背景", "保留角色 Alpha 通道，方便后期合成"),
            ("DARK_STUDIO", "纯色暗棚", "深灰展示背景，便于直接预览 Bloom 与描边"),
            ("SCROLLING_BG", "三层循环滚动背景 (展示页)", "绝区零角色展示页同款三层 15° 无限循环滚动背景（保留 Bloom 光晕）"),
        ],
        default="TRANSPARENT",
        update=_on_compositor_param_changed,
    )
    bg_scroll_speed: FloatProperty(
        name="背景滚动速度",
        default=1.0,
        min=0.0,
        max=3.0,
        soft_min=0.0,
        soft_max=2.0,
        update=_on_compositor_param_changed,
        description="三层循环背景滚动速度倍率（1.0=实机速度，0.0=静止）",
    )

    # UI foldout states
    ui_sec_assets: BoolProperty(name="1. 模型与路径", default=True)
    ui_sec_slots: BoolProperty(name="2. 贴图匹配", default=True)
    ui_sec_build: BoolProperty(name="3. 材质生成", default=True)
    ui_sec_eye: BoolProperty(name="4. 一键眼透", default=True)
    ui_sec_post: BoolProperty(name="5. 实机后处理", default=True)
    last_status: StringProperty(name="状态信息", default="")
