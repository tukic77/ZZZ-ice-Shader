"""One-click Eye/Brow-Through-Hair (眼透/眉透) setup for both FBX and PMX characters (zero external files)."""
import bpy
import numpy as np
from mathutils import Vector

from . import detect

EYE_LAYER = "ZZZ_EyePass"
AOV_NAMES = ("zzz_hair", "zzz_eyes", "zzz_brows")
PROXY_TAG = "zzz_eyepass_proxy"
HIDE_HAIR_GN_NAME = "ZZZ_HideHairForEyePass"


def _ensure_head_tracker(scene, arm, head_bone_name):
    """Create or update a hidden Empty parented to the head bone, and determine its local forward axis."""
    if not head_bone_name or head_bone_name not in arm.data.bones:
        raise ValueError(f"未在骨骼 '{arm.name}' 中找到头部骨骼 '{head_bone_name}'，请在面板中手动指定。")

    name = f"ZZZ_HeadTrack_{arm.name}"
    head_empty = bpy.data.objects.get(name)
    if head_empty is None:
        head_empty = bpy.data.objects.new(name, None)
        scene.collection.objects.link(head_empty)
    head_empty.parent = arm
    head_empty.parent_type = "BONE"
    head_empty.parent_bone = head_bone_name
    head_empty.matrix_parent_inverse.identity()
    head_empty.matrix_basis.identity()
    head_empty.empty_display_size = 0.05
    head_empty.hide_render = True
    bpy.context.view_layer.update()

    # Determine which local axis of head_empty points closest to character front (-Y in Blender)
    rot3 = head_empty.matrix_world.to_3x3().normalized()
    axes = [
        (0, 1.0, Vector((1, 0, 0))), (0, -1.0, Vector((-1, 0, 0))),
        (1, 1.0, Vector((0, 1, 0))), (1, -1.0, Vector((0, -1, 0))),
        (2, 1.0, Vector((0, 0, 1))), (2, -1.0, Vector((0, 0, -1))),
    ]
    best_axis, best_sign, best_dot = 1, -1.0, -999.0
    for idx, sgn, lv in axes:
        dp = (rot3 @ lv).normalized().dot(Vector((0.0, -1.0, 0.0)))
        if dp > best_dot:
            best_axis, best_sign, best_dot = idx, sgn, dp
    return head_empty, best_axis, best_sign


def _compute_hair_forward_span(hair_obs_and_indices, head_empty, axis_idx, sign):
    """Compute [min_fwd, max_fwd] of hair vertices in head_empty's local forward coordinate."""
    inv_head = head_empty.matrix_world.inverted()
    coords = []
    for ob, mat_indices in hair_obs_and_indices:
        me = ob.data
        mw = ob.matrix_world
        v_indices = set()
        if mat_indices is None:
            v_indices.update(range(len(me.vertices)))
        else:
            for p in me.polygons:
                if p.material_index in mat_indices:
                    v_indices.update(p.vertices)
        for vi in v_indices:
            local_p = inv_head @ (mw @ me.vertices[vi].co)
            coords.append(local_p[axis_idx] * sign)
    if not coords:
        return -0.25, 0.05
    arr = np.array(coords, dtype=np.float32)
    return float(np.percentile(arr, 2)), float(np.percentile(arr, 98))


def _wire_hair_aov(mat, head_empty, axis_idx, sign, min_fwd, max_fwd, front_ratio):
    """Inject front-bangs + view-angle falloff `zzz_hair` AOV into a hair material."""
    if mat is None or not mat.use_nodes:
        return
    nt = mat.node_tree
    # Remove any previous ZZZ_EyeHair tagged nodes cleanly
    for n in [n for n in nt.nodes if n.get("zzz_eye_hair_node") or (n.type == "OUTPUT_AOV" and n.aov_name == "zzz_hair")]:
        nt.nodes.remove(n)

    def _new(bl_id, loc):
        n = nt.nodes.new(bl_id)
        n.location = loc
        n["zzz_eye_hair_node"] = True
        return n

    span = max(max_fwd - min_fwd, 1e-4)
    cut_lo = min_fwd + span * float(front_ratio)
    cut_hi = cut_lo + span * 0.22

    tc = _new("ShaderNodeTexCoord", (1500, -1450))
    tc.object = head_empty
    sep = _new("ShaderNodeSeparateXYZ", (1700, -1450))
    nt.links.new(tc.outputs["Object"], sep.inputs["Vector"])

    fwd_sock = sep.outputs[axis_idx]
    if sign < 0:
        neg = _new("ShaderNodeMath", (1880, -1450))
        neg.operation = "MULTIPLY"
        neg.inputs[1].default_value = -1.0
        nt.links.new(fwd_sock, neg.inputs[0])
        fwd_sock = neg.outputs[0]

    front_mask = _new("ShaderNodeMapRange", (2060, -1450))
    front_mask.clamp = True
    front_mask.inputs["From Min"].default_value = cut_lo
    front_mask.inputs["From Max"].default_value = cut_hi
    front_mask.inputs["To Min"].default_value = 0.0
    front_mask.inputs["To Max"].default_value = 1.0
    nt.links.new(fwd_sock, front_mask.inputs["Value"])

    # Camera-facing angle falloff so side/back views smoothly fade eye-through out
    geom = _new("ShaderNodeNewGeometry", (1700, -1180))
    head_fwd = _new("ShaderNodeCombineXYZ", (1700, -1300))
    head_fwd.inputs[0].default_value = 0.0
    head_fwd.inputs[1].default_value = -1.0
    head_fwd.inputs[2].default_value = 0.0

    dot_v = _new("ShaderNodeVectorMath", (1920, -1200))
    dot_v.operation = "DOT_PRODUCT"
    nt.links.new(geom.outputs["Incoming"], dot_v.inputs[0])
    nt.links.new(head_fwd.outputs["Vector"], dot_v.inputs[1])

    ang_mask = _new("ShaderNodeMapRange", (2120, -1200))
    ang_mask.clamp = True
    ang_mask.inputs["From Min"].default_value = 0.30
    ang_mask.inputs["From Max"].default_value = 1.00
    ang_mask.inputs["To Min"].default_value = 0.0
    ang_mask.inputs["To Max"].default_value = 1.0
    nt.links.new(dot_v.outputs["Value"], ang_mask.inputs["Value"])

    mul = _new("ShaderNodeMath", (2320, -1320))
    mul.operation = "MULTIPLY"
    mul.use_clamp = True
    nt.links.new(front_mask.outputs["Result"], mul.inputs[0])
    nt.links.new(ang_mask.outputs["Result"], mul.inputs[1])

    aov = _new("ShaderNodeOutputAOV", (2520, -1320))
    aov.aov_name = "zzz_hair"
    nt.links.new(mul.outputs["Value"], aov.inputs["Value"])


def _wire_constant_aov(mat, aov_name: str, value: float = 1.0):
    """Emit a constant AOV (zzz_eyes or zzz_brows) from a dedicated eye/brow material (PMX or separate eye mesh)."""
    if mat is None or not mat.use_nodes:
        return
    # EEVEE skips OUTPUT_AOV on BLENDED materials; ensure DITHERED so AOV writes cleanly
    if getattr(mat, "surface_render_method", "DITHERED") == "BLENDED":
        mat.surface_render_method = "DITHERED"
    nt = mat.node_tree
    for n in [n for n in nt.nodes if n.type == "OUTPUT_AOV" and n.aov_name == aov_name]:
        nt.nodes.remove(n)
    aov = nt.nodes.new("ShaderNodeOutputAOV")
    aov.aov_name = aov_name
    aov.inputs["Value"].default_value = float(value)
    aov.location = (1800, -900 if aov_name == "zzz_eyes" else -1050)


def _tag_fbx_face_auto_masks(face_ob, face_mat_idx):
    """On a game FBX Face mesh, extract exact zzz_eye_mask (vcol A > 0.5 in upper face)
    and zzz_brow_mask (from brow-up shape key) onto DITHERED face material.
    """
    me = face_ob.data
    n_verts = len(me.vertices)
    if n_verts == 0:
        return 0, 0

    # 1. Eyebrow vertices via brow shape key (works across ZZZ characters: Fac_Ebr_Up / Ebr_Up / 眉上)
    brow_v = set()
    if me.shape_keys and me.shape_keys.key_blocks:
        basis = me.shape_keys.key_blocks[0]
        ebr_key = None
        for kb in me.shape_keys.key_blocks:
            kl = kb.name.lower()
            if "ebr_up" in kl or "eyebrow_up" in kl or "眉上" in kb.name or "まゆ上" in kb.name:
                ebr_key = kb
                break
        if ebr_key is not None:
            deltas = np.array([(ebr_key.data[i].co - basis.data[i].co).length for i in range(n_verts)], dtype=np.float32)
            dmax = float(deltas.max())
            if dmax > 1e-4:
                brow_v = set(np.where(deltas >= max(dmax * 0.45, 0.0015))[0].tolist())

    # 2. Eye/lash/brow cards via Vertex Color Alpha > 0.5 in upper half of face mesh (excludes mouth)
    col_attr = me.color_attributes.get("Attribute") or (me.color_attributes[0] if len(me.color_attributes) > 0 else None)
    carr = None
    if col_attr is not None and col_attr.domain == "CORNER" and len(col_attr.data) == len(me.loops):
        buf = np.empty(len(me.loops) * 4, dtype=np.float32)
        col_attr.data.foreach_get("color_srgb", buf)
        carr = buf.reshape(-1, 4)

    # Height cutoff: compute Z span ONLY across polygons of the face material (works for merged PMX & split FBX!)
    face_v_set = set()
    for p in me.polygons:
        if p.material_index == face_mat_idx:
            face_v_set.update(p.vertices)
    if not face_v_set:
        return 0, 0
    zs = np.array([me.vertices[v].co.z for v in face_v_set], dtype=np.float32)
    z_min, z_max = float(zs.min()), float(zs.max())
    z_cut = z_min + (z_max - z_min) * 0.38

    brow_vals = np.zeros(n_verts, dtype=np.float32)
    eye_vals = np.zeros(n_verts, dtype=np.float32)

    for p in me.polygons:
        if p.material_index != face_mat_idx:
            continue
        pverts = list(p.vertices)
        if brow_v and all(v in brow_v for v in pverts):
            for v in pverts:
                brow_vals[v] = 1.0
        elif carr is not None:
            pa = float(carr[list(p.loop_indices), 3].mean())
            pz = sum(me.vertices[v].co.z for v in pverts) / len(pverts)
            if pa > 0.5 and pz >= z_cut:
                for v in pverts:
                    eye_vals[v] = 1.0

    for aname, arr in (("zzz_brow_mask", brow_vals), ("zzz_eye_mask", eye_vals)):
        if aname in me.attributes:
            me.attributes.remove(me.attributes[aname])
        at = me.attributes.new(aname, "FLOAT", "POINT")
        at.data.foreach_set("value", arr)

    face_mat = me.materials[face_mat_idx]
    if face_mat and face_mat.use_nodes:
        nt = face_mat.node_tree
        for n in [n for n in nt.nodes if n.get("zzz_face_auto_aov") or (n.type == "OUTPUT_AOV" and n.aov_name in ("zzz_eyes", "zzz_brows"))]:
            nt.nodes.remove(n)
        for aname, aov_name, yoff in (("zzz_brow_mask", "zzz_brows", -1050), ("zzz_eye_mask", "zzz_eyes", -900)):
            a_node = nt.nodes.new("ShaderNodeAttribute")
            a_node.attribute_name = aname
            a_node.location = (1600, yoff)
            a_node["zzz_face_auto_aov"] = True
            aov_n = nt.nodes.new("ShaderNodeOutputAOV")
            aov_n.aov_name = aov_name
            aov_n.location = (1820, yoff)
            aov_n["zzz_face_auto_aov"] = True
            nt.links.new(a_node.outputs["Fac"], aov_n.inputs["Value"])

    return int(eye_vals.sum()), int(brow_vals.sum())


def _get_or_create_hide_hair_gn(hair_indices):
    """Build a tiny Geometry Nodes modifier that deletes polygons matching any index in hair_indices.
    Used non-destructively on a linked-mesh proxy in ZZZ_EyePass when a PMX character has Hair+Face in one mesh!
    """
    ng = bpy.data.node_groups.get(HIDE_HAIR_GN_NAME)
    if ng is not None:
        bpy.data.node_groups.remove(ng)
    ng = bpy.data.node_groups.new(HIDE_HAIR_GN_NAME, "GeometryNodeTree")
    ng.interface.new_socket(name="Geometry", in_out="INPUT", socket_type="NodeSocketGeometry")
    ng.interface.new_socket(name="Geometry", in_out="OUTPUT", socket_type="NodeSocketGeometry")

    gin = ng.nodes.new("NodeGroupInput")
    gout = ng.nodes.new("NodeGroupOutput")
    mat_idx = ng.nodes.new("GeometryNodeInputMaterialIndex")

    prev_bool = None
    for i, hidx in enumerate(sorted(hair_indices)):
        cmp_n = ng.nodes.new("FunctionNodeCompare")
        cmp_n.data_type = "INT"
        cmp_n.operation = "EQUAL"
        cmp_n.inputs["B"].default_value = int(hidx)
        cmp_n.location = (100, -160 * i)
        ng.links.new(mat_idx.outputs["Material Index"], cmp_n.inputs["A"])
        if prev_bool is None:
            prev_bool = cmp_n.outputs["Result"]
        else:
            or_n = ng.nodes.new("FunctionNodeBooleanMath")
            or_n.operation = "OR"
            or_n.location = (300, -160 * i)
            ng.links.new(prev_bool, or_n.inputs[0])
            ng.links.new(cmp_n.outputs["Result"], or_n.inputs[1])
            prev_bool = or_n.outputs["Boolean"]

    del_n = ng.nodes.new("GeometryNodeDeleteGeometry")
    del_n.domain = "FACE"
    del_n.location = (520, 0)
    ng.links.new(gin.outputs["Geometry"], del_n.inputs["Geometry"])
    if prev_bool is not None:
        ng.links.new(prev_bool, del_n.inputs["Selection"])
    ng.links.new(del_n.outputs["Geometry"], gout.inputs["Geometry"])
    return ng


def setup_eye_through_pipeline(context, settings):
    """One-click Eye/Brow-Through-Hair setup (supports both FBX multi-mesh and PMX single-mesh)."""
    scene = context.scene
    arm = settings.target_armature
    if arm is None:
        raise ValueError("请先选择角色骨骼 (Armature)")

    meshes = detect.get_armature_meshes(arm)
    if not meshes:
        raise ValueError(f"骨骼 '{arm.name}' 下未找到角色网格")

    head_bone = settings.head_bone or detect.find_head_bone(arm)
    settings.head_bone = head_bone
    head_empty, axis_idx, sign = _ensure_head_tracker(scene, arm, head_bone)

    # 1. Resolve Hair / Eye / Brow / FaceAuto assignments from settings.slots
    hair_mats = []
    hair_obs_and_indices = []  # [(ob, set(mat_indices) or None)]
    eye_obs_needed = set()
    face_auto_hits = 0
    direct_eye_mats = 0
    direct_brow_mats = 0

    slot_by_key = {s.slot_key: s for s in settings.slots}
    fmt = detect.resolve_model_format(settings)

    # Track which objects have hair slots vs eye/face slots
    ob_hair_indices = {}
    ob_eye_slots = {}

    for ob in meshes:
        me = ob.data
        orig_slots = list(me.get("zzz_slots", []))
        for idx, mat in enumerate(list(me.materials)):
            if mat is None or mat.name.startswith("ZZZ_Outline"):
                continue
            base_name = orig_slots[idx] if idx < len(orig_slots) and orig_slots[idx] else mat.name.split(".")[0]
            kind_guess = detect.infer_kind_from_name(base_name, ob.name)
            if "hair" in ob.name.lower() and "shadow" not in ob.name.lower() and kind_guess == "body":
                kind_guess = "hair"
            key = f"{ob.name}::{idx}::{base_name}" if fmt == "PMX" else f"{base_name}::{kind_guess}"
            slot_item = slot_by_key.get(key) or next(
                (s for s in settings.slots if s.object_name == ob.name and s.slot_index == idx), None
            )
            role = slot_item.eye_through_role if slot_item else (
                "HAIR" if kind_guess == "hair" else
                "EYE" if kind_guess == "eye" else
                "BROW" if kind_guess == "brow" else
                "FACE_AUTO" if (kind_guess == "face" and fmt == "FBX") else "NONE"
            )

            if role == "HAIR":
                # If this material is also used on a non-hair object, duplicate it exclusively for hair!
                used_on_other_body = any(
                    o != ob and mat in list(o.data.materials) and "hair" not in o.name.lower()
                    for o in meshes
                )
                if used_on_other_body:
                    dup_name = mat.name + "_HairEyePass"
                    hair_mat = bpy.data.materials.get(dup_name) or mat.copy()
                    hair_mat.name = dup_name
                    me.materials[idx] = hair_mat
                    mat = hair_mat
                if mat not in hair_mats:
                    hair_mats.append(mat)
                ob_hair_indices.setdefault(ob, set()).add(idx)

            elif role == "FACE_AUTO":
                ev, bv = _tag_fbx_face_auto_masks(ob, idx)
                face_auto_hits += (ev + bv)
                eye_obs_needed.add(ob)
                ob_eye_slots.setdefault(ob, set()).add(idx)

            elif role == "EYE":
                # Keep BLENDED/PREMUL eye highlight overlays untouched when FACE_AUTO tags DITHERED face;
                # if no FACE_AUTO hits exist, the fallback below enables direct EYE AOV cleanly.
                if getattr(mat, "surface_render_method", "DITHERED") != "BLENDED":
                    _wire_constant_aov(mat, "zzz_eyes", 1.0)
                    direct_eye_mats += 1
                eye_obs_needed.add(ob)
                ob_eye_slots.setdefault(ob, set()).add(idx)

            elif role == "BROW":
                _wire_constant_aov(mat, "zzz_brows", 1.0)
                direct_brow_mats += 1
                eye_obs_needed.add(ob)
                ob_eye_slots.setdefault(ob, set()).add(idx)

    # If FBX had no vcol FACE_AUTO hits, fall back to wiring direct EYE materials as DITHERED
    if face_auto_hits == 0 and direct_eye_mats == 0:
        for ob, s_indices in ob_eye_slots.items():
            for idx in s_indices:
                mat = ob.data.materials[idx]
                if mat and ("eye" in mat.name.lower() or "目" in mat.name):
                    _wire_constant_aov(mat, "zzz_eyes", 1.0)
                    direct_eye_mats += 1

    if not hair_mats:
        raise ValueError("未找到标记为「前刘海 (HAIR)」的材质：请在贴图清单中把头发材质的眼透角色设为“前刘海”。")
    if not eye_obs_needed:
        raise ValueError("未找到标记为「眼睛/眉毛/脸部」的眼透目标材质。")

    # 2. Wire view-angle + front-bangs zzz_hair AOV on all hair materials
    for ob, h_idxs in ob_hair_indices.items():
        hair_obs_and_indices.append((ob, h_idxs if len(ob.data.materials) > 1 else None))
    min_fwd, max_fwd = _compute_hair_forward_span(hair_obs_and_indices, head_empty, axis_idx, sign)
    for hmat in hair_mats:
        _wire_hair_aov(hmat, head_empty, axis_idx, sign, min_fwd, max_fwd, settings.bangs_front_threshold)

    # 3. Configure ZZZ_EyePass Collection & View Layer
    # IMPORTANT: Objects linked directly in root `scene.collection` cannot be excluded from a View Layer!
    # Ensure character meshes that must NOT appear in ZZZ_EyePass (e.g. Hair/Body/merged PMX) live inside
    # a child collection so ZZZ_EyePass can cleanly exclude them while keeping Main View Layer unchanged.
    char_col_name = f"ZZZ_Character_{arm.name}"
    char_col = bpy.data.collections.get(char_col_name)
    moved_any = False
    for ob in meshes:
        if ob.name in scene.collection.objects:
            if char_col is None:
                char_col = bpy.data.collections.new(char_col_name)
                scene.collection.children.link(char_col)
            if ob.name not in char_col.objects:
                char_col.objects.link(ob)
            scene.collection.objects.unlink(ob)
            moved_any = True
    if moved_any and arm.name in scene.collection.objects:
        if arm.name not in char_col.objects:
            char_col.objects.link(arm)
        scene.collection.objects.unlink(arm)

    col = bpy.data.collections.get(EYE_LAYER) or bpy.data.collections.new(EYE_LAYER)
    if col.name not in scene.collection.children:
        scene.collection.children.link(col)

    # Clear previous proxies in EYE_LAYER
    for old in list(col.objects):
        if old.get(PROXY_TAG):
            bpy.data.objects.remove(old, do_unlink=True)
        else:
            col.objects.unlink(old)

    proxy_count = 0
    for ob in eye_obs_needed:
        if ob in ob_hair_indices:
            # Merged single-mesh PMX containing BOTH Hair and Face/Eyes!
            # Create a linked-mesh proxy (zero memory copy, 100% live armature & shape-key sync)
            # that removes outlines and deletes Hair polygons in ZZZ_EyePass!
            proxy = ob.copy()
            proxy.name = f"ZZZ_EyePass_Proxy_{ob.name}"
            proxy[PROXY_TAG] = True
            col.objects.link(proxy)
            for md in list(proxy.modifiers):
                if md.type == "NODES" and (md.name.startswith("ZZZ_Outline") or md.name.startswith("ZZZ_HullNormal")):
                    proxy.modifiers.remove(md)
            gn = _get_or_create_hide_hair_gn(ob_hair_indices[ob])
            md = proxy.modifiers.new(HIDE_HAIR_GN_NAME, "NODES")
            md.node_group = gn
            proxy_count += 1
        else:
            # Separate Face mesh (FBX): link directly into ZZZ_EyePass
            if ob.name not in col.objects:
                col.objects.link(ob)

    main_vl = scene.view_layers[0]
    eye_vl = scene.view_layers.get(EYE_LAYER) or scene.view_layers.new(EYE_LAYER)
    for lc in main_vl.layer_collection.children:
        if lc.collection == col:
            lc.exclude = True
    for lc in eye_vl.layer_collection.children:
        lc.exclude = (lc.collection != col)
    eye_vl.use_pass_combined = True

    for vl in (main_vl, eye_vl):
        for aov_name in AOV_NAMES:
            if aov_name not in vl.aovs:
                a = vl.aovs.add()
                a.name = aov_name
                a.type = "VALUE"

    # Refresh compositor if already present so ZZZ_EyePass hooks in immediately
    from . import compositor
    if compositor.has_zzz_compositor(scene):
        compositor.build_compositor(scene, settings)

    info = (
        f"眼透管线已就绪 ({fmt})：刘海材质 {len(hair_mats)} 个，"
        f"眼/眉标记(顶点:{face_auto_hits} / 材质:{direct_eye_mats}+{direct_brow_mats})"
        + (f"，单网格防遮挡代理 {proxy_count} 个" if proxy_count else "")
    )
    settings.last_status = info
    return info
