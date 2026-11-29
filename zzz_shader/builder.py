"""One-click ZZZ GAME material, outline, and Face SDF rig builder for both FBX and PMX models.
Features:
- Smart PMX eye Z-buffer & alpha handling (prevents white sclera from covering iris)
- Shader & outline material deduplication (reduces EEVEE shader count & RAM by ~75% on separated PMX)
- Clean face SDF lighting even when no HairShadow caster mesh exists (PMX)
- Automatic showcase cameras, lights, and optional 3-layer looping background
"""
import json
from pathlib import Path

import bpy
import numpy as np

from . import blk_extractor, compositor, detect, lighting, presets, scanner, showcase, transfer


def _engine_modules():
    from .engine import character, core, native_color, native_resolve
    return character, core, native_color, native_resolve


def _clear_mods(ob, prefix):
    for md in list(ob.modifiers):
        if md.type == "NODES" and (md.node_group is None or md.node_group.name.startswith(prefix)):
            ob.modifiers.remove(md)


def _after_armature(ob, md):
    types = [m.type for m in ob.modifiers]
    if "ARMATURE" in types:
        ob.modifiers.move(ob.modifiers.find(md.name), types.index("ARMATURE") + 1)


def _gn_ids(ng):
    return {s.name: s.identifier for s in ng.interface.items_tree if getattr(s, "in_out", "") == "INPUT"}


def _prepare_texture_table(settings, core):
    """Build wardrobe_texture_files dict so core.img(stem, noncolor) resolves every
    scanned texture and extra MatCap cleanly regardless of subfolder or file extension.
    """
    table = {}
    for p in scanner.index_directory(settings.tex_dir, scanner.IMAGE_EXTS):
        key = p.stem + ".png"
        if key not in table:
            table[key] = str(p)
        low_key = p.stem.lower() + ".png"
        if low_key not in table:
            table[low_key] = str(p)

    for item in settings.slots:
        for attr in ("tex_d", "tex_n", "tex_m", "tex_a", "tex_eye_lut"):
            val = getattr(item, attr, "")
            if val:
                p = Path(bpy.path.abspath(val))
                if p.is_file():
                    table[p.stem + ".png"] = str(p)

    if settings.custom_face_sdf:
        p = Path(bpy.path.abspath(settings.custom_face_sdf))
        if p.is_file():
            table[p.stem + ".png"] = str(p)

    if presets.DEFAULT_EYE_LUT_PNG.is_file():
        table.setdefault("Eye_E.png", str(presets.DEFAULT_EYE_LUT_PNG))

    core.P["wardrobe_texture_files"] = table
    core.P.pop("_wardrobe_images", None)
    if settings.tex_dir:
        core.TEX_DIRS[:] = [bpy.path.abspath(settings.tex_dir)]
    if settings.mat_dir:
        core.MAT_DIRS[:] = [bpy.path.abspath(settings.mat_dir)]
    return table


def _load_slot_params(item, core):
    if item.mat_json:
        jp = Path(bpy.path.abspath(item.mat_json))
        if jp.is_file():
            try:
                data = json.loads(jp.read_text(encoding="utf-8-sig"))
                prm = core.params_from_data(data)
                fl = prm.get("floats") or {}
                return prm, fl
            except Exception:
                pass
    prm = presets.default_material_params(item.kind)
    return prm, prm["floats"]


def _stem_or_none(path_str: str):
    if not path_str:
        return None
    p = Path(bpy.path.abspath(path_str))
    return p.stem if p.is_file() else None


def _can_use_premul_eye(me, slot_idx: int, has_baked_lut: bool) -> bool:
    """Guard against glowing white eyes caused by PREMUL (AddShader) when vertex alpha is missing or constant 1.0."""
    loop_ids = [li for p in me.polygons if p.material_index == slot_idx for li in p.loop_indices]
    if not loop_ids:
        return False
    idx_arr = np.array(loop_ids, dtype=np.int32)
    if has_baked_lut:
        at = me.attributes.get("zzz_eye")
        if at is None or len(at.data) != len(me.loops):
            return False
        buf = np.empty(len(me.loops) * 4, dtype=np.float32)
        at.data.foreach_get("color", buf)
        alpha = buf.reshape(-1, 4)[idx_arr, 3]
        return float(alpha.mean()) > 0.25
    ca = me.color_attributes.get("Attribute")
    if ca is None or ca.domain != "CORNER" or len(ca.data) != len(me.loops):
        return False
    buf = np.empty(len(me.loops) * 4, dtype=np.float32)
    ca.data.foreach_get("color_srgb", buf)
    v_alpha = buf.reshape(-1, 4)[idx_arr, 3]
    return float((1.0 - v_alpha).mean()) > 0.25


def _slot_uv_has_transparency(me, slot_idx: int, tex_stem: str, core, alpha_cache: dict) -> bool:
    """Inspect the diffuse texture's actual alpha channel at this slot's UV coordinates.
    Returns True ONLY if the slot actually samples transparent/cutout pixels (texA < 0.90).
    Opaque PMX eye layers (005_目 iris, 008_白目 sclera, 004_睫 lashes) sample texA=1.0 and MUST
    use opaque DITHERED rendering so the Z-buffer sorts iris properly in front of sclera!
    """
    if not tex_stem or len(me.uv_layers) == 0:
        return False
    loop_ids = [li for p in me.polygons if p.material_index == slot_idx for li in p.loop_indices]
    if not loop_ids:
        return False
    if tex_stem not in alpha_cache:
        try:
            im = core.img(tex_stem, False)
            w, h = im.size
            if w <= 0 or h <= 0:
                alpha_cache[tex_stem] = None
            else:
                buf = np.empty(w * h * 4, dtype=np.float32)
                im.pixels.foreach_get(buf)
                alpha_cache[tex_stem] = (w, h, buf.reshape(h, w, 4)[:, :, 3].copy())
        except Exception:
            alpha_cache[tex_stem] = None
    entry = alpha_cache[tex_stem]
    if entry is None:
        return False
    w, h, alpha_plane = entry
    uv_data = me.uv_layers[0].data
    # Sample up to 512 loops evenly across the slot (fast, <0.2 ms)
    step = max(1, len(loop_ids) // 512)
    sampled = loop_ids[::step]
    us = np.array([uv_data[li].uv.x for li in sampled], dtype=np.float32) % 1.0
    vs = np.array([uv_data[li].uv.y for li in sampled], dtype=np.float32) % 1.0
    xs = np.clip((us * w).astype(np.int32), 0, w - 1)
    ys = np.clip((vs * h).astype(np.int32), 0, h - 1)
    vals = alpha_plane[ys, xs]
    return bool((vals < 0.90).mean() > 0.05)


def _ensure_uv0_alias(me):
    if len(me.uv_layers) == 0:
        return
    if "UV0" not in me.uv_layers:
        me.uv_layers[0].name = "UV0"


def _cleanup_unused_datablocks(old_mats):
    """Free replaced old MMD/temporary materials and orphaned duplicate images to keep RAM low."""
    for m in old_mats:
        try:
            if m and m.users == 0:
                bpy.data.materials.remove(m)
        except Exception:
            pass
    for im in list(bpy.data.images):
        try:
            if im.users == 0 and not im.packed_file and im.source == "FILE":
                bpy.data.images.remove(im)
        except Exception:
            pass


def build_character_shaders(context, settings):
    """Execute one-click ZZZ shader build on the target armature (FBX or PMX)."""
    character, core, native_color, native_resolve = _engine_modules()
    scene = context.scene
    arm = settings.target_armature
    if arm is None:
        raise ValueError("请先选择角色骨骼 (Armature)")

    meshes = detect.get_armature_meshes(arm)
    if not meshes:
        raise ValueError(f"骨骼 '{arm.name}' 下没有找到角色网格")

    if len(settings.slots) == 0:
        scanner.scan_character_slots(context, settings)

    fmt = detect.resolve_model_format(settings)
    notes = []

    # 1. Optional geometry stream recovery (FBX .npz or auto-extract from local ZenlessZoneZero_Data .blk)
    #    or Reference FBX -> PMX spatial Data Transfer
    if fmt == "FBX":
        if not settings.npz_streams_path and settings.auto_extract_blk and settings.game_data_dir:
            npz_out, ext_cnt = blk_extractor.extract_streams_from_game_dir(
                meshes, settings.game_data_dir, settings.header_probe_exe
            )
            settings.npz_streams_path = npz_out
            notes.append(f"BLK自动提取:{ext_cnt}网格")
        if settings.restore_npz_streams and settings.npz_streams_path:
            u_cnt, c_cnt = transfer.restore_npz_streams(meshes, settings.npz_streams_path)
            if u_cnt == 0 and c_cnt == 0:
                u_cnt, c_cnt = transfer.transfer_from_npz_spatial(context, meshes, settings.npz_streams_path)
                notes.append(f"NPZ空间迁移 UV:{u_cnt} 顶点色:{c_cnt}")
            else:
                notes.append(f"NPZ回填 UV:{u_cnt} 顶点色:{c_cnt}")
    elif fmt == "PMX" and settings.transfer_from_fbx and settings.ref_fbx_path:
        u_cnt, c_cnt, ratio = transfer.transfer_from_reference_fbx(context, arm, meshes, settings.ref_fbx_path)
        notes.append(f"FBX投射 UV:{u_cnt} 顶点色:{c_cnt} (缩放{ratio:.3f})")
    elif fmt == "PMX" and settings.restore_npz_streams and settings.npz_streams_path:
        u_cnt, c_cnt = transfer.transfer_from_npz_spatial(context, meshes, settings.npz_streams_path)
        notes.append(f"NPZ空间迁移 UV:{u_cnt} 顶点色:{c_cnt}")

    # 2. Setup EEVEE scene, lighting, and GAME preset
    character.setup_scene(scene)
    character.set_preset("GAME", {
        "outline_body": character.DEFAULT_P["outline_body"] * settings.outline_scale,
        "outline_hair": character.DEFAULT_P["outline_hair"] * settings.outline_scale,
        "outline_face": character.DEFAULT_P["outline_face"] * settings.outline_scale,
    })
    native_resolve.register_passes(scene)
    native_color.register_passes(scene)
    _prepare_texture_table(settings, core)
    sun = lighting.apply_body_shadow(scene, settings)

    # Pre-scan for HairShadow caster mesh so Face shader knows whether ZZZ_HairShadowLight will exist!
    hairshadow_obs = [ob for ob in meshes if "hairshadow" in ob.name.lower()]
    has_hair_shadow = len(hairshadow_obs) > 0

    for ob in meshes:
        me = ob.data
        _ensure_uv0_alias(me)
        if "zzz_slots" not in me:
            me["zzz_slots"] = [m.name.split(".")[0] if m else "" for m in me.materials]
        character.bake_surface_flags(me)
        if settings.hide_weapon and detect.infer_kind_from_name(ob.name, ob.name) == "weapon":
            ob.hide_viewport = True
            ob.hide_render = True

    # 3. Build deduplicated materials (huge RAM/VRAM & EEVEE compile-time savings on separated PMX!)
    slot_lookup = {item.slot_key: item for item in settings.slots}
    alpha_cache = {}
    built_by_sig = {}
    built_count = 0
    assigned_count = 0
    slot_meta = {}
    face_obs = []
    replaced_old_mats = set()

    for ob in meshes:
        me = ob.data
        orig_slots = list(me.get("zzz_slots", []))
        for idx, old_mat in enumerate(list(me.materials)):
            if old_mat is None:
                continue
            base_name = orig_slots[idx] if idx < len(orig_slots) and orig_slots[idx] else old_mat.name.split(".")[0]
            if base_name.startswith("ZZZ_Outline"):
                continue

            kind_guess = detect.infer_kind_from_name(base_name, ob.name)
            if "hair" in ob.name.lower() and "shadow" not in ob.name.lower() and kind_guess == "body":
                kind_guess = "hair"
            if "hairshadow" in ob.name.lower():
                kind_guess = "hairshadow"

            key = f"{ob.name}::{idx}::{base_name}" if fmt == "PMX" else f"{base_name}::{kind_guess}"
            item = slot_lookup.get(key)
            if item is None:
                item = next((s for s in settings.slots if s.object_name == ob.name and s.slot_index == idx), None)
            if item is None or item.kind == "skip":
                # Hide redundant MMD fake-specular hair overlay shells (e.g. 015_发+ / spa_h) when marked skip
                if item is not None and item.kind == "skip" and "spa_h" in item.status_note.lower() and len(me.materials) == 1:
                    ob.hide_viewport = True
                    ob.hide_render = True
                continue

            if item.kind == "hairshadow":
                if ob not in hairshadow_obs:
                    hairshadow_obs.append(ob)
                continue

            D = _stem_or_none(item.tex_d)
            if not D:
                continue

            N = _stem_or_none(item.tex_n)
            if item.kind == "face" and not N and settings.custom_face_sdf:
                N = _stem_or_none(settings.custom_face_sdf)
            M = _stem_or_none(item.tex_m)
            A = _stem_or_none(item.tex_a)
            EYE_LUT = _stem_or_none(item.tex_eye_lut)
            prm, fl = _load_slot_params(item, core)
            kind = item.kind
            mmd_alpha = float(getattr(item, "mmd_alpha", 1.0))

            # Determine exact alpha mode & deduplication signature before building heavy node tree
            alpha_mode = None
            const_alpha = None
            use_lut = False
            iris_fx = False
            native_opacity = False
            if kind == "eye":
                if EYE_LUT:
                    res = character.bake_eye_lut(me, EYE_LUT)
                    use_lut = not res.startswith("skipped")
                if use_lut and _can_use_premul_eye(me, idx, has_baked_lut=True):
                    alpha_mode = "PREMUL"
                elif _can_use_premul_eye(me, idx, has_baked_lut=False):
                    alpha_mode = "PREMUL"
                    use_lut = False
                    iris_fx = True
                else:
                    use_lut = False
                    has_tex_a = _slot_uv_has_transparency(me, idx, D, core, alpha_cache)
                    if mmd_alpha < 0.98 or has_tex_a:
                        # Semi-transparent eye glow (006_目光) or eye shadow (012_目影): blend softly over opaque iris
                        alpha_mode = "BLEND"
                        const_alpha = mmd_alpha if mmd_alpha < 0.98 else None
                    else:
                        # Opaque iris (005_目), sclera (008_白目), lashes (004_睫): MUST be DITHERED so Z-buffer sorts properly!
                        alpha_mode = None
            elif kind == "brow":
                alpha_mode = core.P["lash_alpha_mode"]
            elif kind == "hair":
                # ZZZ hair meshes (前发/后发) are opaque DITHERED (eye-through uses ZZZ_EyePass AOV, not BLENDED!).
                # Only treat dedicated transparent overlays (mmd_alpha < 0.98) as BLENDED.
                if fmt == "PMX" and mmd_alpha < 0.98:
                    alpha_mode = "BLEND"
                    const_alpha = mmd_alpha
            elif kind == "body" or kind == "weapon":
                blend = (fl.get("_DstBlend", 0) == 10) or (fmt == "PMX" and mmd_alpha < 0.98)
                if fmt == "PMX" and not blend and (D.endswith("+") or _slot_uv_has_transparency(me, idx, D, core, alpha_cache)):
                    blend = True
                if blend:
                    alpha_mode = "BLEND"
                    native_opacity = (fl.get("_DstBlend", 0) == 10 and fl.get("_Surface", 0) == 0 and fl.get("_SrcBlend", 1) == 1 and bool(A))
                    if not native_opacity:
                        const_alpha = mmd_alpha if mmd_alpha < 0.98 else None

            # Deduplicate identical shader configurations across separated PMX meshes!
            sig = (
                kind,
                item.mat_json or "",
                D, N or "", M or "", A or "",
                alpha_mode or "OPAQUE",
                round(const_alpha, 2) if const_alpha is not None else -1.0,
                bool(use_lut),
                bool(iris_fx),
                bool(native_opacity),
                bool(has_hair_shadow) if kind == "face" else False,
                item.eye_through_role if item.eye_through_role == "HAIR" else "",
            )

            if sig in built_by_sig:
                mat = built_by_sig[sig]
            else:
                clean_name = base_name.replace("MAT_", "").replace("ZZZ_", "")
                if kind == "hair" and "hair" not in clean_name.lower():
                    zn = f"ZZZ_{clean_name}_Hair"
                elif fmt == "PMX":
                    tag = f"_{alpha_mode}" if alpha_mode else ""
                    zn = f"ZZZ_{kind}_{D[:24]}{tag}"
                else:
                    zn = f"ZZZ_{clean_name}"

                # Ensure unique name if a different signature collided on zn
                if zn in bpy.data.materials and bpy.data.materials[zn] not in built_by_sig.values():
                    # Safe reuse of existing ZZZ material name from previous build
                    pass
                elif zn in bpy.data.materials and any(m.name == zn for m in built_by_sig.values()):
                    zn = f"{zn}_{len(built_by_sig)}"

                if kind == "face":
                    mat = core.build_toon(
                        zn, D, None, None, None, prm, "face",
                        face_center=None, sdf=N, has_hair_shadow=has_hair_shadow,
                    )
                elif kind == "eye":
                    mat = core.build_toon(
                        zn, D, None, None, None, prm, "eye",
                        alpha_mode=alpha_mode, const_alpha=const_alpha,
                        iris_fx=iris_fx, eye_lut=use_lut,
                    )
                elif kind == "brow":
                    mat = core.build_toon(zn, D, None, None, None, prm, "eye", alpha_mode=alpha_mode)
                elif kind == "hair":
                    mat = core.build_toon(
                        zn, D, N, M, A, prm, "hair",
                        alpha_mode=alpha_mode, const_alpha=const_alpha,
                    )
                else:
                    mat = core.build_toon(
                        zn, D, N, M, A, prm, "body",
                        silk_fx=False,
                        alpha_mode=alpha_mode,
                        alpha_tex=A if native_opacity else None,
                        const_alpha=const_alpha,
                    )
                    if native_opacity:
                        mat.use_transparency_overlap = True

                mat["zzz_shader_kind"] = kind
                mat["zzz_shader_slot_key"] = key
                built_by_sig[sig] = mat
                built_count += 1

            if old_mat != mat:
                replaced_old_mats.add(old_mat)
            me.materials[idx] = mat
            slot_meta[(ob.name, idx)] = (item, prm, fl, mat)
            assigned_count += 1

            if kind == "face":
                character.bake_face_bit(me)
                if ob not in face_obs:
                    face_obs.append(ob)

    # 4. Single-pass Outlines & Deduplicated Outline Materials
    ogn = core.outline_gn() if settings.use_outlines else None
    sgn = core.skin_smooth_gn() if (settings.skin_smooth and core.P["skin_smooth_level"] > 0) else None
    hgn = None
    outline_by_sig = {}

    for ob in meshes:
        if ob in hairshadow_obs:
            continue
        me = ob.data
        _clear_mods(ob, "ZZZ_SkinSmooth")
        _clear_mods(ob, "ZZZ_Outline")
        _clear_mods(ob, "ZZZ_HullNormal")

        mesh_slots = [(idx, slot_meta[(ob.name, idx)]) for idx in range(len(me.materials)) if (ob.name, idx) in slot_meta]
        if not mesh_slots:
            continue

        baked = False
        if settings.use_outlines:
            for layer in ("UV3", "UV2"):
                if layer in me.uv_layers:
                    res = core.bake_outline_normals(ob, layer)
                    if "vertices" in res:
                        hgn = hgn or core.hull_normal_gn()
                        md = ob.modifiers.new("ZZZ_HullNormal", "NODES")
                        md.node_group = hgn
                        _after_armature(ob, md)
                        baked = True
                        break

        if sgn:
            for idx, (item, prm, fl, _mat) in mesh_slots:
                idmap = _stem_or_none(item.tex_m) if item.kind == "body" else None
                if idmap and fl.get("_SkinMatId", 0) == 0:
                    md = ob.modifiers.new("ZZZ_SkinSmooth", "NODES")
                    md.node_group = sgn
                    ids = _gn_ids(sgn)
                    core.set_gn_input(md, ids["Level"], min(int(core.P["skin_smooth_level"]), 1))
                    core.set_gn_input(md, ids["Strength"], core.P["skin_smooth_strength"])
                    core.set_gn_input(md, ids["ID Map"], core.img(idmap, True))
                    break

        if not settings.use_outlines or ogn is None:
            continue

        outline_targets = [
            (idx, item, prm, fl, mat)
            for idx, (item, prm, fl, mat) in mesh_slots
            if item.kind not in ("eye", "brow", "hairshadow", "skip")
            and fl.get("_Outline", 1.0) >= 0.5
            and getattr(mat, "surface_render_method", "DITHERED") != "BLENDED"
        ]
        if not outline_targets:
            continue

        skip_indices = {
            idx for idx, (item, _p, fl, mat) in mesh_slots
            if item.kind in ("eye", "brow", "hairshadow", "skip")
            or fl.get("_Outline", 1.0) < 0.5
            or getattr(mat, "surface_render_method", "DITHERED") == "BLENDED"
        }
        if "zzz_no_outline" in me.attributes:
            me.attributes.remove(me.attributes["zzz_no_outline"])
        if skip_indices and len(me.polygons) > 0:
            mat_ids = np.empty(len(me.polygons), dtype=np.int32)
            me.polygons.foreach_get("material_index", mat_ids)
            skip_mask = np.isin(mat_ids, list(skip_indices))
            at = me.attributes.new("zzz_no_outline", "BOOLEAN", "FACE")
            at.data.foreach_set("value", skip_mask.tolist())

        primary = next((t for t in outline_targets if t[1].kind in ("body", "hair")), outline_targets[0])
        idx, item, prm, fl, _mat = primary
        D = _stem_or_none(item.tex_d)
        if not D:
            continue
        M = _stem_or_none(item.tex_m)
        kind = item.kind

        # Deduplicate outline shader materials across separated PMX objects!
        osig = (kind, D, M or "", item.mat_json or "")
        if osig in outline_by_sig:
            om = outline_by_sig[osig]
        else:
            om_name = f"ZZZ_Outline_{kind}_{D[:24]}"
            if kind == "face":
                om = core.build_outline(
                    om_name, D, prm["OutlineColor"][0],
                    core.P["outline_dark"] * 1.1, game=core.P["outline_game_color"],
                )
            else:
                om = core.build_outline(
                    om_name, D, prm["OutlineColor"], core.P["outline_dark"],
                    M, game=True if kind == "hair" else core.P["outline_game_color"],
                )
            outline_by_sig[osig] = om

        if kind == "face":
            base_w = character.DEFAULT_P["outline_face"]
        else:
            base_w = character.DEFAULT_P["outline_hair"] if kind == "hair" else character.DEFAULT_P["outline_body"]

        base_w *= fl.get("_OutlineWidth", 1.0)
        arm_scale_h = max(ob.dimensions.z, 0.1)
        if fmt == "PMX" and arm_scale_h > 4.0:
            base_w *= (arm_scale_h / 1.65)

        if om.name not in [x.name for x in me.materials if x]:
            me.materials.append(om)

        vref = character.vcol_ref(me)
        ids = _gn_ids(ogn)
        md = ob.modifiers.new("ZZZ_Outline", "NODES")
        md.node_group = ogn
        ob["zzz_base_w_ZZZ_Outline"] = float(base_w)
        core.set_gn_input(md, ids["Width"], float(base_w) * float(settings.outline_scale))
        core.set_gn_input(md, ids["Material"], om)
        only_idx = idx if (kind == "face" and len(outline_targets) == 1) else -1
        core.set_gn_input(md, ids["Only Material Index"], only_idx)
        core.set_gn_input(md, ids["Z Offset"], core.P["outline_zoffset_hair"] if kind == "hair" else 0.0)
        core.set_gn_input(md, ids["Baked Normal"], 1.0 if (baked and core.P["outline_baked_normal"]) else 0.0)
        core.set_gn_input(md, ids["View Plane"], core.P["outline_view_plane"])
        core.set_gn_input(md, ids["Vertex Colour Ref"], vref)
        if M and kind == "body":
            core.set_gn_input(md, ids["ID Map"], core.img(M, True))
            core.set_gn_input(md, ids["Skin Scale"], core.P["outline_skin_scale"])

    # 5. Face SDF Head Direction Rig + HairShadow setup
    if settings.bind_face_rig and face_obs:
        head_bone_name = settings.head_bone or detect.find_head_bone(arm)
        settings.head_bone = head_bone_name
        face_ob = face_obs[0]
        col = face_ob.users_collection[0] if face_ob.users_collection else scene.collection
        hd_name = "ZZZ_HeadDir_" + arm.name
        hd = bpy.data.objects.get(hd_name) or bpy.data.objects.new(hd_name, None)
        if hd.name not in col.objects:
            col.objects.link(hd)
        hd.empty_display_type = "ARROWS"
        hd.empty_display_size = 0.1
        hd.hide_render = True
        if head_bone_name and head_bone_name in arm.data.bones:
            hd.parent = arm
            hd.parent_type = "BONE"
            hd.parent_bone = head_bone_name
            hd.matrix_parent_inverse.identity()
            hd.matrix_basis.identity()
            if fmt == "PMX":
                from mathutils import Matrix
                bpy.context.view_layer.update()
                # Right-handed basis: local +Y -> world front (-Y), local -Z -> world right (+X)
                target_world_3 = Matrix((
                    (0.0,  0.0, -1.0),
                    (0.0, -1.0,  0.0),
                    (-1.0, 0.0,  0.0),
                ))
                bone_world_3 = hd.matrix_world.to_3x3().normalized()
                hd.matrix_basis = (bone_world_3.inverted() @ target_world_3).to_4x4()

        fv = core.face_vectors_gn()
        fv_ids = _gn_ids(fv)
        face_sun = lighting.apply_face_shadow(scene, settings) if settings.use_separate_face_light else sun
        for fob in face_obs:
            _clear_mods(fob, "ZZZ_FaceVectors")
            md = fob.modifiers.new("ZZZ_FaceVectors", "NODES")
            md.node_group = fv
            core.set_gn_input(md, fv_ids["Head"], hd)
            core.set_gn_input(md, fv_ids["Sun"], face_sun)
            _after_armature(fob, md)

        if len(face_obs) == 1 and fmt == "FBX" and has_hair_shadow:
            sun.light_linking.receiver_collection = core.ll_coll("ZZZ_LL_NotFace", face_obs, "EXCLUDE")

        if hairshadow_obs:
            hs = hairshadow_obs[0]
            hs.hide_viewport = False
            hs.hide_render = False
            hs.visible_camera = False
            hs.visible_diffuse = hs.visible_glossy = hs.visible_transmission = False
            hs.visible_volume_scatter = False
            hs.visible_shadow = True
            _clear_mods(hs, "ZZZ_CasterOffset")
            cg = core.caster_offset_gn()
            md = hs.modifiers.new("ZZZ_CasterOffset", "NODES")
            md.node_group = cg
            core.set_gn_input(
                md,
                next(s.identifier for s in cg.interface.items_tree if s.name == "Offset"),
                core.P["hair_shadow_offset"],
            )

    # Free unused old MMD materials & orphan duplicate textures
    _cleanup_unused_datablocks(replaced_old_mats)

    # 6. Auto-setup Showcase Cameras & Lights (Yuzuha reference setup)
    if settings.auto_setup_camera_lights:
        cam_full, _cam_close, _sun, hl = showcase.setup_showcase_cameras_and_lights(
            scene, arm, meshes, face_obs, hairshadow_obs, settings
        )
        notes.append("相机+灯源" + ("+刘海影灯" if hl else ""))

    # 7. Optional auto-build 3-layer scrolling looping background
    if settings.auto_scrolling_bg:
        settings.bg_mode = "SCROLLING_BG"
        compositor.build_compositor(scene, settings)
        notes.append("三层循环背景")

    summary = f"材质生成完成：复用 {built_count} 个精简着色器 → {assigned_count} 槽位 ({fmt})"
    if notes:
        summary += " · " + " / ".join(notes)
    settings.last_status = summary
    return built_count, summary
