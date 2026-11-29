"""Geometry attribute recovery:
1. Exact NPZ stream recovery (UV0~UV3 + original Vertex Colors) for FBX prefabs.
2. Reference FBX -> PMX spatial Data Transfer (UV2/UV3 baked outline normals + Vertex Colors).
"""
from pathlib import Path

import bpy
import numpy as np
from mathutils import Vector

from . import detect


def _read_array(collection, field, dtype, width):
    values = np.empty(len(collection) * width, dtype=dtype)
    collection.foreach_get(field, values)
    return values.reshape(-1, width)


def restore_npz_streams(meshes, npz_path: str):
    """Restore exact UV0..UV3 and sRGB byte/float Vertex Colors from an offline extracted .npz file."""
    path = Path(bpy.path.abspath(npz_path))
    if not path.is_file():
        raise FileNotFoundError(f".npz 文件不存在: {path}")

    by_name = {ob.name: ob for ob in meshes}
    by_base = {ob.name.split(".")[0]: ob for ob in meshes}
    restored_uv = 0
    restored_col = 0

    with np.load(path, allow_pickle=False) as source:
        mesh_names = sorted(k[:-9] for k in source.files if k.endswith(".vertices"))
        for name in mesh_names:
            ob = by_name.get(name) or by_base.get(name)
            if ob is None or ob.type != "MESH":
                continue
            me = ob.data
            positions = source[name + ".vertices"].reshape(-1, 3)
            imported = _read_array(me.vertices, "co", np.float32, 3)
            if imported.shape != positions.shape:
                continue
            expected = positions.copy()
            expected[:, 0] *= -1
            matched_geo = np.allclose(imported, expected, atol=5e-4, rtol=0)
            if not matched_geo:
                # Tolerate cm-scaled FBX imports (100x)
                matched_geo = np.allclose(imported, expected * 100.0, atol=5e-2, rtol=0)
            if not matched_geo:
                continue

            corners = _read_array(me.loops, "vertex_index", np.int32, 1).ravel()
            for index in range(4):
                label = f"UV{index}"
                key = f"{name}.uv{index}"
                if key not in source:
                    continue
                values = source[key].reshape(-1, 2)[corners]
                existing = me.uv_layers.get(label)
                if existing is None:
                    existing = me.uv_layers.new(name=label, do_init=False)
                existing.uv.foreach_set("vector", values.ravel())
                restored_uv += 1

            col_key = f"{name}.colors"
            if col_key in source:
                rgba = source[col_key].reshape(-1, 4)[corners]
                byte = np.rint(rgba * 255)
                kind = "BYTE_COLOR" if np.array_equal(byte, rgba * 255) else "FLOAT_COLOR"
                existing = me.color_attributes.get("Attribute")
                if existing is not None:
                    me.color_attributes.remove(existing)
                attr = me.color_attributes.new(name="Attribute", type=kind, domain="CORNER")
                attr.data.foreach_set("color_srgb", rgba.ravel())
                me.color_attributes.active_color = attr
                me.color_attributes.render_color_index = list(me.color_attributes).index(attr)
                if "hairshadow" in name.lower():
                    ex = me.attributes.get("zzz_caster_red")
                    if ex is not None:
                        me.attributes.remove(ex)
                    pt = me.attributes.new(name="zzz_caster_red", type="FLOAT", domain="POINT")
                    pt.data.foreach_set("value", source[col_key].reshape(-1, 4)[:, 0])
                restored_col += 1
            me.update()

    return restored_uv, restored_col


def transfer_from_npz_spatial(context, target_meshes, npz_path: str):
    """Build a temporary aligned character mesh directly from extracted .blk .npz geometry,
    transfer UV1~UV3 and original Vertex Colors via spatial Data Transfer (useful for PMX or
    modified-topology FBX), and clean up temporary datablocks.
    """
    path = Path(bpy.path.abspath(npz_path))
    if not path.is_file():
        raise FileNotFoundError(f".npz 文件不存在: {path}")

    skip_tokens = ("hairshadow", "weapon", "phone", "surfboard", "pingmu", "kuriaki", "cannon", "fx")
    before_objs = set(bpy.data.objects)
    before_meshes = set(bpy.data.meshes)
    temp_col = bpy.data.collections.new("ZZZ_TempNPZSource")
    context.scene.collection.children.link(temp_col)

    try:
        src_objs = []
        has_uvs = set()
        has_col = False
        with np.load(path, allow_pickle=False) as source:
            mesh_names = sorted(k[:-9] for k in source.files if k.endswith(".vertices"))
            for name in mesh_names:
                low = name.lower()
                if any(tok in low for tok in skip_tokens):
                    continue
                if f"{name}.indices" not in source:
                    continue
                verts = source[f"{name}.vertices"].reshape(-1, 3).copy()
                verts[:, 0] *= -1.0
                tris = source[f"{name}.indices"].reshape(-1, 3)[:, ::-1]
                if len(verts) == 0 or len(tris) == 0:
                    continue

                me = bpy.data.meshes.new(f"__zzz_npz_{name}")
                me.from_pydata(verts.tolist(), [], tris.tolist())
                me.update()
                corners = _read_array(me.loops, "vertex_index", np.int32, 1).ravel()
                for ui in (1, 2, 3):
                    uk = f"{name}.uv{ui}"
                    if uk in source:
                        uv_vals = source[uk].reshape(-1, 2)[corners]
                        layer = me.uv_layers.new(name=f"UV{ui}", do_init=False)
                        layer.uv.foreach_set("vector", uv_vals.ravel())
                        has_uvs.add(f"UV{ui}")
                ck = f"{name}.colors"
                if ck in source:
                    rgba = source[ck].reshape(-1, 4)[corners]
                    ca = me.color_attributes.new(name="Attribute", type="BYTE_COLOR", domain="CORNER")
                    ca.data.foreach_set("color_srgb", rgba.ravel())
                    has_col = True
                me.update()
                ob = bpy.data.objects.new(f"__zzz_npz_{name}", me)
                temp_col.objects.link(ob)
                src_objs.append(ob)

        if not src_objs:
            return 0, 0

        bpy.ops.object.select_all(action="DESELECT")
        for o in src_objs:
            o.select_set(True)
        context.view_layer.objects.active = src_objs[0]
        if len(src_objs) > 1:
            bpy.ops.object.join()
        src_merged = context.view_layer.objects.active

        # Align temp source bbox to target character meshes
        body_targets = [
            o for o in target_meshes
            if o.type == "MESH" and len(o.data.vertices) > 0 and "hairshadow" not in o.name.lower()
        ] or [o for o in target_meshes if o.type == "MESH" and len(o.data.vertices) > 0]
        if not body_targets:
            return 0, 0
        t_min, t_max = _world_bbox(body_targets)
        r_min, r_max = _world_bbox([src_merged])
        scale_ratio = max(t_max.z - t_min.z, 1e-4) / max(r_max.z - r_min.z, 1e-4)
        t_center = Vector(((t_min.x + t_max.x) * 0.5, (t_min.y + t_max.y) * 0.5, t_min.z))
        r_center = Vector(((r_min.x + r_max.x) * 0.5, (r_min.y + r_max.y) * 0.5, r_min.z))
        src_merged.location = t_center - r_center * scale_ratio
        src_merged.scale = (scale_ratio, scale_ratio, scale_ratio)
        context.view_layer.update()

        transferred_uvs = 0
        transferred_cols = 0
        sorted_uvs = sorted(has_uvs)
        for tgt in target_meshes:
            if tgt.type != "MESH" or len(tgt.data.polygons) == 0:
                continue
            bpy.ops.object.select_all(action="DESELECT")
            tgt.select_set(True)
            context.view_layer.objects.active = tgt
            if sorted_uvs:
                for uv_name in sorted_uvs:
                    if uv_name not in tgt.data.uv_layers:
                        tgt.data.uv_layers.new(name=uv_name)
                md = tgt.modifiers.new("ZZZ_NPZTransferUV", "DATA_TRANSFER")
                md.object = src_merged
                md.use_loop_data = True
                md.data_types_loops = {"UV"}
                md.loop_mapping = "POLYINTERP_NEAREST"
                md.layers_uv_select_src = "ALL"
                md.layers_uv_select_dst = "NAME"
                bpy.ops.object.modifier_apply(modifier=md.name)
                transferred_uvs += len(sorted_uvs)
            if has_col:
                if "Attribute" not in tgt.data.color_attributes:
                    tgt.data.color_attributes.new(name="Attribute", type="BYTE_COLOR", domain="CORNER")
                md = tgt.modifiers.new("ZZZ_NPZTransferVCol", "DATA_TRANSFER")
                md.object = src_merged
                md.use_loop_data = True
                md.data_types_loops = {"COLOR_CORNER"}
                md.loop_mapping = "POLYINTERP_NEAREST"
                md.layers_vcol_loop_select_src = "ALL"
                md.layers_vcol_loop_select_dst = "NAME"
                bpy.ops.object.modifier_apply(modifier=md.name)
                transferred_cols += 1
            tgt.data.update()
        return transferred_uvs, transferred_cols
    finally:
        for o in list(bpy.data.objects):
            if o not in before_objs:
                bpy.data.objects.remove(o, do_unlink=True)
        if temp_col.name in bpy.data.collections:
            bpy.data.collections.remove(temp_col)
        for m in list(bpy.data.meshes):
            if m not in before_meshes and m.users == 0:
                bpy.data.meshes.remove(m)


def _world_bbox(objs):
    mins = Vector((1e9, 1e9, 1e9))
    maxs = Vector((-1e9, -1e9, -1e9))
    for ob in objs:
        if ob.type != "MESH" or len(ob.data.vertices) == 0:
            continue
        for corner in ob.bound_box:
            w = ob.matrix_world @ Vector(corner)
            mins.x = min(mins.x, w.x); mins.y = min(mins.y, w.y); mins.z = min(mins.z, w.z)
            maxs.x = max(maxs.x, w.x); maxs.y = max(maxs.y, w.y); maxs.z = max(maxs.z, w.z)
    return mins, maxs


def transfer_from_reference_fbx(context, target_arm, target_meshes, ref_fbx_path: str):
    """Import a reference game FBX temporarily, align its scale/position to the PMX target,
    transfer UV2/UV3 and vertex colors via spatial Data Transfer, and clean up temporary objects.
    """
    path = Path(bpy.path.abspath(ref_fbx_path))
    if not path.is_file():
        raise FileNotFoundError(f"参考 FBX 不存在: {path}")

    before = set(bpy.data.objects)
    before_meshes = set(bpy.data.meshes)
    before_arms = set(bpy.data.armatures)
    before_mats = set(bpy.data.materials)

    try:
        from .engine import character
        ref_objs = character.import_fbx(str(path), repair_exports=True)
    except Exception:
        bpy.ops.wm.fbx_import(filepath=str(path))
        ref_objs = [o for o in bpy.data.objects if o not in before]

    ref_meshes = [
        o for o in ref_objs
        if o.type == "MESH" and "hairshadow" not in o.name.lower() and "weapon" not in o.name.lower() and "phone" not in o.name.lower()
    ]
    if not ref_meshes:
        raise ValueError("参考 FBX 中未找到可用的角色网格")

    try:
        # Join reference meshes into one temporary transfer source in world space
        temp_col = bpy.data.collections.new("ZZZ_TempRefFBX")
        context.scene.collection.children.link(temp_col)
        for o in ref_objs:
            if o.name not in temp_col.objects:
                temp_col.objects.link(o)

        # Compute bounding boxes to align FBX scale & origin to PMX
        t_min, t_max = _world_bbox(target_meshes)
        r_min, r_max = _world_bbox(ref_meshes)
        t_h = max(t_max.z - t_min.z, 1e-4)
        r_h = max(r_max.z - r_min.z, 1e-4)
        scale_ratio = t_h / r_h

        t_center_xy = Vector(((t_min.x + t_max.x) * 0.5, (t_min.y + t_max.y) * 0.5, t_min.z))
        r_center_xy = Vector(((r_min.x + r_max.x) * 0.5, (r_min.y + r_max.y) * 0.5, r_min.z))

        # Duplicate & merge reference meshes into a single aligned source mesh
        bpy.ops.object.select_all(action="DESELECT")
        joined_copies = []
        for rm in ref_meshes:
            cp = rm.copy()
            cp.data = rm.data.copy()
            cp.parent = None
            cp.matrix_world = rm.matrix_world.copy()
            # Clear armature modifiers on temp copy so it stays in rest pose
            for md in list(cp.modifiers):
                cp.modifiers.remove(md)
            temp_col.objects.link(cp)
            cp.select_set(True)
            joined_copies.append(cp)

        context.view_layer.objects.active = joined_copies[0]
        if len(joined_copies) > 1:
            bpy.ops.object.join()
        ref_merged = context.view_layer.objects.active

        # Apply scale + bottom-center alignment
        ref_merged.location = t_center_xy - r_center_xy * scale_ratio
        ref_merged.scale = (scale_ratio, scale_ratio, scale_ratio)
        bpy.context.view_layer.update()

        transferred_uvs = 0
        transferred_cols = 0

        has_ref_uvs = [l.name for l in ref_merged.data.uv_layers if l.name in ("UV1", "UV2", "UV3")]
        has_ref_col = len(ref_merged.data.color_attributes) > 0

        for tgt in target_meshes:
            if tgt.type != "MESH" or len(tgt.data.polygons) == 0:
                continue
            bpy.ops.object.select_all(action="DESELECT")
            tgt.select_set(True)
            context.view_layer.objects.active = tgt

            if has_ref_uvs:
                for uv_name in has_ref_uvs:
                    if uv_name not in tgt.data.uv_layers:
                        tgt.data.uv_layers.new(name=uv_name)
                md = tgt.modifiers.new("ZZZ_TransferUV", "DATA_TRANSFER")
                md.object = ref_merged
                md.use_loop_data = True
                md.data_types_loops = {"UV"}
                md.loop_mapping = "POLYINTERP_NEAREST"
                md.layers_uv_select_src = "ALL"
                md.layers_uv_select_dst = "NAME"
                bpy.ops.object.modifier_apply(modifier=md.name)
                transferred_uvs += len(has_ref_uvs)

            if has_ref_col:
                ref_merged.data.color_attributes[0].name = "Attribute"
                if "Attribute" not in tgt.data.color_attributes:
                    tgt.data.color_attributes.new(name="Attribute", type="BYTE_COLOR", domain="CORNER")
                md = tgt.modifiers.new("ZZZ_TransferVCol", "DATA_TRANSFER")
                md.object = ref_merged
                md.use_loop_data = True
                md.data_types_loops = {"COLOR_CORNER"}
                md.loop_mapping = "POLYINTERP_NEAREST"
                md.layers_vcol_loop_select_src = "ALL"
                md.layers_vcol_loop_select_dst = "NAME"
                bpy.ops.object.modifier_apply(modifier=md.name)
                transferred_cols += 1

            tgt.data.update()

        return transferred_uvs, transferred_cols, scale_ratio
    finally:
        # Clean up all temporary imported objects/datablocks cleanly
        temp_col = bpy.data.collections.get("ZZZ_TempRefFBX")
        for o in list(bpy.data.objects):
            if o not in before:
                bpy.data.objects.remove(o, do_unlink=True)
        if temp_col is not None:
            bpy.data.collections.remove(temp_col)
        for m in list(bpy.data.meshes):
            if m not in before_meshes and m.users == 0:
                bpy.data.meshes.remove(m)
        for a in list(bpy.data.armatures):
            if a not in before_arms and a.users == 0:
                bpy.data.armatures.remove(a)
        for mt in list(bpy.data.materials):
            if mt not in before_mats and mt.users == 0:
                bpy.data.materials.remove(mt)
