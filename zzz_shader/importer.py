"""One-click model folder discovery, PMX (via mmd_tools) / FBX import, and automatic path filling."""
import os
from pathlib import Path

import bpy

from . import detect, scanner

_PROP_KEYWORDS = ("伞", "推进器", "武器", "手机", "道具", "weapon", "item", "prop", "phone", "umbrella", "gun", "sword")


def _walk_limited(root: Path, max_depth: int = 3):
    root_depth = len(root.parts)
    for dirpath, dirnames, filenames in os.walk(root):
        cur = Path(dirpath)
        depth = len(cur.parts) - root_depth
        if depth >= max_depth:
            dirnames[:] = []
        yield cur, dirnames, filenames


def discover_folder_assets(folder_path: str) -> dict:
    """Inspect a character folder and auto-discover:
    - primary model file (.pmx preferred if present, else .fbx)
    - reference_fbx (when primary is .pmx and a character .fbx also exists)
    - best tex_dir (prioritizing RenderTex / Textures containing game _D/_N/_M PBR maps over raw Tex/)
    - best mat_dir (Materials folder containing MAT_*.json)
    - npz_streams_path (optional .npz game mesh streams)
    - custom_face_sdf (only if a Face SDF/Lightmap exists outside the chosen tex_dir)
    """
    root = Path(bpy.path.abspath(folder_path))
    if not root.is_dir():
        raise FileNotFoundError(f"模型目录不存在: {root}")

    pmx_files = []
    fbx_files = []
    npz_files = []
    json_dirs = {}
    tex_dirs_score = {}
    sdf_files = []

    for cur, _dnames, fnames in _walk_limited(root, max_depth=3):
        pbr_hits = 0
        img_hits = 0
        json_hits = 0
        for fn in fnames:
            p = cur / fn
            ext = p.suffix.lower()
            stem = p.stem.lower()
            if ext == ".pmx":
                pmx_files.append(p)
            elif ext == ".fbx":
                fbx_files.append(p)
            elif ext == ".npz":
                npz_files.append(p)
            elif ext == ".json":
                if "mat_" in stem or cur.name.lower() == "materials":
                    json_hits += 1
            elif ext in scanner.IMAGE_EXTS:
                img_hits += 1
                if stem.endswith(("_d", "_n", "_m", "_a")):
                    pbr_hits += 1
                if "sdf" in stem or ("face" in stem and "lightmap" in stem):
                    sdf_files.append(p)

        if json_hits > 0:
            json_dirs[cur] = json_hits
        if img_hits > 0:
            cname = cur.name.lower()
            bonus = 0
            if cname in ("rendertex", "render_tex"):
                bonus += 200
            elif cname in ("textures", "texture"):
                bonus += 160
            elif cname == "tex":
                bonus += 40
            elif cname in ("spa", "othertex"):
                bonus -= 100
            # Strongly favor folders with game PBR _D/_N/_M/_A maps
            score = bonus + pbr_hits * 30 + img_hits
            tex_dirs_score[cur] = score

    def _pick_main_model(files):
        if not files:
            return None
        def _rank(p: Path):
            sl = p.stem.lower()
            is_prop = any(k in sl for k in _PROP_KEYWORDS)
            try:
                sz = p.stat().st_size
            except OSError:
                sz = 0
            # Prefer non-prop, shallower path, largest file size
            return (0 if not is_prop else 1, len(p.parts), -sz)
        return sorted(files, key=_rank)[0]

    main_pmx = _pick_main_model(pmx_files)
    main_fbx = _pick_main_model(fbx_files)

    primary_model = main_pmx or main_fbx
    primary_fmt = "PMX" if main_pmx is not None else ("FBX" if main_fbx is not None else "NONE")
    ref_fbx = main_fbx if (primary_fmt == "PMX" and main_fbx is not None) else None

    best_tex_dir = max(tex_dirs_score.items(), key=lambda kv: kv[1])[0] if tex_dirs_score else root
    best_mat_dir = max(json_dirs.items(), key=lambda kv: kv[1])[0] if json_dirs else None
    best_npz = sorted(npz_files, key=lambda p: len(p.parts))[0] if npz_files else None

    # Only fill custom_face_sdf if an SDF exists outside best_tex_dir
    extra_sdf = None
    if sdf_files:
        in_tex_dir = any(best_tex_dir in sf.parents or sf.parent == best_tex_dir for sf in sdf_files)
        if not in_tex_dir:
            extra_sdf = sdf_files[0]

    return {
        "root": root,
        "primary_model": primary_model,
        "primary_fmt": primary_fmt,
        "all_pmx": pmx_files,
        "all_fbx": fbx_files,
        "ref_fbx": ref_fbx,
        "tex_dir": best_tex_dir,
        "mat_dir": best_mat_dir,
        "npz_path": best_npz,
        "extra_sdf": extra_sdf,
    }


def _ensure_mmd_tools():
    if hasattr(bpy.ops, "mmd_tools") and (
        hasattr(bpy.ops.mmd_tools, "import_model") or hasattr(bpy.ops.mmd_tools, "import_pmx")
    ):
        return True
    # Try auto-enabling installed mmd_tools extension/addon
    for mod in ("bl_ext.blender_org.mmd_tools", "mmd_tools"):
        try:
            bpy.ops.preferences.addon_enable(module=mod)
            if hasattr(bpy.ops, "mmd_tools"):
                return True
        except Exception:
            continue
    return False


def fill_paths_from_folder(settings, folder_path: str) -> dict:
    """Auto-fill tex_dir, mat_dir, ref_fbx_path, npz_streams_path, and custom_face_sdf from folder_path."""
    info = discover_folder_assets(folder_path)
    if info["tex_dir"]:
        settings.tex_dir = str(info["tex_dir"])
    if info["mat_dir"]:
        settings.mat_dir = str(info["mat_dir"])
    if info["ref_fbx"]:
        settings.ref_fbx_path = str(info["ref_fbx"])
    if info["npz_path"]:
        settings.npz_streams_path = str(info["npz_path"])
    if info["extra_sdf"]:
        settings.custom_face_sdf = str(info["extra_sdf"])
    return info


def import_from_model_folder(context, settings):
    """Discover the main PMX/FBX model inside settings.model_dir, import it (using mmd_tools for PMX),
    auto-fill all asset paths, bind target_armature, and run automatic texture scanning.
    """
    if not settings.model_dir:
        raise ValueError("请先选择一个角色模型目录")

    info = fill_paths_from_folder(settings, settings.model_dir)
    model_path = info["primary_model"]
    if model_path is None or not model_path.is_file():
        raise FileNotFoundError(f"目录中未找到 .pmx 或 .fbx 模型文件: {info['root']}")

    before = set(bpy.data.objects)
    fmt = info["primary_fmt"]

    if fmt == "PMX":
        if not _ensure_mmd_tools():
            raise RuntimeError("未检测到 mmd_tools 插件，请先在 Blender 中安装并启用 MMD Tools。")
        import_op = getattr(bpy.ops.mmd_tools, "import_model", None) or getattr(bpy.ops.mmd_tools, "import_pmx", None)
        if import_op is None:
            raise RuntimeError("当前安装的 mmd_tools 缺少 import_model 导入接口。")
        import_op(filepath=str(model_path))
        new_objs = [o for o in bpy.data.objects if o not in before]
        arm = next((o for o in new_objs if o.type == "ARMATURE"), None)
        if arm is None:
            raise RuntimeError(f"导入 PMX '{model_path.name}' 后未找到骨架对象")

        # Optional auto separate by materials (standard MMD workflow)
        if settings.auto_separate_pmx and hasattr(bpy.ops.mmd_tools, "separate_by_materials"):
            pmx_meshes = [o for o in new_objs if o.type == "MESH" and not detect.is_ignored_mesh(o)]
            if len(pmx_meshes) == 1 and len(pmx_meshes[0].data.materials) > 1:
                bpy.ops.object.select_all(action="DESELECT")
                pmx_meshes[0].select_set(True)
                context.view_layer.objects.active = pmx_meshes[0]
                try:
                    bpy.ops.mmd_tools.separate_by_materials()
                except Exception:
                    pass
    else:
        from .engine import character
        new_objs = character.import_fbx(str(model_path), repair_exports=True)
        arm = next((o for o in new_objs if o.type == "ARMATURE"), None)
        if arm is None:
            raise RuntimeError(f"导入 FBX '{model_path.name}' 后未找到骨架对象")

    # Bind armature & run full automatic texture + JSON scan
    settings.target_armature = arm
    matched, total = scanner.scan_character_slots(context, settings)

    summary = (
        f"已导入 {model_path.name} ({fmt}) · 路径已自动匹配 · "
        f"贴图 {matched}/{total}"
    )
    settings.last_status = summary
    return model_path, fmt, matched, total
