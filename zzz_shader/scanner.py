"""Smart recursive texture & material JSON scanner for ZZZ characters (supports both FBX and PMX).
Includes exact file-hash matching for PMX textures (e.g. Body2.png -> Vivian_IrisoftheShore_Body_2_D.png),
outfit-variant disambiguation, custom PMX texture preservation, and MMD alpha preservation.
"""
import hashlib
import json
import os
import re
from pathlib import Path

import bpy

from . import detect, presets

IMAGE_EXTS = {".png", ".tga", ".dds", ".exr", ".jpg", ".jpeg", ".bmp"}


def index_directory(root_dir: str, exts: set):
    """Recursively index files under root_dir -> list of Path."""
    if not root_dir:
        return []
    root = Path(bpy.path.abspath(root_dir))
    if not root.is_dir():
        return []
    files = []
    for dirpath, _dirnames, filenames in os.walk(root):
        for fn in filenames:
            p = Path(dirpath) / fn
            if p.suffix.lower() in exts:
                files.append(p)
    files.sort(key=lambda p: (len(p.parts), p.name.lower()))
    return files


def _file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _build_hash_index(tex_files):
    """Map (size, sha256) -> Path for *_D diffuse textures so renamed PMX textures (Body1.png, Body2.png, Weapon.png)
    match their exact game PBR diffuse texture byte-for-byte!
    """
    by_size = {}
    for p in tex_files:
        sl = p.stem.lower()
        if sl.endswith(("_d", "_diff", "_diffuse", "_albedo", "_basecolor")):
            try:
                sz = p.stat().st_size
            except OSError:
                continue
            by_size.setdefault(sz, []).append(p)
    return by_size


def _match_by_exact_bytes(existing_path: str, by_size: dict):
    """If existing_path has identical byte contents to a *_D texture in tex_dir, return that exact Path."""
    if not existing_path:
        return None
    ep = Path(bpy.path.abspath(existing_path))
    if not ep.is_file():
        return None
    try:
        sz = ep.stat().st_size
    except OSError:
        return None
    cands = by_size.get(sz)
    if not cands:
        return None
    src_hash = _file_sha256(ep)
    for c in cands:
        try:
            if _file_sha256(c) == src_hash:
                return c
        except OSError:
            continue
    return None


def _extract_existing_image_info(mat):
    """Return (stem, abs_path) of a material's existing diffuse TEX_IMAGE node (prioritizing mmd_base_tex)."""
    if mat is None or not mat.use_nodes or not mat.node_tree:
        return "", ""
    fallback = ("", "")
    for node in mat.node_tree.nodes:
        if node.type != "TEX_IMAGE" or not node.image:
            continue
        raw_fp = node.image.filepath or ""
        p = Path(bpy.path.abspath(raw_fp)) if raw_fp else None
        stem = p.stem if p else Path(node.image.name).stem
        sl = stem.lower()
        if any(k in sl for k in ("toon", "matcap", "hair_s", "skin.bmp", "hair.bmp")):
            continue
        if node.name in ("mmd_toon_tex", "mmd_sphere_tex"):
            continue
        fpath = str(p) if (p and p.is_file()) else ""
        if node.name == "mmd_base_tex" or sl.endswith("_d"):
            return stem, fpath
        if not fallback[0]:
            fallback = (stem, fpath)
    return fallback


def _get_mmd_alpha(mat) -> float:
    if mat is None:
        return 1.0
    mmd_m = getattr(mat, "mmd_material", None)
    if mmd_m is not None and hasattr(mmd_m, "alpha"):
        try:
            return float(mmd_m.alpha)
        except Exception:
            pass
    return 1.0


def _find_by_stem(files, stem: str):
    if not stem:
        return None
    target = stem.lower()
    for p in files:
        if p.stem.lower() == target:
            return p
    return None


def _strip_channel_suffix(stem: str) -> str:
    return re.sub(r"(?i)(_d|_diff|_diffuse|_albedo|_basecolor|_n|_normal|_m|_mask|_lightmap|_a|_alpha|_sdf|_e)$", "", stem)


def _extract_index_token(text: str) -> str:
    m = re.search(r"(?:body|map|cloth|hair|part)[_\-\s]*(\d+)", text, re.IGNORECASE)
    if m:
        return m.group(1)
    m = re.search(r"_(\d+)(?:_|$)", text)
    if m:
        return m.group(1)
    m = re.search(r"(\d+)$", text.rstrip("+"))
    return m.group(1) if m else ""


def _is_custom_pmx_overlay_tex(stem: str) -> bool:
    """Detect PMX-only custom textures (e.g., 刻度表4, spa_h, Body1+, Body2+) that should NOT be overwritten
    by unrelated body/hair textures if tex_dir has no direct match.
    """
    sl = (stem or "").lower()
    if not sl:
        return False
    if sl.endswith("+") or sl.startswith("spa_") or "刻度" in stem or "进度" in stem:
        return True
    return False


def _detect_outfit_prefixes(tex_files) -> set:
    """Find skin/outfit prefixes (e.g. 'vivian_irisoftheshore') when a folder contains both base character
    textures (Vivian_Body_2_D = hair) and outfit textures (Vivian_IrisoftheShore_Body_1_D / Body_2_D).
    """
    prefixes = set()
    for p in tex_files:
        m = re.match(r"^([a-z0-9]+_[a-z0-9]+)_body_(\d+)_d$", p.stem.lower())
        if m:
            prefixes.add(m.group(1))
    return prefixes


def _score_texture(path: Path, kind: str, channel: str, hints: list, idx_tok: str, outfit_prefixes: set) -> int:
    stem = path.stem.lower()
    score = 0

    if channel == "D":
        if stem.endswith(("_d", "_diff", "_diffuse", "_albedo", "_basecolor")):
            score += 40
        elif re.search(r"_d_\d+$", stem):
            score += 30
        else:
            return -1
    elif channel == "N":
        if kind == "face":
            # Match 'face' + 'lightmap' (e.g. Female_Face_Lightmap, Face Lightmap, FaceLightmap) or 'sdf'
            compact = re.sub(r"[\s_\-]+", "", stem)
            if ("face" in compact and "lightmap" in compact) or "sdf" in compact:
                score += 90
            elif "face" in stem and stem.endswith(("_n", "_normal")):
                score += 20
            else:
                return -1
        elif kind in ("eye", "brow"):
            return -1  # ZZZ eye/brow shaders do not use tangent normal maps
        else:
            if stem.endswith(("_n", "_normal")):
                score += 40
            else:
                return -1
    elif channel == "M":
        if stem.endswith(("_m", "_mask", "_lightmap")) and "face_lightmap" not in stem:
            score += 40
        else:
            return -1
    elif channel == "A":
        if stem.endswith(("_a", "_alpha")):
            score += 40
        else:
            return -1
    elif channel == "EYE_E":
        if stem == "eye_e" or stem.endswith("_eye_e") or "eyelut" in stem or "eyecolormap" in stem:
            score += 80
        else:
            return -1

    if kind != "weapon" and any(k in stem for k in ("eff_", "noise", "matcap", "phone", "weapon", "item_")):
        score -= 60

    # Exact prefix match from verified D-texture stem or hints
    for hi, h in enumerate(hints):
        if not h:
            continue
        base = _strip_channel_suffix(h).lower()
        if base and len(base) >= 3 and stem.startswith(base + "_"):
            score += 200 if hi == 0 else 130
        elif base and len(base) >= 3 and stem.startswith(base):
            score += 150 if hi == 0 else 110
        elif base and len(base) >= 4 and base in stem:
            score += 65

    if kind == "face":
        if "face" in stem:
            score += 45
        if channel == "N" and ("sdf" in stem or "lightmap" in stem):
            score += 35
    elif kind == "eye":
        if "eye" in stem:
            score += 45
        elif "face" in stem and channel == "D":
            score += 25
    elif kind == "brow":
        if "brow" in stem:
            score += 45
        elif "face" in stem and channel == "D":
            score += 30
    elif kind == "hair":
        if "hair" in stem:
            score += 55
        elif "body" in stem and "2" in stem:
            # Prefer non-outfit base Body_2 for hair (ZZZ outfits reuse base character hair in Char_Body_2!)
            is_outfit = any(stem.startswith(pref + "_") for pref in outfit_prefixes)
            score += 12 if is_outfit else 30
    elif kind == "body":
        if "body" in stem or "cloth" in stem:
            score += 40
        # When outfit textures exist (e.g. Vivian_IrisoftheShore_Body_2), prefer them over base Body_2 (hair)!
        if outfit_prefixes:
            if any(stem.startswith(pref + "_") for pref in outfit_prefixes):
                score += 35
            elif re.match(r"^[a-z0-9]+_body_2_[dnma]$", stem):
                score -= 20
        if "face" in stem or "eye" in stem or "hair" in stem:
            score -= 25
    elif kind == "weapon":
        if any(k in stem for k in ("weapon", "item", "phone", "gun", "sword")):
            score += 55

    file_idx = _extract_index_token(stem)
    if idx_tok:
        if file_idx == idx_tok:
            score += 45
        elif file_idx and file_idx != idx_tok:
            score -= 35

    return score


def _best_tex(tex_files, kind, channel, hints, idx_tok, outfit_prefixes, min_score=1):
    best_p, best_s = None, min_score - 1
    for p in tex_files:
        sc = _score_texture(p, kind, channel, hints, idx_tok, outfit_prefixes)
        if sc > best_s:
            best_s = sc
            best_p = p
    return str(best_p) if best_p else ""


def _read_mat_json_tex(json_path: Path):
    try:
        data = json.loads(json_path.read_text(encoding="utf-8-sig"))
    except Exception:
        return {}, ""
    sp = data.get("m_SavedProperties") or {}
    raw_te = sp.get("m_TexEnvs") or {}
    te_dict = dict(raw_te) if isinstance(raw_te, list) else raw_te
    tex = {}
    for k, v in te_dict.items():
        t = (v or {}).get("m_Texture") or {}
        if not t.get("IsNull", True) and t.get("Name"):
            tex[k] = t["Name"]
    return tex, data.get("zzz_kind", "")


def _find_matching_json_by_diffuse(mat_files, diffuse_stem: str, kind: str):
    """For PMX slots (whose names are Chinese/Japanese like 肌/服/饰品/白丝), automatically match the game's
    MAT_*.json whose _MainTex matches our resolved diffuse texture stem!
    """
    if not mat_files or not diffuse_stem:
        return None
    target = diffuse_stem.lower()
    candidates = []
    for jp in mat_files:
        tex, _ = _read_mat_json_tex(jp)
        mt = (tex.get("_MainTex") or "").lower()
        if mt == target:
            candidates.append(jp)
    if not candidates:
        return None
    # Prefer non-_T_ opaque variant unless slot is transparent, and match kind keyword
    for jp in candidates:
        nl = jp.stem.lower()
        if kind == "hair" and "hair" in nl:
            return jp
        if kind == "eye" and "eye" in nl and "brow" not in nl:
            return jp
        if kind == "brow" and "brow" in nl:
            return jp
        if kind == "face" and "face" in nl:
            return jp
    for jp in candidates:
        if "_t_ui" not in jp.stem.lower() and "gem" not in jp.stem.lower():
            return jp
    return candidates[0]


def _default_eye_role(kind: str, base_name: str = "") -> str:
    nl = (base_name or "").lower()
    if kind == "hair":
        return "HAIR"
    if kind == "eye":
        # Sclera (白目) and eye shadow (目影) should NOT overwrite hair as glowing eye-through layers
        if "白目" in base_name or "眼白" in base_name or "目影" in base_name:
            return "NONE"
        return "EYE"
    if kind == "brow":
        return "BROW"
    if kind == "face":
        if any(k in nl for k in ("口", "齿", "歯", "牙", "舌", "二重")):
            return "NONE"
        return "FACE_AUTO"
    return "NONE"


def scan_character_slots(context, settings):
    """Scan the target armature's meshes, detect format, and auto-match textures & material JSONs."""
    arm = settings.target_armature
    if arm is None:
        raise ValueError("请先在面板中选择角色骨骼 (Armature)")

    fmt = detect.resolve_model_format(settings)
    settings.detected_format = detect.detect_model_format(arm)
    if not settings.head_bone:
        settings.head_bone = detect.find_head_bone(arm)

    meshes = detect.get_armature_meshes(arm)
    settings.detected_mesh_count = len(meshes)
    if not meshes:
        raise ValueError(f"骨骼 '{arm.name}' 下未找到有效的角色网格")

    tex_files = index_directory(settings.tex_dir, IMAGE_EXTS)
    mat_files = index_directory(settings.mat_dir, {".json"})

    # Auto-detect sibling Materials/ folder if mat_dir was left blank
    if not mat_files and settings.tex_dir:
        tex_root = Path(bpy.path.abspath(settings.tex_dir))
        for cand in (tex_root.parent / "Materials", tex_root / "Materials"):
            if cand.is_dir():
                mat_files = index_directory(str(cand), {".json"})
                if mat_files:
                    settings.mat_dir = str(cand)
                    break

    by_size = _build_hash_index(tex_files)
    outfit_prefixes = _detect_outfit_prefixes(tex_files)

    settings.slots.clear()
    seen_keys = set()
    matched_count = 0
    total_count = 0

    for ob in meshes:
        orig_slots = list(ob.data.get("zzz_slots", []))
        for idx, mat in enumerate(ob.data.materials):
            if mat is None:
                continue
            base_mat_name = orig_slots[idx] if idx < len(orig_slots) and orig_slots[idx] else mat.name.split(".")[0]
            if base_mat_name.startswith("ZZZ_Outline"):
                continue
            if mat.get("zzz_generated_eyeshadow"):
                continue

            kind = detect.infer_kind_from_name(base_mat_name, ob.name)
            if "hair" in ob.name.lower() and "shadow" not in ob.name.lower() and kind == "body":
                kind = "hair"
            if "hairshadow" in ob.name.lower():
                kind = "hairshadow"

            slot_key = f"{ob.name}::{idx}::{base_mat_name}" if fmt == "PMX" else f"{base_mat_name}::{kind}"
            if slot_key in seen_keys:
                continue
            seen_keys.add(slot_key)

            item = settings.slots.add()
            item.slot_key = slot_key
            item.object_name = ob.name
            item.slot_index = idx
            item.display_name = f"{base_mat_name}" if fmt == "PMX" else (
                f"{base_mat_name} ({ob.name})" if kind == "hair" and "hair" not in base_mat_name.lower() else base_mat_name
            )
            item.kind = kind
            item.eye_through_role = _default_eye_role(kind, base_mat_name)
            item.mmd_alpha = _get_mmd_alpha(mat)

            if kind == "hairshadow":
                item.status_note = "刘海阴影投射网格（无需贴图）"
                continue

            existing_stem, existing_path = _extract_existing_image_info(mat)

            # Detect redundant MMD fake-specular hair overlay shells (e.g. 015_发+ using spa_h.png):
            # ZZZ hair shader already computes real specular; keeping this duplicate shell causes mottled bangs!
            if fmt == "PMX" and kind == "hair" and (
                existing_stem.lower().startswith("spa_h") or base_mat_name.endswith("+")
            ):
                item.kind = "skip"
                item.eye_through_role = "NONE"
                item.tex_d = existing_path
                item.status_note = "MMD 高光叠加壳 (spa_h)，生成时自动隐藏防花面"
                continue

            # 1. Match Material JSON by exact material name first (FBX)
            json_hit = _find_by_stem(mat_files, base_mat_name)
            if not json_hit and base_mat_name.startswith("ZZZ_"):
                json_hit = _find_by_stem(mat_files, "MAT_" + base_mat_name[4:])
            json_tex = {}
            if json_hit:
                item.mat_json = str(json_hit)
                json_tex, json_kind = _read_mat_json_tex(json_hit)
                if json_kind and kind == "body":
                    item.kind = json_kind
                    kind = json_kind

            def _resolve_json_tex(slot_field):
                tname = json_tex.get(slot_field)
                if not tname:
                    return ""
                hit = _find_by_stem(tex_files, tname)
                return str(hit) if hit else ""

            # 2. Resolve diffuse (_D):
            #    Priority: JSON _MainTex -> Exact byte-hash match of existing PMX texture -> Custom PMX texture preservation -> Heuristic
            exact_d_hit = _match_by_exact_bytes(existing_path, by_size) if not json_tex else None
            is_custom_pmx = (fmt == "PMX" and existing_path and _is_custom_pmx_overlay_tex(existing_stem))

            idx_tok = _extract_index_token(existing_stem) or _extract_index_token(base_mat_name) or _extract_index_token(ob.name)
            if exact_d_hit is not None:
                item.tex_d = str(exact_d_hit)
                d_stem = exact_d_hit.stem
            elif _resolve_json_tex("_MainTex"):
                item.tex_d = _resolve_json_tex("_MainTex")
                d_stem = Path(item.tex_d).stem
            elif is_custom_pmx:
                # Preserve custom PMX overlay/gauge/highlight textures (Body1+, Body2+, spa_h, 刻度表4) instead of overwriting!
                item.tex_d = existing_path
                d_stem = existing_stem
                # If this custom overlay texture comes from Body1+/Body2+, match its companion Body1/Body2 N/M/A via stripped base
                clean_custom = existing_stem.rstrip("+")
                idx_tok = _extract_index_token(clean_custom) or idx_tok
            else:
                hints = [existing_stem, base_mat_name, ob.name]
                item.tex_d = _best_tex(tex_files, kind, "D", hints, idx_tok, outfit_prefixes) or existing_path
                d_stem = Path(item.tex_d).stem if item.tex_d else existing_stem

            # For PMX slots without name-matched JSON, look up the matching game MAT_*.json by resolved diffuse stem!
            if not item.mat_json and d_stem and mat_files and not is_custom_pmx:
                j_by_d = _find_matching_json_by_diffuse(mat_files, d_stem, kind)
                if j_by_d:
                    item.mat_json = str(j_by_d)
                    json_tex, _ = _read_mat_json_tex(j_by_d)

            # 3. Resolve companion maps (_N / _M / _A / SDF / Eye_E) strictly anchored to the resolved diffuse stem!
            anchor_hints = [d_stem, existing_stem, base_mat_name, ob.name]
            if is_custom_pmx and ("刻度" in existing_stem or "spa_" in existing_stem.lower()):
                # Standalone UI gauge / spa highlight sheet: do NOT bind unrelated body normal/mask maps
                item.tex_n = ""
                item.tex_m = ""
                item.tex_a = ""
            else:
                if kind == "face":
                    item.tex_n = _resolve_json_tex("_LightTex") or _best_tex(tex_files, "face", "N", anchor_hints, "", outfit_prefixes)
                    if not item.tex_n and settings.custom_face_sdf:
                        cf = Path(bpy.path.abspath(settings.custom_face_sdf))
                        if cf.is_file():
                            item.tex_n = str(cf)
                    # Fallback: search model_dir / parent directory for any '*face*lightmap*' or '*sdf*' texture!
                    if not item.tex_n:
                        search_root = settings.model_dir or (str(Path(bpy.path.abspath(settings.tex_dir)).parent) if settings.tex_dir else "")
                        if search_root:
                            extra_imgs = index_directory(search_root, IMAGE_EXTS)
                            hit_sdf = _best_tex(extra_imgs, "face", "N", anchor_hints, "", outfit_prefixes, min_score=60)
                            if hit_sdf:
                                item.tex_n = hit_sdf
                                if not settings.custom_face_sdf:
                                    settings.custom_face_sdf = hit_sdf
                elif kind in ("eye", "brow"):
                    item.tex_n = ""
                else:
                    item.tex_n = _resolve_json_tex("_LightTex") or _best_tex(tex_files, kind, "N", anchor_hints, idx_tok, outfit_prefixes)
                    item.tex_m = _resolve_json_tex("_OtherDataTex") or _best_tex(tex_files, kind, "M", anchor_hints, idx_tok, outfit_prefixes)
                    item.tex_a = _resolve_json_tex("_OtherDataTex2") or _best_tex(tex_files, kind, "A", anchor_hints, idx_tok, outfit_prefixes)

            if kind == "eye":
                eye_lut = _resolve_json_tex("_EyeColorMap") or _best_tex(tex_files, "eye", "EYE_E", anchor_hints, "", outfit_prefixes)
                if not eye_lut and presets.DEFAULT_EYE_LUT_PNG.is_file():
                    eye_lut = str(presets.DEFAULT_EYE_LUT_PNG)
                item.tex_eye_lut = eye_lut

            total_count += 1
            if item.tex_d:
                matched_count += 1
                notes = []
                if exact_d_hit is not None:
                    notes.append("精确匹配")
                elif is_custom_pmx:
                    notes.append("保留原贴图")
                if item.mat_json:
                    notes.append("JSON")
                if item.tex_d:
                    notes.append("D")
                if item.tex_n:
                    notes.append("SDF" if kind == "face" else "N")
                if item.tex_m:
                    notes.append("M")
                if item.tex_a:
                    notes.append("A")
                if item.tex_eye_lut:
                    notes.append("Eye_E")
                item.status_note = "已匹配: " + "/".join(notes)
            else:
                item.status_note = "未找到底色贴图 (_D)，请手动指定"

    settings.scan_summary = (
        f"识别为 {fmt} · 共 {len(meshes)} 网格 · {matched_count}/{total_count} 材质已配图"
        + (f" · 贴图库 {len(tex_files)} 张" if tex_files else " · 未指定贴图目录")
    )
    settings.last_status = settings.scan_summary
    return matched_count, total_count
