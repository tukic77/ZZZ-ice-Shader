"""Armature detection, PMX vs FBX auto-classification, mesh gathering, and head bone discovery."""
import bpy

# Keywords for identifying PMX/MMD auxiliary objects that must be excluded from character meshes
_IGNORE_MESH_KEYWORDS = (
    "rigidbody",
    "rigid_body",
    "joint",
    "collider",
    "collision",
    "zzz_outline_helper",
    "zzz_eyepass_proxy",
)

_MMD_BONE_HINTS = {
    "頭", "首", "上半身", "下半身", "センター", "全ての親", "グルーブ",
    "左腕", "右腕", "左足", "右足", "左目", "右目",
}

_HEAD_BONE_CANDIDATES = (
    "Bip001 Head",
    "Head",
    "頭",
    "头",
    "head",
    "Bip001_Head",
    "mixamorig:Head",
)


def is_ignored_mesh(obj) -> bool:
    if obj is None or obj.type != "MESH":
        return True
    if obj.get("zzz_outline_helper") or obj.get("zzz_eyepass_proxy"):
        return True
    if getattr(obj, "mmd_type", "NONE") in ("RIGID_BODY", "JOINT", "TRACK_TARGET"):
        return True
    low = obj.name.lower()
    if any(k in low for k in _IGNORE_MESH_KEYWORDS):
        return True
    # Check parent collection name for MMD rigidbodies/joints
    for col in obj.users_collection:
        cl = col.name.lower()
        if "rigidbod" in cl or "joint" in cl or cl == "zzz_eyepass":
            # Only ignore ZZZ_EyePass proxy meshes, not real Face meshes linked into ZZZ_EyePass
            if cl != "zzz_eyepass":
                return True
    return False


def get_armature_meshes(arm):
    """Return all character mesh objects controlled by the given Armature (works for both FBX & PMX)."""
    if arm is None or arm.type != "ARMATURE":
        return []
    found = []
    seen = set()

    def _add(o):
        if o is None or o.name in seen or is_ignored_mesh(o):
            return
        seen.add(o.name)
        found.append(o)

    # 1. Direct/recursive children of armature
    for child in arm.children_recursive:
        if child.type == "MESH":
            _add(child)

    # 2. Meshes referencing this armature via Armature modifier (common when PMX mesh is sibling under mmd_root)
    for obj in bpy.data.objects:
        if obj.type != "MESH" or obj.name in seen:
            continue
        for md in obj.modifiers:
            if md.type == "ARMATURE" and md.object == arm:
                _add(obj)
                break

    # 3. Siblings under MMD root Empty
    root = arm.parent
    if root is not None and (hasattr(root, "mmd_root") or getattr(root, "mmd_type", "") == "ROOT"):
        for child in root.children_recursive:
            if child.type == "MESH":
                _add(child)

    return sorted(found, key=lambda o: o.name.lower())


def detect_model_format(arm) -> str:
    """Auto-detect whether an Armature comes from PMX (MMD) or FBX (game prefab).
    Returns 'PMX' or 'FBX'.
    """
    if arm is None or arm.type != "ARMATURE":
        return "FBX"

    # 1. Explicit MMD Tools markers
    if getattr(arm, "mmd_type", "NONE") == "ARMATURE":
        return "PMX"
    parent = arm.parent
    if parent is not None and (
        getattr(parent, "mmd_type", "NONE") == "ROOT"
        or "mmd_root" in parent.keys()
        or hasattr(parent, "mmd_root") and getattr(parent.mmd_root, "name", "")
    ):
        return "PMX"

    # 2. Bone naming check
    bone_names = {b.name for b in arm.data.bones}
    if any(b in bone_names for b in _MMD_BONE_HINTS):
        return "PMX"
    if any(b.startswith("Bip001") for b in bone_names):
        return "FBX"

    # 3. Material / mesh heuristics
    meshes = get_armature_meshes(arm)
    for ob in meshes:
        for mat in ob.data.materials:
            if mat and ("mmd_material" in mat.keys() or hasattr(mat, "mmd_material") and getattr(mat.mmd_material, "name_j", "")):
                return "PMX"

    # Single merged mesh with >=4 materials is strongly characteristic of PMX
    if len(meshes) == 1 and len(meshes[0].data.materials) >= 4:
        return "PMX"

    return "FBX"


def resolve_model_format(settings) -> str:
    if settings.model_format_override == "PMX":
        return "PMX"
    if settings.model_format_override == "FBX":
        return "FBX"
    return detect_model_format(settings.target_armature)


def find_head_bone(arm) -> str:
    """Find the most likely head bone name on either FBX or PMX armatures."""
    if arm is None or arm.type != "ARMATURE":
        return ""
    bones = [b.name for b in arm.data.bones]
    bone_set = set(bones)
    for cand in _HEAD_BONE_CANDIDATES:
        if cand in bone_set:
            return cand
    # Fuzzy match
    for b in bones:
        bl = b.lower()
        if ("bip" in bl and "head" in bl) or b == "頭":
            return b
    for b in bones:
        bl = b.lower()
        if bl.endswith("head") or "頭" in b or "头" in b:
            if "end" not in bl and "nub" not in bl and "top" not in bl:
                return b
    return ""


def infer_kind_from_name(name: str, obj_name: str = "") -> str:
    """Classify a material or object name into ZZZ shading kinds:
    'face', 'eye', 'brow', 'hair', 'hairshadow', 'weapon', 'body'.
    """
    n = (name or "").lower()
    on = (obj_name or "").lower()

    if "hairshadow" in n or "hairshadow" in on or "前髪影" in n or "髪影" in n or "刘海影" in n:
        return "hairshadow"
    if any(k in n for k in ("eyebrow", "brow", "眉", "まゆ")):
        return "brow"
    if any(k in n for k in ("eyelash", "lash", "まつげ", "睫")):
        return "eye"
    if any(k in n for k in ("eye", "iris", "pupil", "目", "瞳", "白目", "眼")):
        # Exclude "eyeshadow" or "eyewear"
        if "eyewear" not in n and "glass" not in n:
            return "eye"
    if any(k in n for k in ("face", "顔", "颜", "脸", "mouth", "口", "歯", "齿", "牙", "舌", "二重", "眼皮", "腮红")):
        return "face"
    if any(k in n for k in ("hair", "髪", "发", "bang", "刘海")):
        return "hair"
    if any(k in n for k in ("weapon", "gun", "sword", "phone", "item_", "武器", "手机", "伞", "推进器")):
        return "weapon"

    # Fallback to object name hints
    if "hair" in on and "shadow" not in on:
        return "hair"
    if "face" in on:
        return "face"
    if "weapon" in on or "phone" in on:
        return "weapon"
    return "body"
