"""Automatic offline .blk -> UV1~3 & original Vertex Color extractor for ZZZ characters.
Given a local ZenlessZoneZero_Data folder + HeaderProbe.exe, dynamically locates the matching
character UI prefab in res-index.dat, resolves both ZZZ 2.x/3.x DiscreteMeshAssets (via
MonoBehaviour asset paths + xxHash64 lookup in res-index.dat) and legacy direct classID=43
Mesh children, extracts vertices/indices/uv0..3/colors via HeaderProbe meshattrs, and caches an .npz!
"""
import hashlib
import json
import os
import re
import struct
import subprocess
import tempfile
from collections import Counter
from pathlib import Path

import bpy
import numpy as np

DEFAULT_HEADERPROBE = Path("")
DEFAULT_RES_INDEX = Path("")

_MESH_PATH_START_RE = re.compile(rb"Assets/[A-Za-z0-9_./-]+\.mesh")
_SEPARATE_MESH_PREFIX_RE = re.compile(r"^SeparateMesh_.*?_Model_", re.IGNORECASE)


def _xxhash64(data: bytes, seed: int = 0) -> int:
    """Pure-Python xxHash64 (seed=0), matching ZZZ res-index.dat lowercase asset path hashes."""
    p1 = 11400714785074694791
    p2 = 14029467366897019727
    p3 = 1609587929392839161
    p4 = 9650029242287828579
    p5 = 2870177450012600261
    m = 0xFFFFFFFFFFFFFFFF

    def rotl(x: int, r: int) -> int:
        return ((x << r) | (x >> (64 - r))) & m

    def rd(acc: int, inp: int) -> int:
        acc = (acc + inp * p2) & m
        return (rotl(acc, 31) * p1) & m

    def mrg(acc: int, val: int) -> int:
        acc ^= rd(0, val)
        return (acc * p1 + p4) & m

    n = len(data)
    pos = 0
    if n >= 32:
        v1 = (seed + p1 + p2) & m
        v2 = (seed + p2) & m
        v3 = seed & m
        v4 = (seed - p1) & m
        while pos <= n - 32:
            v1 = rd(v1, struct.unpack_from("<Q", data, pos)[0]); pos += 8
            v2 = rd(v2, struct.unpack_from("<Q", data, pos)[0]); pos += 8
            v3 = rd(v3, struct.unpack_from("<Q", data, pos)[0]); pos += 8
            v4 = rd(v4, struct.unpack_from("<Q", data, pos)[0]); pos += 8
        h = (rotl(v1, 1) + rotl(v2, 7) + rotl(v3, 12) + rotl(v4, 18)) & m
        h = mrg(h, v1)
        h = mrg(h, v2)
        h = mrg(h, v3)
        h = mrg(h, v4)
    else:
        h = (seed + p5) & m
    h = (h + n) & m
    while pos <= n - 8:
        h ^= rd(0, struct.unpack_from("<Q", data, pos)[0]); pos += 8
        h = (rotl(h, 27) * p1 + p4) & m
    if pos <= n - 4:
        h ^= (struct.unpack_from("<I", data, pos)[0] * p1) & m; pos += 4
        h = (rotl(h, 23) * p2 + p3) & m
    while pos < n:
        h ^= (data[pos] * p5) & m; pos += 1
        h = (rotl(h, 11) * p1) & m
    h ^= h >> 33; h = (h * p2) & m
    h ^= h >> 29; h = (h * p3) & m
    h ^= h >> 32
    return h


def _extract_discrete_mesh_paths(raw: bytes) -> list:
    """Extract exact Unity length-prefixed `Assets/.../*.mesh` strings from a MonoBehaviour blob."""
    found = []
    seen = set()
    for m in _MESH_PATH_START_RE.finditer(raw):
        start = m.start()
        candidate = None
        if start >= 4:
            slen = struct.unpack_from("<I", raw, start - 4)[0]
            if 10 <= slen <= 512 and start + slen <= len(raw):
                exact = raw[start : start + slen]
                if exact.lower().endswith(b".mesh"):
                    try:
                        candidate = exact.decode("utf-8")
                    except UnicodeDecodeError:
                        candidate = None
        if candidate is None:
            candidate = m.group(0).decode("ascii", errors="ignore")
        if candidate and candidate not in seen:
            seen.add(candidate)
            found.append(candidate)
    return found


def _resolve_target_mesh_name(mname: str, target_lower: dict) -> tuple:
    """Map a Unity Mesh name (including SeparateMesh_..._Model_* prefixes) to the Blender base name."""
    low = mname.lower()
    if low in target_lower:
        return target_lower[low], True
    stripped = _SEPARATE_MESH_PREFIX_RE.sub("", mname)
    slow = stripped.lower()
    if slow in target_lower:
        return target_lower[slow], True
    best_key = ""
    for tl in target_lower:
        if low.endswith("_" + tl) and len(tl) > len(best_key):
            best_key = tl
    if best_key:
        return target_lower[best_key], True
    return stripped, False


class _Catalog:
    """Minimal pure-Python ZZZ res-index.dat reader with bundle dependency graph (arr2)."""

    def __init__(self, path: Path):
        self.path = Path(path)
        self.data = d = self.path.read_bytes()
        size, = struct.unpack_from("<I", d)
        if d[4 : 4 + size] != b"Res":
            raise ValueError(f"res-index.dat 格式无效: {path}")
        p = (4 + size + 3) & ~3
        self.na, = struct.unpack_from("<I", d, p)
        self.assets = p + 4
        p = self.assets + self.na * 12
        self.nb, = struct.unpack_from("<I", d, p)
        self.bundles = p + 4
        p = self.bundles + self.nb * 44
        self.nc, = struct.unpack_from("<I", d, p)
        self.blocks = p + 4
        p = (self.blocks + self.nc * 9 + 3) & ~3
        len1, = struct.unpack_from("<I", d, p)
        p += 4 + len1 * 4
        len2, = struct.unpack_from("<I", d, p)
        self.arr2 = struct.unpack_from(f"<{len2}I", d, p + 4)

    def children(self, bi: int):
        _, _, _, _, _u4, _u5, u6, u7, _size = struct.unpack_from("<IQQ6I", self.data, self.bundles + 44 * bi)
        return self.arr2[u6:u7]

    def find_hashes(self, target_hashes: set) -> dict:
        """Map each uint64 path hash in target_hashes to its matching bundle indices in one pass."""
        if not target_hashes:
            return {}
        hits = {}
        view = memoryview(self.data)[self.assets : self.assets + self.na * 12]
        for bi, h in struct.iter_unpack("<IQ", view):
            if h in target_hashes:
                hits.setdefault(h, []).append(bi)
        return hits

    def read_bundle(self, game_dir: Path, index: int):
        block, _nh, _ch, offset, _u4, _u5, _u6, _u7, size = struct.unpack_from(
            "<IQQ6I", self.data, self.bundles + 44 * index
        )
        block_hash, _flags = struct.unpack_from("<QB", self.data, self.blocks + 9 * block)
        for sub in ("Persistent/Blocks", "StreamingAssets/Blocks"):
            bp = game_dir / sub / f"{block_hash}.blk"
            if not bp.is_file() or bp.stat().st_size < offset + size:
                continue
            with bp.open("rb") as f:
                f.seek(offset)
                payload = f.read(size)
            if payload[:4] == b"mhy1":
                return payload
        return None


def resolve_probe_exe(custom_probe: str = "") -> Path:
    if custom_probe:
        p = Path(bpy.path.abspath(custom_probe))
        if p.is_file():
            return p
    if DEFAULT_HEADERPROBE.is_file():
        return DEFAULT_HEADERPROBE
    raise FileNotFoundError(
        f"未找到 HeaderProbe.exe，请在进阶设置中指定工具路径（默认：{DEFAULT_HEADERPROBE}）"
    )


def resolve_res_index(game_dir: Path, custom_index: str = "") -> Path:
    if custom_index:
        p = Path(bpy.path.abspath(custom_index))
        if p.is_file():
            return p
    for cand in (
        game_dir / "Persistent" / "res-index.dat",
        game_dir / "StreamingAssets" / "res-index.dat",
        game_dir / "res-index.dat",
        DEFAULT_RES_INDEX,
    ):
        if cand.is_file():
            return cand
    raise FileNotFoundError(f"在游戏目录 {game_dir} 及默认路径下均未找到 res-index.dat")


def _run_probe_batch(probe: Path, cmd: str, file_paths: list) -> list:
    if not file_paths:
        return []
    with tempfile.TemporaryDirectory(prefix="zzz_probe_") as td:
        pf = Path(td) / "paths.json"
        pf.write_text(json.dumps([str(p) for p in file_paths]), encoding="utf-8")
        r = subprocess.run(
            [str(probe), cmd, f"@{pf}"],
            capture_output=True,
            check=True,
        )
        out = []
        for line in r.stdout.decode("utf-8-sig", errors="replace").splitlines():
            if line.startswith("{"):
                try:
                    out.append(json.loads(line))
                except Exception:
                    pass
        return out


def _find_ui_prefab_bundles(cat: _Catalog, game_dir: Path, probe: Path) -> list:
    """Dynamically find the shared MAT_HairShadow_UI bundle (or high-fanin UI material hub)
    and return all character UI prefab bundle indices depending on it.
    """
    # Known fast path: check bundle 20026 first if it has 80..300 parents
    parents_of = Counter()
    for bi in range(cat.nb):
        for ch in set(cat.children(bi)):
            parents_of[ch] += 1

    # Check candidates with 80..350 incoming parents (MAT_HairShadow_UI has ~142 parents)
    hub_cands = [bi for bi, cnt in parents_of.items() if 80 <= cnt <= 350]
    # Prefer known 20026 first to avoid scanning unnecessary bundles
    hub_cands.sort(key=lambda b: (0 if b == 20026 else 1, abs(parents_of[b] - 150)))

    with tempfile.TemporaryDirectory(prefix="zzz_hub_") as td:
        td = Path(td)
        # Test top 20 candidates in one fast batch 'named' call to locate MAT_HairShadow_UI
        batch_files = []
        f_to_bi = {}
        for bi in hub_cands[:25]:
            payload = cat.read_bundle(game_dir, bi)
            if payload:
                fp = td / f"b{bi}.mhy"
                fp.write_bytes(payload)
                batch_files.append(fp)
                f_to_bi[str(fp)] = bi
        rows = _run_probe_batch(probe, "named", batch_files)
        hub_bi = None
        for row in rows:
            for item in row.get("named") or []:
                if (item.get("name") or "").lower() == "mat_hairshadow_ui":
                    hub_bi = f_to_bi.get(row.get("source"))
                    break
            if hub_bi is not None:
                break

    if hub_bi is None:
        raise RuntimeError("未能在 res-index.dat 中定位 MAT_HairShadow_UI 索引节点")

    return [bi for bi in range(cat.nb) if hub_bi in cat.children(bi)]


def _load_or_build_prefab_index(cat: _Catalog, game_dir: Path, probe: Path) -> dict:
    """Return cached dict {str(prefab_bundle_idx): [renderer_mesh_names...]} for all character UI prefabs."""
    idx_hash = hashlib.sha256(cat.data[:65536] + str(len(cat.data)).encode()).hexdigest()[:16]
    cache_file = Path(tempfile.gettempdir()) / f"zzz_shader_prefab_renderers_{idx_hash}.json"
    if cache_file.is_file():
        try:
            data = json.loads(cache_file.read_text(encoding="utf-8"))
            if isinstance(data, dict) and len(data) > 20:
                return data
        except Exception:
            pass

    ui_prefabs = _find_ui_prefab_bundles(cat, game_dir, probe)
    prefab_map = {}
    with tempfile.TemporaryDirectory(prefix="zzz_ui_scan_") as td:
        td = Path(td)
        files = []
        f_to_bi = {}
        for bi in ui_prefabs:
            payload = cat.read_bundle(game_dir, bi)
            if payload:
                fp = td / f"p{bi}.mhy"
                fp.write_bytes(payload)
                files.append(fp)
                f_to_bi[str(fp)] = bi
        rows = _run_probe_batch(probe, "renderers", files)
        for row in rows:
            bi = f_to_bi.get(row.get("source"))
            nm = row.get("name")
            if bi is not None and nm:
                prefab_map.setdefault(str(bi), []).append(nm)

    try:
        cache_file.write_text(json.dumps(prefab_map, ensure_ascii=False), encoding="utf-8")
    except Exception:
        pass
    return prefab_map


def extract_streams_from_game_dir(meshes, game_dir_str: str, probe_exe_str: str = "", out_dir: Path = None) -> tuple:
    """Automatically locate and extract original game mesh streams (UV0~3 + Vertex Colors) for the given
    Blender meshes directly from local ZenlessZoneZero_Data .blk files, returning (npz_path, matched_mesh_count).
    """
    game_dir = Path(bpy.path.abspath(game_dir_str))
    if not game_dir.is_dir():
        raise FileNotFoundError(f"游戏离线目录不存在: {game_dir}")
    # Allow user to pick parent game folder containing ZenlessZoneZero_Data
    if (game_dir / "ZenlessZoneZero_Data").is_dir():
        game_dir = game_dir / "ZenlessZoneZero_Data"

    probe = resolve_probe_exe(probe_exe_str)
    res_index = resolve_res_index(game_dir)
    cat = _Catalog(res_index)

    target_names = [ob.name.split(".")[0] for ob in meshes if ob.type == "MESH"]
    target_lower = {n.lower(): n for n in target_names}
    if not target_lower:
        raise ValueError("当前角色下没有可匹配的游戏网格")

    # 1. Match best character UI prefab by overlapping renderer names
    prefab_map = _load_or_build_prefab_index(cat, game_dir, probe)
    best_bi, best_hits = None, 0
    for bi_str, rnames in prefab_map.items():
        hits = sum(1 for rn in set(rnames) if rn.lower() in target_lower)
        if hits > best_hits:
            best_hits = hits
            best_bi = int(bi_str)

    # Also support fuzzy prefix match (e.g. Vivian_IrisoftheShore when PMX meshes were renamed)
    if best_bi is None or best_hits == 0:
        tokens = set()
        for n in target_names:
            for part in n.replace("-", "_").split("_"):
                if len(part) >= 4:
                    tokens.add(part.lower())
        for bi_str, rnames in prefab_map.items():
            hits = sum(1 for rn in set(rnames) if any(tok in rn.lower() for tok in tokens))
            if hits > best_hits:
                best_hits = hits
                best_bi = int(bi_str)

    if best_bi is None or best_hits == 0:
        raise RuntimeError(
            f"未在游戏离线索引中匹配到网格 {target_names[:4]} 对应的角色 Prefab（请确认模型为绝区零原版网格名）"
        )

    # 2. Resolve Mesh bundles via BOTH:
    #    (A) ZZZ 2.x/3.x & 1.x DiscreteMeshAssets: MonoBehaviour (classID=114) asset paths -> xxHash64 -> res-index.dat
    #    (B) Legacy fallback: 2-level arr2 dependency children containing classID=43 Mesh assets
    with tempfile.TemporaryDirectory(prefix="zzz_blk_ext_") as td:
        td = Path(td)
        mesh_files = []
        seen_mesh_bis = set()

        # --- Path A: DiscreteMeshAssets via MonoBehaviour path hashes ---
        prefab_payload = cat.read_bundle(game_dir, best_bi)
        discrete_paths = []
        if prefab_payload:
            pf_mhy = td / f"prefab_{best_bi}.mhy"
            pf_mhy.write_bytes(prefab_payload)
            mb_out = td / "mb_out"
            env = os.environ.copy()
            env["HEADERPROBE_UI_CLASS_IDS"] = "114"
            r = subprocess.run(
                [str(probe), "uiobjects", str(pf_mhy), str(mb_out)],
                capture_output=True,
                env=env,
                check=False,
            )
            if r.returncode == 0:
                seen_p = set()
                for line in r.stdout.decode("utf-8-sig", errors="replace").splitlines():
                    if not line.startswith("{"):
                        continue
                    try:
                        row = json.loads(line)
                    except Exception:
                        continue
                    raw_path = row.get("raw")
                    if not raw_path or not Path(raw_path).is_file():
                        continue
                    for mp in _extract_discrete_mesh_paths(Path(raw_path).read_bytes()):
                        mpl = mp.lower()
                        if mpl not in seen_p:
                            seen_p.add(mpl)
                            discrete_paths.append(mp)

        if discrete_paths:
            # Prefer LOD0 paths; only include _lod1/_lod2 if no non-LOD counterpart exists
            non_lod_stems = {
                Path(mp).stem.lower()
                for mp in discrete_paths
                if not re.search(r"_lod\d+$", Path(mp).stem, re.IGNORECASE)
            }
            filtered_paths = [
                mp for mp in discrete_paths
                if not re.search(r"_lod\d+$", Path(mp).stem, re.IGNORECASE)
                or re.sub(r"_lod\d+$", "", Path(mp).stem, flags=re.IGNORECASE).lower() not in non_lod_stems
            ]
            path_hashes = {
                _xxhash64(mp.lower().encode("utf-8"), 0)
                for mp in filtered_paths
            }
            hash_hits = cat.find_hashes(path_hashes)
            for bis in hash_hits.values():
                for mbi in bis:
                    if mbi in seen_mesh_bis:
                        continue
                    payload = cat.read_bundle(game_dir, mbi)
                    if payload:
                        mfp = td / f"dm{mbi}.mhy"
                        mfp.write_bytes(payload)
                        mesh_files.append(mfp)
                        seen_mesh_bis.add(mbi)

        # --- Path B: Legacy / supplemental arr2 children with classID=43 ---
        # Run if Path A found nothing, OR if Path A found fewer bundles than the prefab's renderers
        expected_r_count = len(set(prefab_map.get(str(best_bi)) or []))
        if not mesh_files or len(seen_mesh_bis) < expected_r_count:
            cand_bundles = set(cat.children(best_bi))
            for ch in list(cand_bundles):
                cand_bundles.update(cat.children(ch))
            files = []
            for bi in sorted(cand_bundles):
                if bi in seen_mesh_bis:
                    continue
                payload = cat.read_bundle(game_dir, bi)
                if payload:
                    fp = td / f"c{bi}.mhy"
                    fp.write_bytes(payload)
                    files.append(fp)
            if files:
                named_rows = _run_probe_batch(probe, "named", files)
                for row in named_rows:
                    meshes_in_bundle = [it for it in (row.get("named") or []) if it.get("type") == 43]
                    if not meshes_in_bundle:
                        continue
                    src_f = row.get("source")
                    if src_f:
                        mesh_files.append(Path(src_f))

        if not mesh_files:
            raise RuntimeError(
                f"Prefab bundle {best_bi} 下未找到任何 Mesh (classID=43) 或 DiscreteMeshAssets 资产"
            )

        # 3. Extract full mesh streams (vertices, indices, uv0..3, colors) in ONE batch call!
        attr_rows = _run_probe_batch(probe, "meshattrs", mesh_files)
        npz_data = {}
        matched_count = 0
        # Keep highest-vertex-count LOD per resolved Blender mesh name!
        best_mesh_by_name = {}
        matched_names = set()
        for m in attr_rows:
            mname = m.get("name") or ""
            verts = m.get("vertices") or []
            if not mname or not verts:
                continue
            out_name, is_matched = _resolve_target_mesh_name(mname, target_lower)
            prev = best_mesh_by_name.get(out_name)
            if prev is None or len(verts) > len(prev.get("vertices") or []):
                best_mesh_by_name[out_name] = m
            if is_matched:
                matched_names.add(out_name)

        for out_name, m in best_mesh_by_name.items():
            npz_data[f"{out_name}.vertices"] = np.asarray(m["vertices"], dtype=np.float32)
            npz_data[f"{out_name}.indices"] = np.asarray(m["indices"], dtype=np.int32)
            for ui in range(4):
                uk = f"uv{ui}"
                if m.get(uk):
                    npz_data[f"{out_name}.{uk}"] = np.asarray(m[uk], dtype=np.float32)
            if m.get("colors"):
                npz_data[f"{out_name}.colors"] = np.asarray(m["colors"], dtype=np.float32)
        matched_count = len(matched_names)

    if not npz_data:
        raise RuntimeError("未能从匹配到的 .blk 块中提取到任何网格顶点流")

    save_dir = Path(out_dir) if (out_dir and Path(out_dir).is_dir()) else Path(tempfile.gettempdir())
    npz_path = save_dir / f"zzz_blk_streams_prefab{best_bi}.npz"
    np.savez_compressed(npz_path, **npz_data)
    return str(npz_path), max(matched_count, len(best_mesh_by_name))
