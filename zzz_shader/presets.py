"""Built-in real-capture presets (LUT, 4-Layer NAP Bloom, Eye_E fallback) and default ZZZ material params."""
import hashlib
import json
import struct
import tempfile
from pathlib import Path

ASSETS_DIR = Path(__file__).with_name("assets")
DEFAULT_LUT_DDS = ASSETS_DIR / "InternalLut_Char_legacy113.dds"
DEFAULT_BLOOM_JSON = ASSETS_DIR / "bloom_default_nap.json"
DEFAULT_EYE_LUT_PNG = ASSETS_DIR / "Eye_E.png"
DEFAULT_LUT_EXPOSURE = 0.67
DEFAULT_LUT_STRENGTH = 0.30


def load_bloom_profile(threshold=0.45, prefilter_gain=1.0, intensity=1.0, enabled=True):
    data = json.loads(DEFAULT_BLOOM_JSON.read_text(encoding="utf-8"))
    data["enabled"] = bool(enabled)
    data["threshold"] = float(threshold)
    data["prefilter_gain"] = float(prefilter_gain)
    data["intensity"] = float(intensity)
    return data


def _convert_dx10_dds_if_needed(src_path: Path) -> Path:
    """If src_path is a RenderDoc DX10 RGBA16F 1024x32 DDS (148-byte header),
    convert it to a legacy 128-byte FourCC=113 DDS in temp cache so zzz_toon.native_color can load it.
    """
    raw = src_path.read_bytes()
    size = 32
    payload_len = (size ** 3) * 8  # 262144 bytes
    if len(raw) == 128 + payload_len:
        return src_path
    if len(raw) == 148 + payload_len and raw[:4] == b"DDS " and raw[84:88] == b"DX10":
        header = bytearray(raw[:128])
        # Set dwFlags = DDPF_FOURCC (0x4), dwFourCC = 113 (D3DFMT_A16B16G16R16F)
        struct.pack_into("<II", header, 80, 0x4, 113)
        converted = bytes(header) + raw[148:]
        digest = hashlib.sha256(converted).hexdigest()[:16]
        out_path = Path(tempfile.gettempdir()) / f"zzz_shader_lut_{digest}.dds"
        if not out_path.is_file():
            out_path.write_bytes(converted)
        return out_path
    raise ValueError(
        f"不支持的 DDS LUT 尺寸 ({len(raw)} 字节)：需要 1024x32 RGBA16F DDS (262272 或 262292 字节)"
    )


def build_lut_profile(preset_mode: str, custom_path: str, exposure: float, enabled: bool = True):
    """Build a zzz_toon.native_color compatible LUT profile dict."""
    if preset_mode == "CUSTOM" and custom_path:
        p = Path(custom_path)
        if not p.is_file():
            raise FileNotFoundError(f"自定义 LUT 文件不存在: {p}")
        ext = p.suffix.lower()
        if ext == ".dds":
            dds_path = _convert_dx10_dds_if_needed(p)
            digest = hashlib.sha256(dds_path.read_bytes()).hexdigest()
            return {
                "schema": "zzz-toon-character-lut/1",
                "enabled": bool(enabled),
                "size": 32,
                "exposure": float(exposure),
                "layout": "linear-strip-dds-row0-at-uv0",
                "texture": str(dds_path),
                "source_format": "dds-rgba16f",
                "source": digest,
                "scope": f"Custom DDS LUT ({p.name})",
            }
        # EXR or other linear image strip
        digest = hashlib.sha256(p.read_bytes()).hexdigest()
        return {
            "schema": "zzz-toon-character-lut/1",
            "enabled": bool(enabled),
            "size": 32,
            "exposure": float(exposure),
            "layout": "linear-strip-dds-row0-at-uv0",
            "texture": str(p),
            "source_format": "exr",
            "source": digest,
            "scope": f"Custom EXR LUT ({p.name})",
        }

    # Built-in verified real capture LUT (frame5386 EID 10778)
    if not DEFAULT_LUT_DDS.is_file():
        raise FileNotFoundError(f"插件内置 LUT 缺失: {DEFAULT_LUT_DDS}")
    digest = hashlib.sha256(DEFAULT_LUT_DDS.read_bytes()).hexdigest()
    return {
        "schema": "zzz-toon-character-lut/1",
        "enabled": bool(enabled),
        "size": 32,
        "exposure": float(exposure),
        "layout": "linear-strip-dds-row0-at-uv0",
        "texture": str(DEFAULT_LUT_DDS),
        "source_format": "dds-rgba16f",
        "source": digest,
        "scope": "Built-in ZZZ Real Capture LUT (frame5386 DeferredShadingForCharacter PS26)",
    }


def default_material_params(kind: str):
    """Return a clean ZZZ GAME-mode material parameter dictionary when no Material JSON is provided."""
    kind = (kind or "body").lower()
    if kind == "face":
        shadow = [(0.86, 0.72, 0.72, 1.0)] * 5
        shallow = [(0.95, 0.86, 0.85, 1.0)] * 5
        outline = [(0.42, 0.27, 0.24, 1.0)] * 5
        floats = {
            "_SkinMatId": 0.0,
            "_Outline": 1.0,
            "_OutlineWidth": 0.85,
            "_DstBlend": 0.0,
            "_FaceShadowSoftness": 0.06,
        }
    elif kind == "hair":
        shadow = [(0.62, 0.64, 0.74, 1.0)] * 5
        shallow = [(0.82, 0.83, 0.88, 1.0)] * 5
        outline = [(0.26, 0.26, 0.30, 1.0)] * 5
        floats = {
            "_SkinMatId": 0.0,
            "_Outline": 1.0,
            "_OutlineWidth": 1.0,
            "_DstBlend": 0.0,
            "_SpecularIntensity": 0.45,
        }
    elif kind in ("eye", "brow"):
        shadow = [(0.85, 0.85, 0.88, 1.0)] * 5
        shallow = [(0.95, 0.95, 0.96, 1.0)] * 5
        outline = [(0.20, 0.20, 0.20, 1.0)] * 5
        floats = {
            "_SkinMatId": 0.0,
            "_Outline": 0.0,
            "_OutlineWidth": 0.0,
            "_DstBlend": 0.0,
        }
    else:
        # body / cloth / metal / accessory
        shadow = [
            (0.84, 0.69, 0.68, 1.0),  # ID1 skin default
            (0.58, 0.60, 0.70, 1.0),  # ID2 cloth
            (0.58, 0.60, 0.70, 1.0),  # ID3 trim
            (0.55, 0.58, 0.68, 1.0),  # ID4 metal
            (0.58, 0.60, 0.70, 1.0),  # ID5 accent
        ]
        shallow = [
            (0.95, 0.85, 0.84, 1.0),
            (0.78, 0.80, 0.86, 1.0),
            (0.78, 0.80, 0.86, 1.0),
            (0.76, 0.78, 0.85, 1.0),
            (0.78, 0.80, 0.86, 1.0),
        ]
        outline = [(0.22, 0.20, 0.24, 1.0)] * 5
        floats = {
            "_SkinMatId": 0.0,
            "_Outline": 1.0,
            "_OutlineWidth": 1.0,
            "_DstBlend": 0.0,
        }

    return {
        "color_encoding": "native-property",
        "shader_ref": None,
        "ShadowColor": shadow,
        "ShallowColor": shallow,
        "SpecularColor": [(1.0, 1.0, 1.0, 1.0)] * 5,
        "OutlineColor": outline,
        "RimGlowLightColor": [(1.0, 1.0, 1.0, 1.0)] * 5,
        "FresnelColor": [(0.0, 0.0, 0.0, 1.0)] * 5,
        "UISunColor": [(1.0, 1.0, 1.0, 1.0)] * 5,
        "NativeOutlineColor": outline,
        "NativeMaterialColor": (1.0, 1.0, 1.0, 1.0),
        "Color": (1.0, 1.0, 1.0, 1.0),
        "floats": floats,
        "matcap": None,
        "use_mask": False,
    }
