"""Native Qwen3-VL text encoder and separately resident Celeb projection."""
import ctypes as C
import json
import math
import os
import re
import struct
import weakref

from dit_svc import weights as W
from dit_svc.operations import OperationError

ENCODER_WIDTH = 2560
COND_WIDTH = 5120
_ENCODER_LAYERS = 36
_STATS = ("mean_in", "std_in", "mean_out", "std_out")
_COEFFICIENTS = (*_STATS, "W", "sink_out")
_MLP_DTYPE = ("F16", "BF16", "F32", "F64")


class _Image(C.Structure):
    _fields_ = [("width", C.c_uint32), ("height", C.c_uint32),
                ("rgb", C.POINTER(C.c_float))]


class _Result(C.Structure):
    _fields_ = [("hidden", C.POINTER(C.c_float)), ("tags", C.POINTER(C.c_int32)),
                ("n_tokens", C.c_size_t), ("width", C.c_size_t),
                ("tokenize_s", C.c_double)]


def _load_library(path):
    try:
        if not isinstance(path, str) or not path:
            raise ValueError("options.sdcpp_library 必须指向 sdcpp-te-runtime 共享库")
        if os.name == "nt":
            # PyTorch loads its bundled CUDA DLLs; ctypes intentionally ignores PATH.
            import torch  # noqa: F401
        lib = C.CDLL(os.path.abspath(path))
        signatures = (
            ("abi_version", C.c_uint32, ()),
            ("last_error", C.c_char_p, ()),
            ("open", C.c_int, (C.c_char_p, C.c_char_p, C.c_char_p, C.c_int,
                               C.POINTER(C.c_void_p))),
            ("set_cuda", C.c_int, (C.c_void_p, C.c_int)),
            ("inspect", C.c_int, (C.c_void_p, C.POINTER(C.c_size_t), C.POINTER(C.c_uint64))),
            ("encode", C.c_int, (C.c_void_p, C.c_char_p, C.POINTER(_Image), C.c_size_t,
                                 C.c_int, C.POINTER(C.POINTER(_Result)))),
            ("free_result", None, (C.POINTER(_Result),)),
            ("close", None, (C.c_void_p,)),
        )
        for name, result, args in signatures:
            fn = getattr(lib, "sd_te_" + name)
            fn.restype, fn.argtypes = result, args
        version = lib.sd_te_abi_version()
        if version != 1:
            raise ValueError("不支持的 sdcpp TE ABI: %d" % version)
        return lib
    except (OSError, AttributeError, ValueError) as exc:
        raise OperationError("TE_SDCPP_NOT_READY", "无法加载 sdcpp TE 共享库: %s" % exc,
                             503, True, {"library": path}) from exc


def _utf8(value):
    if value is None:
        return None
    if not isinstance(value, str) or "\0" in value:
        raise OperationError("INVALID_REQUEST", "sdcpp TE 需要不含 NUL 的文本", 400, False)
    return value.encode("utf-8")


class SdcppSession:
    """Owns one ABI session. TeBackend serializes all calls with its group lock."""

    def __init__(self, config, tap):
        options = config.get("options") or {}
        self._threads = options.get("threads", 4)
        if type(self._threads) is not int or not 0 < self._threads < 2**31:
            raise OperationError("INVALID_REQUEST", "options.threads 必须为正整数", 400, False)
        self._lib = _load_library(options.get("sdcpp_library"))
        self._handle = C.c_void_p()
        self._check(self._lib.sd_te_open(_utf8(config["path"]), _utf8(config.get("mmproj")),
                                         _utf8(options.get("tokenizer")), tap,
                                         C.byref(self._handle)), "open")
        self._close = weakref.finalize(self, self._lib.sd_te_close, self._handle)

    def _check(self, status, action):
        if not status:
            return
        if status == 1:
            code, http, retry = (("INCOMPATIBLE_TE", 422, False) if action == "open"
                                 else ("INVALID_REQUEST", 400, False))
        elif status == 3:
            code, http, retry = "MISSING_RESIDENCE", 409, False
        elif status == 5:
            code, http, retry = "CUDA_OOM", 409, True
        else:
            code = {"open": "TE_SDCPP_LOAD_FAILED", "encode": "ENCODE_FAILED",
                    "inspect": "UNINSPECTABLE_WEIGHTS"}.get(action, "MOVE_FAILED")
            http, retry = 500, True
        details = self._lib.sd_te_last_error() or b"unknown native error"
        raise OperationError(code, "sdcpp TE %s: %s" % (action, details.decode("utf-8", "replace")),
                             http, retry, {"native_status": status})

    def set_cuda(self, resident):
        self._check(self._lib.sd_te_set_cuda(self._handle, int(resident)), "set_cuda")

    def inspect(self):
        cuda_bytes, allocation_id = C.c_size_t(), C.c_uint64()
        self._check(self._lib.sd_te_inspect(self._handle, C.byref(cuda_bytes),
                                            C.byref(allocation_id)), "inspect")
        return cuda_bytes.value, allocation_id.value

    def encode(self, prompt, ref_items):
        import numpy as np
        import torch

        images = (_Image * len(ref_items))()
        buffers = []  # Keep each owner alive while C reads its RGB pointer.
        for i, item in enumerate(ref_items):
            rgb = item["data"]
            if (item["type"] != "image" or rgb.ndim != 4 or rgb.shape[0] != 1
                    or rgb.shape[3] != 3):
                raise OperationError("INVALID_REQUEST", "sdcpp 参考图必须为 [1,H,W,3]", 400, False)
            rgb = rgb.to(device="cpu", dtype=torch.float32).contiguous()
            buffers.append(rgb)
            images[i] = _Image(rgb.shape[2], rgb.shape[1],
                               C.cast(rgb.data_ptr(), C.POINTER(C.c_float)))
        result = C.POINTER(_Result)()
        self._check(self._lib.sd_te_encode(self._handle, _utf8(prompt), images, len(images),
                                           self._threads, C.byref(result)), "encode")
        try:
            if not result:
                raise OperationError("INCOMPATIBLE_COND", "sdcpp TE 未返回条件输出", 422, False)
            value = result.contents
            n, w = value.n_tokens, value.width
            if (not n or w != ENCODER_WIDTH or not value.hidden or not value.tags
                    or not math.isfinite(value.tokenize_s) or value.tokenize_s < 0):
                raise OperationError("INCOMPATIBLE_COND", "sdcpp TE 输出形状或耗时无效", 422, False)
            # Transfer hidden synchronously, and copy tags before freeing the ABI buffers.
            hidden = torch.from_numpy(np.ctypeslib.as_array(value.hidden, (1, n, w))).to("cuda:0")
            tags = torch.from_numpy(np.ctypeslib.as_array(value.tags, (1, n))).clone()
            return hidden, tags, value.tokenize_s
        finally:
            self._lib.sd_te_free_result(result)

    def close(self):
        self._close()
        self._handle = None


def read_safetensors_header(path):
    """只读 header（tensor 名/shape/metadata），不碰权重数据。"""
    try:
        with open(path, "rb") as f:
            size = struct.unpack("<Q", f.read(8))[0]
            if not 0 < size <= W.HEADER_MAX_BYTES:
                raise ValueError("safetensors header 长度不合法")
            blob = f.read(size)
            if len(blob) != size:
                raise ValueError("safetensors header 不完整")
            header = json.loads(blob.decode("utf-8"))
            if not isinstance(header, dict) or not isinstance(header.get("__metadata__", {}), dict):
                raise ValueError("safetensors header 或 metadata 不是对象")
    except (OSError, ValueError, struct.error) as exc:
        raise OperationError(
            "TE_HEADER_UNREADABLE", "读 safetensors 头失败: %s" % exc,
            500, True, {"path": path}) from exc
    meta = header.get("__metadata__", {}) or {}
    tensors = {k: v for k, v in header.items() if k != "__metadata__"}
    return {"metadata": meta, "tensors": tensors}


def _incompatible_projection(path, message):
    return OperationError("INCOMPATIBLE_PROJECTION", message, 422, False, {"projection": path})


def _invalid_projection(path, message):
    return OperationError("INVALID_PROJECTION_CONFIG", message, 422, False,
                          {"projection": path})


def _projection_tap(path, metadata):
    try:
        value = metadata.get("tap")
        if not isinstance(value, str):
            raise ValueError("tap is not a safetensors metadata string")
        tap = int(value)
    except (TypeError, ValueError) as exc:
        raise _invalid_projection(path, "投影 metadata 缺少有效 tap") from exc
    if not 0 <= tap < _ENCODER_LAYERS:
        raise _incompatible_projection(path, "投影 tap 超出 Qwen3-VL-4B 层数: %d" % tap)
    return tap


def _mlp_layers(proj):
    return sorted({int(key.split(".")[1]) for key in proj if key.startswith("mlp.")})


def validate_recipe_files(config):
    """Validate projection metadata only; the native open validates the TE catalog."""
    path = config.get("proj")
    if not path or not os.path.isfile(path):
        raise _invalid_projection(path, "sdcpp 模式 proj 必须是已存在文件")
    header = read_safetensors_header(path)
    tap = _projection_tap(path, header["metadata"])
    tensors = header["tensors"]
    if "control" in tensors:
        raise _invalid_projection(path, "sdcpp 只支持已训练的投影")

    def shape_for(key, dtypes):
        entry = tensors.get(key)
        shape = entry.get("shape") if isinstance(entry, dict) else None
        if (not isinstance(shape, list) or not shape
                or any(type(dim) is not int or dim <= 0 for dim in shape)
                or entry.get("dtype") not in dtypes):
            raise _invalid_projection(path, "%s 缺失、形状或精度无效" % key)
        return shape

    def check(key, shape, dtypes):
        if shape_for(key, dtypes) != shape:
            raise _incompatible_projection(path, "%s 形状应为 %s" % (key, shape))

    for key in _STATS:
        check(key, [ENCODER_WIDTH if key.endswith("_in") else COND_WIDTH], ("F32",))
    if "W" in tensors:
        check("W", [ENCODER_WIDTH, COND_WIDTH], ("F32",))
    if "sink_out" in tensors and shape_for("sink_out", _MLP_DTYPE) not in ([COND_WIDTH], [1, COND_WIDTH]):
        raise _incompatible_projection(path, "sink_out 形状无效")
    if any(key.startswith("mlp.") and not re.fullmatch(r"mlp\.(0|[1-9]\d*)\.(weight|bias)", key)
           for key in tensors):
        raise _invalid_projection(path, "MLP 权重键无效")
    layers = _mlp_layers(tensors)
    width = ENCODER_WIDTH
    for index in layers:
        shape = shape_for("mlp.%d.weight" % index, _MLP_DTYPE)
        if len(shape) != 2 or shape[1] != width:
            raise _incompatible_projection(path, "MLP 第 %d 层输入维度不匹配" % index)
        width = shape[0]
        key = "mlp.%d.bias" % index
        if key in tensors:
            check(key, [width], _MLP_DTYPE)
    if layers and width != COND_WIDTH:
        raise _incompatible_projection(path, "MLP 输出维度不匹配")
    if not layers and "W" not in tensors:
        raise _invalid_projection(path, "投影既没有 W，也没有 MLP")
    return tap


def load_celeb_projection(proj_path):
    """Load and validate a CPU projection; used only while preparing its CUDA copy."""
    from safetensors import SafetensorError, safe_open
    from dit_svc.clipproj_resident import validate_projection_dict

    try:
        with safe_open(proj_path, framework="pt", device="cpu") as source:
            metadata = source.metadata() or {}
            tap = _projection_tap(proj_path, metadata)
            proj = {key: source.get_tensor(key) for key in source.keys()}
    except (OSError, SafetensorError) as exc:
        raise _invalid_projection(proj_path, "投影文件读取失败: %s" % exc) from exc
    proj["tap"] = tap
    d_in, d_out = validate_projection_dict(proj, os.path.basename(proj_path))
    return {"proj": proj, "d_in": d_in, "d_out": d_out, "tap": tap, "metadata": metadata}


def build_celeb_residual(proj, device):
    """Recreate ClipProj Linear–GELU in the first weight's file precision."""
    import torch.nn as nn

    indices = _mlp_layers(proj)
    if not indices:
        return None
    dtype = proj["mlp.%d.weight" % indices[0]].dtype
    modules = []
    for index in indices:
        if modules:
            modules.append(nn.GELU())
        weight = proj["mlp.%d.weight" % index]
        bias = proj.get("mlp.%d.bias" % index)
        # Create only the parameter descriptors before adopting the actual weights.
        linear = nn.Linear(weight.shape[1], weight.shape[0], bias=bias is not None,
                           device="meta", dtype=dtype)
        linear.weight = nn.Parameter(weight.to(device=device, dtype=dtype), requires_grad=False)
        if bias is not None:
            linear.bias = nn.Parameter(bias.to(device=device, dtype=dtype), requires_grad=False)
        modules.append(linear)
    return nn.Sequential(*modules).eval()


def prepare_celeb_projection(proj_path, tap, device):
    import torch
    from dit_svc.clipproj_resident import ResidentGpuCache

    info = load_celeb_projection(proj_path)
    if (info["d_in"], info["d_out"], info["tap"]) != (ENCODER_WIDTH, COND_WIDTH, tap):
        raise _incompatible_projection(proj_path, "投影维度或 tap 与 disk2ram 不符")
    proj = info["proj"]
    coeffs = ResidentGpuCache({key: proj[key].to(device=device, dtype=torch.float32)
                               for key in _COEFFICIENTS if key in proj})
    return ResidentGpuCache(proj=coeffs, mlp=build_celeb_residual(proj, device))


def apply_celeb_projection(hidden, proj, mlp=None):
    """Project [B,T,2560] using the explicitly prepared tensors, without weight copies."""
    h = hidden.float()
    xn = (h - proj["mean_in"]) / proj["std_in"]
    yn = xn @ proj["W"] if "W" in proj else None
    if mlp is not None:
        residual = mlp(xn.to(mlp[0].weight.dtype)).float()
        yn = residual if yn is None else yn + residual
    elif any(key.startswith("mlp.") for key in proj):
        raise _invalid_projection(None, "MLP 残差尚未准备")
    if yn is None:
        raise _invalid_projection(None, "投影既没有 W，也没有 MLP")
    cond = yn * proj["std_out"] + proj["mean_out"]
    if "sink_out" in proj and cond.shape[1] > 0:
        cond[:, 0] = proj["sink_out"]
    return cond
