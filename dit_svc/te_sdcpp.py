"""sdcpp GGUF 生态 TE：header 校验 + celeb 投影 torch 实现。

投影数学与远端 clipproj 插件 `ProjectedCLIP._encode` 一字对齐
（`clipproj_nodes.py`，2026-11-27 核对）：先 fp32 归一化，乘 W，
加文件精度 MLP 残差，反归一化，最后 sink 替换第 0 token。
tap 来自 safetensors metadata（`tap=24`），不是 tensor key。
"""
import json
import os
import struct

from dit_svc.operations import OperationError


def read_safetensors_header(path):
    """只读 header（tensor 名/shape/metadata），不碰权重数据。"""
    try:
        with open(path, "rb") as f:
            size = struct.unpack("<Q", f.read(8))[0]
            header = json.loads(f.read(size).decode("utf-8"))
    except (OSError, ValueError, struct.error) as exc:
        raise OperationError(
            "TE_HEADER_UNREADABLE", "读 safetensors 头失败: %s" % exc,
            500, True, {"path": path}) from exc
    meta = header.get("__metadata__", {}) or {}
    tensors = {k: v for k, v in header.items() if k != "__metadata__"}
    return {"metadata": meta, "tensors": tensors}


def validate_te_arch(header, tap=24):
    """核对 Qwen3-VL-4B 架构：hidden 2560、36 层、tap 有效、视觉塔在。"""
    tensors = header["tensors"]
    qproj = [k for k in tensors
             if k.startswith("model.language_model.layers.")
             and k.endswith("self_attn.q_proj.weight")]
    if not qproj:
        raise OperationError(
            "INCOMPATIBLE_TE", "TE 头里找不到 language_model q_proj", 422, False,
            {"hint": "确认是 qwen3vl_4b 系列 safetensors"})
    layers = set()
    hidden = None
    for k in qproj:
        parts = k.split(".")
        try:
            layers.add(int(parts[3]))
        except (IndexError, ValueError):
            continue
        shape = tensors[k].get("shape")
        if shape and len(shape) == 2 and hidden is None:
            hidden = int(shape[1])
    n_layers = (max(layers) + 1) if layers else 0
    if hidden != 2560 or n_layers != 36:
        raise OperationError(
            "INCOMPATIBLE_TE",
            "TE 架构不是 Qwen3-VL-4B（hidden=%s layers=%s）" % (hidden, n_layers),
            422, False, {"hidden": hidden, "layers": n_layers})
    if not isinstance(tap, int) or not 0 <= tap < n_layers:
        raise OperationError(
            "INCOMPATIBLE_PROJECTION", "tap=%r 与 encoder 层数不符" % (tap,),
            422, False, {"tap": tap, "layers": n_layers})
    visual = any(k.startswith("model.visual.") or k.startswith("visual.")
                 for k in tensors)
    return {"hidden": hidden, "layers": n_layers, "tap": tap,
            "has_visual": visual, "num_tensors": len(tensors)}


def sdcpp_load_not_ready():
    return OperationError(
        "TE_SDCPP_NOT_READY", "sdcpp TE 权重装载还没落地（02b 接线中）",
        503, True,
        {"hint": "先用 comfy 4b/gguf recipe；权重对齐见 plan 02"})


def validate_recipe_files(config):
    """校验 recipe 两文件头：TE 架构 + 投影 tap/dims。返回 arch 信息。"""
    header = read_safetensors_header(config["path"])
    proj_path = config.get("proj")
    if not proj_path or not os.path.isfile(proj_path):
        raise OperationError(
            "INVALID_PROJECTION_CONFIG", "sdcpp 模式 proj 必须是已存在文件",
            422, False, {"proj": proj_path})
    pheader = read_safetensors_header(proj_path)
    try:
        tap = int((pheader["metadata"] or {}).get("tap"))
    except (TypeError, ValueError):
        raise OperationError(
            "INVALID_PROJECTION_CONFIG", "投影 metadata 缺少 tap", 422, False,
            {"projection": os.path.basename(proj_path)})
    arch = validate_te_arch(header, tap=tap)
    arch["proj"] = os.path.basename(proj_path)
    return arch


def load_celeb_projection(proj_path):
    """读 celeb-mlp 投影文件：metadata 注入 tap，插件同款校验。"""
    from safetensors.torch import load_file
    from dit_svc.clipproj_resident import validate_projection_dict
    try:
        header = read_safetensors_header(proj_path)
        proj = load_file(proj_path, device="cpu")
    except OperationError:
        raise
    except Exception as exc:
        raise OperationError(
            "INVALID_PROJECTION_CONFIG", "投影文件读取失败: %s: %s"
            % (type(exc).__name__, exc), 422, False,
            {"projection": proj_path}) from exc
    try:
        tap = int(header["metadata"].get("tap"))
    except (TypeError, ValueError):
        raise OperationError(
            "INVALID_PROJECTION_CONFIG", "投影 metadata 缺少 tap", 422, False,
            {"projection": os.path.basename(proj_path)})
    proj["tap"] = tap
    d_in, d_out = validate_projection_dict(proj, os.path.basename(proj_path))
    return {"proj": proj, "d_in": d_in, "d_out": d_out, "tap": tap,
            "metadata": header["metadata"]}


def apply_celeb_projection(hidden, proj, mlp=None):
    """hidden [B, seq, d_in]（任意 device/dtype）-> cond [B, seq, d_out]。

    与插件 `_encode` 后半段同构。MLP（若文件带）在文件精度里跑；
    文件带 MLP 但没给已上卡的 mlp 模块时报 NOT_READY（02b 接 GPU 缓存）。
    """
    import torch
    h = hidden.float()
    dev = h.device
    f32 = torch.float32
    xn = (h - proj["mean_in"].to(device=dev, dtype=f32))
    xn = xn / proj["std_in"].to(device=dev, dtype=f32)
    yn = None
    if "W" in proj:
        yn = xn @ proj["W"].to(device=dev, dtype=f32)
    if any(k.startswith("mlp.") for k in proj):
        if mlp is None:
            raise OperationError(
                "TE_SDCPP_NOT_READY", "MLP 残差走 GPU 常驻缓存（02b 接线中）",
                503, True, {})
        td = mlp[0].weight.dtype
        sortie = mlp(xn.to(td)).float()
        yn = sortie if yn is None else yn + sortie
    if yn is None:
        raise OperationError(
            "INVALID_PROJECTION_CONFIG", "投影既没有 W 也没有 MLP", 422, False)
    cond = yn * proj["std_out"].to(device=dev, dtype=f32)
    cond = cond + proj["mean_out"].to(device=dev, dtype=f32)
    sink = proj.get("sink_out")
    if sink is not None and cond.shape[1] > 0:
        cond[:, 0] = sink.to(device=cond.device, dtype=cond.dtype)
    return cond
