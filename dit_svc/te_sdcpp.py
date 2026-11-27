"""sdcpp GGUF 生态 TE：load/tokenize/encode/投影（02 落地中）。

当前为架子：load_sdcpp_clip 直接报 TE_SDCPP_NOT_READY，disk2ram 走到
这一步会结构化失败，不会静默 fallback 到 comfy 分支。投影数学与对齐
测试见 plan_20261127_232926/02_te_backend.md。
"""
from dit_svc.operations import OperationError


def load_sdcpp_clip(backend, torch, operation=None):
    raise OperationError(
        "TE_SDCPP_NOT_READY", "sdcpp TE loader 还没落地（02 进行中）",
        503, True,
        {"hint": "先用 comfy 4b/gguf recipe；sdcpp 需要时问主人要哪个权重文件"})


def encode_with_sdcpp(backend, prompt, ref_items, mode):
    raise OperationError(
        "TE_SDCPP_NOT_READY", "sdcpp TE encode 还没落地（02 进行中）",
        503, True, {})


def apply_celeb_projection(hidden, proj):
    raise OperationError(
        "TE_SDCPP_NOT_READY", "sdcpp celeb 投影还没落地（02 进行中）",
        503, True, {})
