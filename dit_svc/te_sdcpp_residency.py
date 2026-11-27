"""sdcpp TE 驻留：状态机，不碰 comfy 登记和 torch 权重。

权重只活在 sdcpp 侧（02c 二进制）；torch 侧零 TE 权重，`inventory`
只报状态 + catalog 字节。02b 只做门槛和状态，实际搬运在 02c 接二进制。
"""
from dit_svc.operations import OperationError


class SdcppResidency:
    def __init__(self, runtime):
        self.runtime = runtime

    def _backend(self):
        return self.runtime.weights.backends["te"]

    def move(self, backend, device):
        backend.require_sdcpp_binary()
        state = backend.sdcpp_state.get("te.model", "absent")
        if device == "cuda:0":
            if state != "ram":
                raise OperationError(
                    "MISSING_UNITS", "sdcpp TE 未在 RAM，先 disk2ram",
                    409, False,
                    {"missing": ["te.model"],
                     "hint": "POST /api/weights/te/disk2ram {\"mode\":\"all\"}"})
            raise OperationError(
                "TE_SDCPP_NOT_READY", "sdcpp 上卡走二进制（02c 接线中）",
                503, True, {})
        if device == "cpu":
            if state not in ("ram", "cuda:0"):
                return
            raise OperationError(
                "TE_SDCPP_NOT_READY", "sdcpp 下卡走二进制（02c 接线中）",
                503, True, {})
        raise OperationError(
            "INVALID_REQUEST", "未知设备 %r" % (device,), 400, False)

    def require(self, backend):
        backend.require_sdcpp_binary()
        if backend.sdcpp_state.get("te.model") != "cuda:0":
            raise OperationError(
                "MISSING_RESIDENCE", "sdcpp TE 没有有效 CUDA 驻留，先 ram2vram",
                409, False)
