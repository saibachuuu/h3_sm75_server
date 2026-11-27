"""sdcpp TE 驻留（02 落地中）：对标 te_residency 的 require/inference/snapshot。

当前为架子，不碰 mm.current_loaded_models，账本走 sdcpp unit 表。
"""


class SdcppResidency:
    def __init__(self, runtime):
        self.runtime = runtime

    def require(self, backend):
        from dit_svc.operations import OperationError
        raise OperationError(
            "TE_SDCPP_NOT_READY", "sdcpp 驻留还没落地（02 进行中）",
            503, True, {})

    def move(self, backend, device):
        from dit_svc.operations import OperationError
        raise OperationError(
            "TE_SDCPP_NOT_READY", "sdcpp 搬运还没落地（02 进行中）",
            503, True, {})
