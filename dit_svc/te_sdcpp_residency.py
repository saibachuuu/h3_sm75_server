"""Physical inventory and residency guard for the native TE group."""
import contextlib

from dit_svc import te_sdcpp
from dit_svc import weights as W
from dit_svc.operations import OperationError

_MODEL = "te.model"
_PROJ = "te.proj"
_DEVICE = "cuda:0"


class SdcppResidency:
    def __init__(self, runtime):
        self.runtime = runtime

    @staticmethod
    def _projection_inventory(projection):
        return W.storage_inventory(projection, owner=_PROJ)

    def inventory(self, backend):
        units, issues, digest = {}, [], []
        if backend.obj is not None:
            nbytes, allocation = backend.obj.inspect()
            if bool(nbytes) != bool(allocation):
                issues.append("sdcpp TE CUDA bytes and allocation ID disagree")
            units[_MODEL] = {"device": _DEVICE if nbytes else "cpu", "cpu": 0, "cuda": nbytes}
            if allocation:
                digest.append("sdcpp-cuda:%d:%d" % (allocation, nbytes))
            projection = backend.sdcpp_proj
            if projection is None:
                units[_PROJ] = {"device": "cpu", "cpu": 0, "cuda": 0}
            else:
                inv = self._projection_inventory(projection)
                units[_PROJ] = {"device": "mixed" if inv.total_cpu else _DEVICE,
                                "cpu": inv.total_cpu, "cuda": inv.total_cuda}
                issues.extend(inv.uninspectable)
                if inv.meta_tensors or not inv.total_cuda:
                    issues.append("sdcpp projection has missing CUDA storage")
                digest.extend(e["storage_id"] for e in inv.entries)
        return {"units": units, "uninspectable": issues, "storage_digest": digest}

    def move(self, backend, device):
        session = backend.obj
        if device == "cpu":
            if session is not None:
                session.set_cuda(False)
                backend.sdcpp_proj = None
            return
        if device != _DEVICE:
            raise OperationError("INVALID_REQUEST", "未知设备 %r" % (device,), 400, False)
        if session is None:
            raise OperationError("MISSING_UNITS", "sdcpp TE 未在 RAM，先 disk2ram",
                                 409, False, {"missing": [_MODEL, _PROJ]})
        if backend.sdcpp_proj is not None:
            session.set_cuda(True)
            return

        import torch

        projection = None
        try:
            # Prepare projection first: native capacity checks then see all its allocations.
            projection = te_sdcpp.prepare_celeb_projection(backend.config["proj"],
                                                           backend.sdcpp_tap, device)
            inv = self._projection_inventory(projection)
            if inv.uninspectable or inv.meta_tensors or inv.total_cpu or not inv.total_cuda:
                raise OperationError("MOVE_FAILED", "投影未完整上卡", 500, False)
            session.set_cuda(True)
            backend.sdcpp_proj = projection
        except torch.OutOfMemoryError as exc:
            raise OperationError("CUDA_OOM", "TE 投影显存不足，未自动卸载其它模型",
                                 409, True) from exc
        finally:
            # An error traceback must not hold the staged CUDA projection alive.
            projection = None

    def require(self, backend):
        if backend.obj is not None and backend.sdcpp_proj is not None and all(backend.obj.inspect()):
            return
        raise OperationError("MISSING_RESIDENCE", "sdcpp TE 没有完整 CUDA 驻留，先 ram2vram",
                             409, False)

    def _snapshot(self, backend):
        # Shares the physical audit of other groups and existing Comfy entries;
        # it does not install Comfy guards or import Comfy in a TE-only runtime.
        snapshot = self.runtime.te_residence.snapshot(exclude_te=True)
        inv = self.inventory(backend)
        snapshot["te"] = {"units": inv["units"], "uninspectable": inv["uninspectable"],
                          "storages": sorted(inv["storage_digest"])}
        return snapshot

    @contextlib.contextmanager
    def inference(self, backend, operation=None):
        residence = self.runtime.te_residence
        before = self._snapshot(backend)
        te = before["te"]
        if te["uninspectable"] or any(te["units"].get(uid, {}).get("device") != _DEVICE
                                      for uid in (_MODEL, _PROJ)):
            raise OperationError("MISSING_RESIDENCE", "sdcpp TE 没有完整 CUDA 驻留，先 ram2vram",
                                 409, False, te)
        proof = {}
        try:
            yield proof
        finally:
            try:
                after = self._snapshot(backend)
            except OperationError:
                self.runtime.device_healthy = False
                raise
            residence.assert_unchanged(before, after)
            proof.update(unchanged=True, models=sorted(after),
                         storage_sha256=residence._digest(after))
