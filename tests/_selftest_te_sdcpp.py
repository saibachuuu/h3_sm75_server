"""sdcpp GGUF 生态模式：recipe/kind、flash 门槛（fake，不读权重文件）。

覆盖（对应 plan 01/05/06/07）：
* te_manager VALID_KINDS 含 sdcpp；validate_config 校验；
* default_kind 不变（sdcpp 必须显式指定，不自动推导）；
* build_units factory 区分 te-sdcpp-v1/te-comfy-v1；
* construct_cpu sdcpp 走 te_sdcpp 分支（当前架子报 TE_SDCPP_NOT_READY，不 fallback comfy）；
* runtime.is_sdcpp_te / require_flash；
* capabilities / operation_admission / job_admission 的 flash 门槛。
"""
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from dit_svc import api_validation as AV  # noqa: E402
from dit_svc.operations import OperationError  # noqa: E402
from dit_svc.runtime import Runtime  # noqa: E402
from dit_svc.te_manager import TeBackend, VALID_KINDS  # noqa: E402


def make_runtime(te_kind=None, attn="none", dit_state="vram"):
    runtime = Runtime(SimpleNamespace(attn=attn), None)
    runtime.env_ready = True
    runtime.device_healthy = True
    runtime.unet = object()
    runtime.model_shifted = object()
    if te_kind is not None:
        backend = runtime.weights.backends["te"]
        backend.config = {"kind": te_kind, "path": "D:/fake_te.safetensors",
                          "proj": "celeb-mlp.safetensors", "mmproj": None,
                          "options": {}}
    models = {
        "dit": {"state": dit_state, "catalog_ready": True,
                "units": [{"id": "dit.blocks.0", "state": "vram"}]},
        "vae.video": {"state": "ram"}, "vae.audio": {"state": "ram"},
        "te": {"state": "vram"},
    }
    runtime.weights_snapshot = lambda: {"models": models}
    runtime.dit_probe_missing = lambda models=None: []
    runtime.weights.preflight_encode = lambda request=None: None
    return runtime


class SdcppKindTests(unittest.TestCase):
    def test_valid_kinds_include_sdcpp(self):
        self.assertIn("sdcpp", VALID_KINDS)
        self.assertIn("sdcpp", TeBackend.VALID_KINDS)

    def test_validate_sdcpp_needs_gguf_or_safetensors(self):
        backend = TeBackend.__new__(TeBackend)
        with self.assertRaises(ValueError):
            backend.validate_config({"kind": "sdcpp", "path": "D:/x.pt"})
        backend.validate_config({"kind": "sdcpp", "path": "D:/x.gguf",
                                 "proj": "p.safetensors"})
        backend.validate_config({"kind": "sdcpp", "path": "D:/x.safetensors",
                                 "proj": "p.safetensors"})

    def test_validate_sdcpp_needs_proj(self):
        backend = TeBackend.__new__(TeBackend)
        with self.assertRaises(ValueError):
            backend.validate_config({"kind": "sdcpp", "path": "D:/x.gguf"})

    def test_default_kind_unchanged(self):
        backend = TeBackend.__new__(TeBackend)
        self.assertEqual(backend.default_kind({"path": "D:/x.gguf"}), "gguf")
        self.assertEqual(backend.default_kind(
            {"path": "D:/x.safetensors", "proj": "p"}), "4b")
        self.assertEqual(backend.default_kind({"path": "D:/x.safetensors"}),
                         "checkpoint")
        # sdcpp 永不自动推导，必须显式指定
        self.assertNotEqual(backend.default_kind({"path": "D:/x.gguf"}), "sdcpp")

    def test_attn_modes_include_flash(self):
        self.assertIn("flash", AV.ATTN_MODES)
        req = AV.validate_attn_install_request({"mode": "flash"})
        self.assertEqual(req["mode"], "flash")


class SdcppConstructTests(unittest.TestCase):
    def test_sdcpp_construct_uses_sdcpp_branch(self):
        import tempfile
        import os
        from dit_svc import weights as W
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "te.gguf")
            proj = os.path.join(tmp, "proj.safetensors")
            open(path, "wb").write(b"0" * 16)
            open(proj, "wb").write(b"1" * 16)
            runtime = Runtime(SimpleNamespace(attn="none"), None)
            backend = TeBackend(runtime, runtime.weights.registry)
            runtime.args = SimpleNamespace(
                model_recipes={"te": {"kind": "sdcpp", "path": path,
                                              "proj": proj}})
            self.assertTrue(backend.prepare())
            self.assertEqual(backend.config["kind"], "sdcpp")
            factories = {u.factory for u in backend.catalog.units.values()}
            self.assertIn("te-sdcpp-v1", factories)
            # 架子阶段：load 报 TE_SDCPP_NOT_READY，不 fallback comfy
            with self.assertRaises(OperationError) as ctx:
                backend.construct_cpu()
            self.assertEqual(ctx.exception.code, "TE_SDCPP_NOT_READY")


class SdcppGateTests(unittest.TestCase):
    def test_is_sdcpp_te(self):
        self.assertTrue(make_runtime(te_kind="sdcpp").is_sdcpp_te())
        self.assertFalse(make_runtime(te_kind="4b").is_sdcpp_te())
        self.assertFalse(make_runtime().is_sdcpp_te())

    def test_require_flash(self):
        make_runtime(te_kind="sdcpp", attn="flash").require_flash()
        make_runtime(te_kind="4b", attn="none").require_flash()
        with self.assertRaises(OperationError) as ctx:
            make_runtime(te_kind="sdcpp", attn="none").require_flash()
        self.assertEqual(ctx.exception.code, "ATTN_NOT_INSTALLED")

    def test_capabilities_mark_flash_missing(self):
        caps = make_runtime(te_kind="sdcpp", attn="none").capabilities()
        self.assertFalse(caps["dit_probe"]["ready"])
        self.assertIn("attention:flash", caps["dit_probe"]["missing"])
        caps = make_runtime(te_kind="sdcpp", attn="flash").capabilities()
        self.assertTrue(caps["dit_probe"]["ready"])
        caps = make_runtime(te_kind="4b", attn="none").capabilities()
        self.assertTrue(caps["dit_probe"]["ready"])

    def test_operation_admission_dit_probe(self):
        make_runtime(te_kind="sdcpp", attn="flash").operation_admission(
            "infer.dit_probe", {})
        with self.assertRaises(OperationError) as ctx:
            make_runtime(te_kind="sdcpp", attn="none").operation_admission(
                "infer.dit_probe", {})
        self.assertEqual(ctx.exception.code, "ATTN_NOT_INSTALLED")
        # 非 sdcpp 不受影响
        make_runtime(te_kind="4b", attn="none").operation_admission(
            "infer.dit_probe", {})

    def test_job_admission(self):
        from dit_svc.job_queue import Job
        job = Job({"prompt": "hi"}, kind="video")
        make_runtime(te_kind="sdcpp", attn="flash").job_admission(job)
        with self.assertRaises(OperationError) as ctx:
            make_runtime(te_kind="sdcpp", attn="none").job_admission(job)
        self.assertEqual(ctx.exception.code, "ATTN_NOT_INSTALLED")
        # vae_probe 不查 attention
        vae_job = Job({}, kind="vae_probe")
        make_runtime(te_kind="sdcpp", attn="none").job_admission(vae_job)

    def test_te_probe_no_flash_gate(self):
        # TE 探针不经 attention，sdcpp 下没装 flash 也能过 admission
        make_runtime(te_kind="sdcpp", attn="none").operation_admission(
            "infer.te_probe", {})


def main():
    suite = unittest.TestSuite([
        unittest.defaultTestLoader.loadTestsFromTestCase(SdcppKindTests),
        unittest.defaultTestLoader.loadTestsFromTestCase(SdcppConstructTests),
        unittest.defaultTestLoader.loadTestsFromTestCase(SdcppGateTests),
    ])
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    print("RESULT %s" % ("passed" if result.wasSuccessful() else "failed"))
    return 0 if result.wasSuccessful() else 1


if __name__ == "__main__":
    sys.exit(main())
