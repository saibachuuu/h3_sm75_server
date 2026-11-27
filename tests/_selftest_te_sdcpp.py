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
from dit_svc import te_sdcpp  # noqa: E402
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
        import torch
        from safetensors.torch import save_file
        from dit_svc import weights as W
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "te.safetensors")
            proj = os.path.join(tmp, "proj.safetensors")
            td = {"model.language_model.layers.%d.self_attn.q_proj.weight" % i:
                  torch.zeros(32, 2560, dtype=torch.int8) for i in range(36)}
            td["model.visual.patch_embed.weight"] = torch.zeros(8, 8)
            save_file(td, path)
            _synth_proj(proj)
            runtime = Runtime(SimpleNamespace(attn="none"), None)
            backend = TeBackend(runtime, runtime.weights.registry)
            runtime.args = SimpleNamespace(
                model_recipes={"te": {"kind": "sdcpp", "path": path,
                                              "proj": proj}})
            self.assertTrue(backend.prepare())
            self.assertEqual(backend.config["kind"], "sdcpp")
            factories = {u.factory for u in backend.catalog.units.values()}
            self.assertIn("te-sdcpp-v1", factories)
            # 头校验通过（arch 落盘），权重装载等 02b：报 NOT_READY，不 fallback comfy
            with self.assertRaises(OperationError) as ctx:
                backend.construct_cpu()
            self.assertEqual(ctx.exception.code, "TE_SDCPP_NOT_READY")
            self.assertEqual(backend.sdcpp_arch["hidden"], 2560)
            self.assertEqual(backend.sdcpp_arch["tap"], 3)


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


def _synth_te_header(n_layers=36, hidden=2560):
    tensors = {}
    for i in range(n_layers):
        tensors["model.language_model.layers.%d.self_attn.q_proj.weight" % i] = \
            {"shape": [4096, hidden], "dtype": "I8"}
    tensors["model.visual.patch_embed.weight"] = {"shape": [hidden, 3, 16, 16], "dtype": "F16"}
    return {"metadata": {}, "tensors": tensors}


def _synth_proj(path, d_in=8, d_out=4, with_mlp=True):
    import torch
    from safetensors.torch import save_file
    d = {
        "W": torch.randn(d_in, d_out, dtype=torch.float32),
        "mean_in": torch.randn(d_in, dtype=torch.float32),
        "std_in": torch.rand(d_in, dtype=torch.float32) + 0.5,
        "mean_out": torch.randn(d_out, dtype=torch.float32),
        "std_out": torch.rand(d_out, dtype=torch.float32) + 0.5,
        "sink_out": torch.randn(d_out, dtype=torch.float32),
    }
    if with_mlp:
        d["mlp.0.weight"] = torch.randn(16, d_in, dtype=torch.float16)
        d["mlp.0.bias"] = torch.randn(16, dtype=torch.float16)
        d["mlp.2.weight"] = torch.randn(d_out, 16, dtype=torch.float16)
        d["mlp.2.bias"] = torch.randn(d_out, dtype=torch.float16)
    save_file(d, path, metadata={"tap": "3"})
    return d


class SdcppHeaderTests(unittest.TestCase):
    def test_validate_te_arch_ok(self):
        info = te_sdcpp.validate_te_arch(_synth_te_header(), tap=24)
        self.assertEqual(info, {"hidden": 2560, "layers": 36, "tap": 24,
                                "has_visual": True, "num_tensors": 37})

    def test_validate_te_arch_rejects_shape(self):
        with self.assertRaises(OperationError) as ctx:
            te_sdcpp.validate_te_arch(_synth_te_header(hidden=2048))
        self.assertEqual(ctx.exception.code, "INCOMPATIBLE_TE")
        with self.assertRaises(OperationError) as ctx:
            te_sdcpp.validate_te_arch(_synth_te_header(), tap=36)
        self.assertEqual(ctx.exception.code, "INCOMPATIBLE_PROJECTION")

    def test_read_header_roundtrip(self):
        import tempfile, os
        with tempfile.TemporaryDirectory() as tmp:
            p = os.path.join(tmp, "tiny.safetensors")
            _synth_proj(p)
            header = te_sdcpp.read_safetensors_header(p)
            self.assertEqual(header["metadata"].get("tap"), "3")
            self.assertIn("W", header["tensors"])

    def test_load_celeb_projection_ok(self):
        import tempfile, os
        with tempfile.TemporaryDirectory() as tmp:
            p = os.path.join(tmp, "celeb.safetensors")
            _synth_proj(p)
            out = te_sdcpp.load_celeb_projection(p)
            self.assertEqual((out["d_in"], out["d_out"], out["tap"]), (8, 4, 3))
            self.assertEqual(out["metadata"].get("tap"), "3")

    def test_load_celeb_projection_missing_tap(self):
        import tempfile, os
        import torch
        from safetensors.torch import save_file
        with tempfile.TemporaryDirectory() as tmp:
            p = os.path.join(tmp, "notap.safetensors")
            save_file({"W": torch.zeros(8, 4)}, p)
            with self.assertRaises(OperationError) as ctx:
                te_sdcpp.load_celeb_projection(p)
            self.assertEqual(ctx.exception.code, "INVALID_PROJECTION_CONFIG")


class SdcppApplyTests(unittest.TestCase):
    def test_apply_w_only_matches_plugin_math(self):
        import torch
        import tempfile, os
        with tempfile.TemporaryDirectory() as tmp:
            p = os.path.join(tmp, "w.safetensors")
            _synth_proj(p, with_mlp=False)
            out = te_sdcpp.load_celeb_projection(p)
            proj = out["proj"]
            h = torch.randn(2, 5, 8)
            cond = te_sdcpp.apply_celeb_projection(h, proj)
            xn = (h.float() - proj["mean_in"]) / proj["std_in"]
            want = xn @ proj["W"]
            want = want * proj["std_out"] + proj["mean_out"]
            want[:, 0] = proj["sink_out"]
            self.assertTrue(torch.allclose(cond, want, atol=1e-5))
            self.assertEqual(list(cond.shape), [2, 5, 4])

    def test_apply_mlp_without_module_is_not_ready(self):
        import torch
        import tempfile, os
        with tempfile.TemporaryDirectory() as tmp:
            p = os.path.join(tmp, "m.safetensors")
            _synth_proj(p, with_mlp=True)
            proj = te_sdcpp.load_celeb_projection(p)["proj"]
            with self.assertRaises(OperationError) as ctx:
                te_sdcpp.apply_celeb_projection(torch.randn(1, 3, 8), proj)
            self.assertEqual(ctx.exception.code, "TE_SDCPP_NOT_READY")

    def test_apply_with_mlp_residual(self):
        import torch
        import torch.nn as nn
        import tempfile, os
        with tempfile.TemporaryDirectory() as tmp:
            p = os.path.join(tmp, "m2.safetensors")
            ref = _synth_proj(p, with_mlp=True)
            proj = te_sdcpp.load_celeb_projection(p)["proj"]
            mlp = nn.Sequential(nn.Linear(8, 16), nn.Linear(16, 4))
            with torch.no_grad():
                mlp[0].weight.copy_(ref["mlp.0.weight"].float())
                mlp[0].bias.copy_(ref["mlp.0.bias"].float())
                mlp[1].weight.copy_(ref["mlp.2.weight"].float())
                mlp[1].bias.copy_(ref["mlp.2.bias"].float())
            mlp = mlp.half()
            h = torch.randn(1, 3, 8)
            cond = te_sdcpp.apply_celeb_projection(h, proj, mlp)
            self.assertEqual(list(cond.shape), [1, 3, 4])
            self.assertTrue(torch.isfinite(cond).all())
            # sink 替换了第 0 token
            self.assertTrue(torch.allclose(
                cond[:, 0], proj["sink_out"].expand(1, 4), atol=1e-5))


def make_sdcpp_backend(tmp=None):
    """配好 sdcpp recipe 的 backend（tiny 文件，真 header 结构）。"""
    import os
    import tempfile
    import torch
    from safetensors.torch import save_file
    if tmp is None:
        tmp = tempfile.mkdtemp()
    path = os.path.join(tmp, "te.safetensors")
    proj = os.path.join(tmp, "proj.safetensors")
    if not os.path.isfile(path):
        td = {"model.language_model.layers.%d.self_attn.q_proj.weight" % i:
              torch.zeros(32, 2560, dtype=torch.int8) for i in range(36)}
        td["model.visual.patch_embed.weight"] = torch.zeros(8, 8)
        save_file(td, path)
    if not os.path.isfile(proj):
        _synth_proj(proj)
    runtime = Runtime(SimpleNamespace(attn="none"), None)
    backend = TeBackend(runtime, runtime.weights.registry)
    runtime.args = SimpleNamespace(
        model_recipes={"te": {"kind": "sdcpp", "path": path, "proj": proj}})
    assert backend.prepare()
    return backend


class SdcppStateTests(unittest.TestCase):
    def test_is_sdcpp(self):
        import tempfile
        with tempfile.TemporaryDirectory() as tmp:
            be = make_sdcpp_backend(tmp)
            self.assertTrue(be.is_sdcpp())
            self.assertTrue(be.require_sdcpp_binary.__self__ is be)

    def test_require_binary_missing(self):
        import tempfile
        with tempfile.TemporaryDirectory() as tmp:
            be = make_sdcpp_backend(tmp)
            with self.assertRaises(OperationError) as ctx:
                be.require_sdcpp_binary()
            self.assertEqual(ctx.exception.code, "TE_SDCPP_NOT_READY")

    def test_require_binary_present(self):
        import tempfile, os
        with tempfile.TemporaryDirectory() as tmp:
            be = make_sdcpp_backend(tmp)
            fake_bin = os.path.join(tmp, "sdcpp-te")
            open(fake_bin, "wb").write(b"x")
            be.config["options"] = {"sdcpp_bin": fake_bin}
            self.assertEqual(be.require_sdcpp_binary(), fake_bin)

    def test_inventory_absent_is_empty(self):
        import tempfile
        with tempfile.TemporaryDirectory() as tmp:
            be = make_sdcpp_backend(tmp)
            inv = be.inventory()
            self.assertEqual(inv["units"], {})
            self.assertEqual(inv["uninspectable"], [])

    def test_inventory_ram_reports_cpu(self):
        import tempfile
        with tempfile.TemporaryDirectory() as tmp:
            be = make_sdcpp_backend(tmp)
            be.sdcpp_state = {"te.model": "ram", "te.proj": "ram"}
            inv = be.inventory()
            self.assertEqual(inv["units"]["te.model"]["device"], "cpu")
            self.assertGreater(inv["units"]["te.model"]["cpu"], 0)
            self.assertEqual(inv["units"]["te.model"]["cuda"], 0)

    def test_move_needs_binary(self):
        import tempfile
        with tempfile.TemporaryDirectory() as tmp:
            be = make_sdcpp_backend(tmp)
            with self.assertRaises(OperationError) as ctx:
                be.move_to("cuda:0")
            self.assertEqual(ctx.exception.code, "TE_SDCPP_NOT_READY")

    def test_release_clears_state(self):
        import tempfile
        import torch
        with tempfile.TemporaryDirectory() as tmp:
            be = make_sdcpp_backend(tmp)
            be.sdcpp_state = {"te.model": "ram", "te.proj": "ram"}
            be.sdcpp_proj = {"dummy": torch.zeros(1)}
            refs = be.release()
            self.assertEqual(refs, [])
            self.assertEqual(be.sdcpp_state["te.model"], "absent")
            self.assertIsNone(be.sdcpp_proj)

    def test_drop_caches_noop(self):
        import tempfile
        with tempfile.TemporaryDirectory() as tmp:
            be = make_sdcpp_backend(tmp)
            be.drop_caches()  # 不抛

    def test_encode_guards_binary(self):
        import tempfile
        with tempfile.TemporaryDirectory() as tmp:
            be = make_sdcpp_backend(tmp)
            with self.assertRaises(OperationError) as ctx:
                be._encode_tokens_impl("hi", [], "ref2va")
            self.assertEqual(ctx.exception.code, "TE_SDCPP_NOT_READY")


def main():
    suite = unittest.TestSuite([
        unittest.defaultTestLoader.loadTestsFromTestCase(SdcppKindTests),
        unittest.defaultTestLoader.loadTestsFromTestCase(SdcppConstructTests),
        unittest.defaultTestLoader.loadTestsFromTestCase(SdcppGateTests),
        unittest.defaultTestLoader.loadTestsFromTestCase(SdcppHeaderTests),
        unittest.defaultTestLoader.loadTestsFromTestCase(SdcppApplyTests),
        unittest.defaultTestLoader.loadTestsFromTestCase(SdcppStateTests),
    ])
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    print("RESULT %s" % ("passed" if result.wasSuccessful() else "failed"))
    return 0 if result.wasSuccessful() else 1


if __name__ == "__main__":
    sys.exit(main())
