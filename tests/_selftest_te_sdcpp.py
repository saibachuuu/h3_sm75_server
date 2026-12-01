"""sdcpp TE 的显式驻留、投影与原有门槛；仅用 CPU 和合成权重。"""
import base64
from contextlib import ExitStack
from dataclasses import replace
import io
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch
import weakref

from PIL import Image
import torch
from safetensors import safe_open
from safetensors.torch import save_file

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from dit_svc import api_validation as AV  # noqa: E402
from dit_svc import weights as W  # noqa: E402
from dit_svc.artifacts import ArtifactStore  # noqa: E402
from dit_svc.operations import OperationError  # noqa: E402
from dit_svc.runtime import Runtime  # noqa: E402
from dit_svc import te_sdcpp  # noqa: E402
from dit_svc.te_manager import TeBackend, VALID_KINDS  # noqa: E402
from dit_svc.te_sdcpp_residency import SdcppResidency  # noqa: E402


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
    def test_omitting_kind_keeps_comfy_projection_recipe(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "te.safetensors"
            path.write_bytes(b"catalog fixture")
            runtime = Runtime(SimpleNamespace(model_recipes={"te": {
                "path": str(path), "proj": "celeb-mlp.safetensors",
            }}), None)
            self.assertTrue(runtime.weights.prepare()["te"])
            self.assertEqual(runtime.weights.model_summary("te")["recipe"]["kind"], "4b")
            self.assertEqual(runtime.te.catalog.units["te.model"].factory, "te-comfy-v1")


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


def _write_full_width_projection(path, d_in=2560, d_out=5120, tap=3):
    # A narrow residual MLP exercises the actual widths without a 50 MiB W.
    w0 = torch.zeros(2, d_in, dtype=torch.float16)
    w0[0, 0] = 1
    w2 = torch.zeros(d_out, 2, dtype=torch.float16)
    w2[-1, 0] = 2
    save_file({
        "mean_in": torch.zeros(d_in), "std_in": torch.ones(d_in),
        "mean_out": torch.ones(d_out), "std_out": torch.full((d_out,), 0.5),
        "sink_out": torch.full((d_out,), -2.0),
        "mlp.0.weight": w0, "mlp.0.bias": torch.zeros(2, dtype=torch.float16),
        "mlp.2.weight": w2, "mlp.2.bias": torch.zeros(d_out, dtype=torch.float16),
    }, str(path), metadata={} if tap is None else {"tap": str(tap)})


def _synth_proj(path, d_in=8, d_out=4, with_mlp=True):
    rng = torch.Generator().manual_seed(28)
    d = {
        "W": torch.randn(d_in, d_out, generator=rng),
        "mean_in": torch.randn(d_in, generator=rng),
        "std_in": torch.rand(d_in, generator=rng) + 0.5,
        "mean_out": torch.randn(d_out, generator=rng),
        "std_out": torch.rand(d_out, generator=rng) + 0.5,
        "sink_out": torch.randn(d_out, generator=rng),
    }
    if with_mlp:
        d["mlp.0.weight"] = torch.randn(16, d_in, dtype=torch.float16, generator=rng)
        d["mlp.0.bias"] = torch.randn(16, dtype=torch.float16, generator=rng)
        d["mlp.2.weight"] = torch.randn(d_out, 16, dtype=torch.float16, generator=rng)
        d["mlp.2.bias"] = torch.randn(d_out, dtype=torch.float16, generator=rng)
    save_file(d, path, metadata={"tap": "3"})
    return d


class SdcppHeaderTests(unittest.TestCase):
    def test_recipe_rejects_incompatible_projection_header(self):
        with TemporaryDirectory() as tmp:
            proj = Path(tmp) / "proj.safetensors"
            for kwargs, code in (
                ({"tap": None}, "INVALID_PROJECTION_CONFIG"),
                ({"tap": 36}, "INCOMPATIBLE_PROJECTION"),
                ({"d_in": 2048}, "INCOMPATIBLE_PROJECTION"),
                ({"d_out": 1024}, "INCOMPATIBLE_PROJECTION"),
            ):
                with self.subTest(kwargs=kwargs):
                    _write_full_width_projection(proj, **kwargs)
                    with self.assertRaises(OperationError) as ctx:
                        te_sdcpp.validate_recipe_files({"proj": str(proj)})
                    self.assertEqual(ctx.exception.code, code)
                    self.assertEqual(ctx.exception.http_status, 422)

    def test_projection_tap_and_dimensions_load_from_file(self):
        with TemporaryDirectory() as tmp:
            path = str(Path(tmp) / "celeb.safetensors")
            _synth_proj(path)
            projection = te_sdcpp.load_celeb_projection(path)
            self.assertEqual((projection["d_in"], projection["d_out"], projection["tap"]),
                             (8, 4, 3))


class SdcppApplyTests(unittest.TestCase):
    def test_apply_w_only_matches_plugin_math(self):
        with TemporaryDirectory() as tmp:
            path = str(Path(tmp) / "w.safetensors")
            ref = _synth_proj(path, with_mlp=False)
            proj = te_sdcpp.load_celeb_projection(path)["proj"]
            h = torch.linspace(-1, 1, 80).reshape(2, 5, 8)
            cond = te_sdcpp.apply_celeb_projection(h, proj)
            xn = (h - ref["mean_in"]) / ref["std_in"]
            want = (xn @ ref["W"]) * ref["std_out"] + ref["mean_out"]
            want[:, 0] = ref["sink_out"]
            torch.testing.assert_close(cond, want)

    def test_apply_with_mlp_residual(self):
        import torch.nn as nn
        with TemporaryDirectory() as tmp:
            path = str(Path(tmp) / "m2.safetensors")
            ref = _synth_proj(path)
            proj = te_sdcpp.load_celeb_projection(path)["proj"]
            mlp = te_sdcpp.build_celeb_residual(proj, "cpu")
            h = torch.linspace(-1, 1, 24).reshape(1, 3, 8)
            cond = te_sdcpp.apply_celeb_projection(h, proj, mlp)
            xn = (h - ref["mean_in"]) / ref["std_in"]
            first = nn.functional.linear(xn.half(), ref["mlp.0.weight"], ref["mlp.0.bias"])
            residual = nn.functional.linear(nn.functional.gelu(first),
                                            ref["mlp.2.weight"], ref["mlp.2.bias"])
            want = ((xn @ ref["W"]) + residual.float()) * ref["std_out"] + ref["mean_out"]
            want[:, 0] = ref["sink_out"]
            torch.testing.assert_close(cond, want)


class FakeSdcppSession:
    CUDA_BYTES = 1234567

    def __init__(self, config, tap, trace):
        self.trace = trace
        self.resident = False
        self.allocation_id = 0
        trace.calls.append(("open", config["options"]["sdcpp_library"], tap))
        trace.session = weakref.ref(self)

    def set_cuda(self, resident):
        self.trace.calls.append(("set_cuda", resident))
        if resident and self.trace.move_oom:
            raise OperationError("CUDA_OOM", "native allocation OOM", 409, True)
        if resident and not self.resident:
            self.allocation_id += 1
        self.resident = resident

    def inspect(self):
        return (self.CUDA_BYTES, self.allocation_id) if self.resident else (0, 0)

    def encode(self, prompt, refs):
        if not self.resident:
            raise AssertionError("encode reached native TE before ram2vram")
        self.trace.calls.append(("encode", prompt))
        self.trace.refs = refs
        if self.trace.encode_oom:
            raise OperationError("CUDA_OOM", "native workspace OOM", 409, True)
        if self.trace.replace_allocation:
            self.allocation_id += 1
        hidden = torch.zeros(1, 3, 2560)
        hidden[0, 1:, 0] = torch.tensor([2.0, -1.0])
        return hidden, torch.tensor([[1, 2, 1]], dtype=torch.int32), 0.125

    def close(self):
        if self.resident:
            raise AssertionError("purge closed a CUDA-resident TE")
        self.trace.calls.append(("close",))


class SdcppStateTests(unittest.TestCase):
    UNITS = {"te.model", "te.proj"}

    def setUp(self):
        contexts = ExitStack()
        self.addCleanup(contexts.close)
        self._enter_context = contexts.enter_context
        tmp = Path(self._enter_context(TemporaryDirectory()))
        model, proj = tmp / "te.safetensors", tmp / "proj.safetensors"
        # The native session owns model-header validation; nothing here reads a GGUF.
        model.write_bytes(b"native catalog fixture")
        _write_full_width_projection(proj)
        self.library = str(tmp / "missing-sdcpp-te-runtime.dll")
        self.runtime = Runtime(SimpleNamespace(attn="none", model_recipes={"te": {
            "kind": "sdcpp", "path": str(model), "proj": str(proj),
            "options": {"sdcpp_library": self.library},
        }}), None)
        self.runtime.env_ready = True
        self.runtime.artifacts = ArtifactStore(tmp, disk_reserve_bytes=0)
        self.trace = SimpleNamespace(calls=[], move_oom=False, encode_oom=False,
                                     replace_allocation=False)
        self.projection_loads = []
        self.assertTrue(self.runtime.weights.prepare()["te"])

    def use_fake_native(self):
        def open_fake(config, tap):
            return FakeSdcppSession(config, tap, self.trace)

        unrestricted_import = __import__

        def no_comfy(name, *args, **kwargs):
            if name.partition(".")[0] in {"comfy", "clipproj", "comfyui_gguf"}:
                raise AssertionError(f"sdcpp TE imported {name}")
            return unrestricted_import(name, *args, **kwargs)

        self._enter_context(patch.object(te_sdcpp, "SdcppSession", new=open_fake))
        self._enter_context(patch("builtins.__import__", new=no_comfy))
        prepare = te_sdcpp.prepare_celeb_projection

        def prepare_cpu(path, tap, device):
            self.projection_loads.append((tap, str(device)))
            return prepare(path, tap, "cpu")

        def projection_inventory(projection):
            inv = W.storage_inventory(projection)
            return replace(inv, total_cpu=0, total_cuda=inv.total_cpu)

        self._enter_context(patch.object(te_sdcpp, "prepare_celeb_projection", new=prepare_cpu))
        self._enter_context(patch.object(SdcppResidency, "_projection_inventory",
                                         new=staticmethod(projection_inventory)))

    def action(self, name, request=None):
        return self.runtime.run_weights_action("te", name, request or {"mode": "all"})

    def assert_group_state(self, expected):
        summary = self.runtime.weights_snapshot()["models"]["te"]
        self.assertEqual(summary["state"], expected)
        self.assertEqual({unit["id"]: unit["state"] for unit in summary["units"]},
                         dict.fromkeys(self.UNITS, expected))
        return summary

    def encode_request(self):
        image = Image.new("RGB", (64, 32), (17, 133, 241))
        image.paste((210, 20, 80), (32, 0, 64, 32))
        data = io.BytesIO()
        image.save(data, format="PNG")
        return AV.validate_encode_request({
            "prompt": "枫叶 by the river", "mode": "ref2va",
            "width": 256, "height": 256, "ref_image_size": "match",
            "image_b64s": [base64.b64encode(data.getvalue()).decode("ascii")],
        })

    def test_whole_group_lifecycle_keeps_native_bytes_and_encode_digest(self):
        self.use_fake_native()
        self.assert_group_state("absent")
        with self.assertRaises(W.TransitionError) as ctx:
            self.action("ram2vram")
        self.assertEqual(set(ctx.exception.details["not_ready"]), self.UNITS)
        request = self.encode_request()
        with self.assertRaises(OperationError) as ctx:
            self.runtime.run_infer_encode(request)
        self.assertEqual(ctx.exception.code, "MISSING_UNITS")
        self.assertEqual(set(ctx.exception.details["missing"]), self.UNITS)
        self.assertEqual(self.trace.calls, [])

        # A RAM catalog must not load projection weights or allocate native CUDA storage.
        catalog = self.action("disk2ram")
        self.assertEqual(set(catalog["completed"]), self.UNITS)
        ram = self.assert_group_state("ram")
        self.assertEqual((ram["bytes_cpu"], ram["bytes_cuda"]), (0, 0))
        self.assertEqual(self.runtime.te.catalog.units["te.model"].factory, "te-sdcpp-v1")
        self.assertEqual(self.trace.calls, [("open", self.library, 3)])
        self.assertEqual(self.projection_loads, [])
        with self.assertRaises(OperationError) as ctx:
            self.runtime.run_infer_encode(request)
        self.assertEqual(ctx.exception.code, "MISSING_UNITS")
        self.assertEqual(ctx.exception.http_status, 409)
        self.assertEqual(self.trace.calls, [("open", self.library, 3)])
        self.assertFalse(self.runtime.capabilities()["encode"]["ready"])

        moved = self.action("ram2vram")
        vram = self.assert_group_state("vram")
        self.assertTrue(self.runtime.capabilities()["encode"]["ready"])
        te_model = next(unit for unit in vram["units"] if unit["id"] == "te.model")
        self.assertEqual(te_model["resident_bytes_cuda"], FakeSdcppSession.CUDA_BYTES)
        self.assertNotEqual(te_model["resident_bytes_cuda"], te_model["expected_bytes"])
        self.assertGreater(vram["bytes_cuda"], FakeSdcppSession.CUDA_BYTES)
        self.assertEqual(moved["audit"]["cuda_bytes"], vram["bytes_cuda"])

        self.runtime.operation_admission("infer.encode", request)
        first = self.runtime.run_infer_encode(request)
        second = self.runtime.run_infer_encode(request)
        self.assertTrue(first["stats"]["residence"]["unchanged"])
        self.assertEqual(first["stats"]["residence"]["storage_sha256"],
                         second["stats"]["residence"]["storage_sha256"])
        self.assertTrue(moved["audit"]["storage_digest"])
        self.assertEqual(moved["audit"]["storage_digest"], first["audit"]["storage_digest"])
        self.assertEqual(first["audit"]["storage_digest"], second["audit"]["storage_digest"])
        self.assertEqual(second["audit"]["cuda_bytes"], vram["bytes_cuda"])
        self.assertEqual(self.projection_loads, [(3, "cuda:0")])
        self.assertEqual(self.trace.calls, [("open", self.library, 3), ("set_cuda", True),
                                           ("encode", request["prompt"]),
                                           ("encode", request["prompt"])])
        image, = self.trace.refs
        self.assertEqual(tuple(image["data"].shape), (1, 32, 64, 3))
        torch.testing.assert_close(image["data"][0, 0, 0],
                                   torch.tensor([17, 133, 241]) / 255)
        torch.testing.assert_close(image["data"][0, 0, -1],
                                   torch.tensor([210, 20, 80]) / 255)

        artifact = first["artifact"]
        self.assertEqual(artifact["format"], "h3.cond.v1")
        self.assertEqual(first["stats"]["cond_shape"], [1, 3, 5120])
        with safe_open(self.runtime.artifacts.resolve(artifact["filename"]),
                       framework="pt", device="cpu") as encoded:
            self.assertEqual(set(encoded.keys()), {"cond", "minimax_token_tags"})
            self.assertEqual(encoded.metadata()["te_kind"], "sdcpp")
            torch.testing.assert_close(encoded.get_tensor("minimax_token_tags"),
                                       torch.tensor([1, 2, 1], dtype=torch.int64))
            cond = encoded.get_tensor("cond")
            self.assertEqual(tuple(cond.shape), (1, 3, 5120))
            torch.testing.assert_close(cond[0, 0], torch.full((5120,), -2.0))
            torch.testing.assert_close(cond[0, 1:, :-1], torch.ones(2, 5119))
            activation = torch.nn.functional.gelu(torch.tensor([2.0, -1.0], dtype=torch.float16))
            torch.testing.assert_close(cond[0, 1:, -1], 1.0 + activation.float())

        with self.assertRaises(W.TransitionError) as ctx:
            self.action("purgefromram")
        self.assertEqual(set(ctx.exception.details["cuda_hold"]), self.UNITS)
        error = OperationError.from_exception(ctx.exception)
        self.assertEqual((error.code, error.http_status), ("ILLEGAL_TRANSITION", 409))
        self.assert_group_state("vram")

        offload = self.action("vram2ram")
        self.assertEqual(set(offload["completed"]), self.UNITS)
        self.assertEqual(offload["audit"]["cuda_bytes"], 0)
        ram = self.assert_group_state("ram")
        self.assertEqual((ram["bytes_cpu"], ram["bytes_cuda"]), (0, 0))
        with self.assertRaises(OperationError) as ctx:
            self.runtime.run_infer_encode(request)
        self.assertEqual(ctx.exception.code, "MISSING_UNITS")
        self.assertEqual(self.trace.calls[-1], ("set_cuda", False))

        purge = self.action("purgefromram")
        self.assertEqual(set(purge["completed"]), self.UNITS)
        self.assertEqual(purge["proof"]["weakrefs_alive"], [])
        self.assert_group_state("absent")
        self.assertEqual(self.trace.calls[-1], ("close",))
        self.assertIsNone(self.trace.session())

    def test_partial_selection_never_touches_either_unit(self):
        self.use_fake_native()
        for action in ("disk2ram", "ram2vram", "vram2ram", "purgefromram"):
            for unit in self.UNITS:
                with self.subTest(action=action, unit=unit):
                    with self.assertRaises(OperationError) as ctx:
                        self.action(action, {"mode": "units", "units": [unit]})
                    self.assertEqual(ctx.exception.code, "SHARED_UNIT_REQUIRED")
                    self.assertEqual(ctx.exception.http_status, 409)
                    self.assertEqual(set(ctx.exception.details["missing"]), self.UNITS - {unit})
        self.assertEqual(self.trace.calls, [])
        self.assert_group_state("absent")

    def test_missing_runtime_library_is_reported_by_disk2ram(self):
        with self.assertRaises(OperationError) as ctx:
            self.action("disk2ram")
        self.assertEqual(ctx.exception.code, "TE_SDCPP_NOT_READY")
        self.assertEqual(ctx.exception.http_status, 503)
        self.assertEqual(ctx.exception.details["library"], self.library)
        summary = self.runtime.weights_snapshot()["models"]["te"]
        self.assertNotIn(summary["state"], ("ram", "vram"))
        self.assertEqual(summary["bytes_cuda"], 0)

    def test_purge_rejects_a_live_session_reference(self):
        self.use_fake_native()
        self.action("disk2ram")
        retained = self.trace.session()
        with self.assertRaises(OperationError) as ctx:
            self.action("purgefromram")
        self.assertEqual(ctx.exception.code, "PURGE_INCOMPLETE")
        self.assertTrue(ctx.exception.details["proof"]["weakrefs_alive"])
        self.assertIs(self.trace.session(), retained)
        self.assertEqual(self.trace.calls[-1], ("close",))
        self.assert_group_state("error")

    def test_native_move_oom_keeps_both_units_in_ram_until_explicit_retry(self):
        self.use_fake_native()
        self.action("disk2ram")
        self.trace.move_oom = True
        with self.assertRaises(OperationError) as ctx:
            self.action("ram2vram")
        self.assertEqual((ctx.exception.code, ctx.exception.http_status), ("CUDA_OOM", 409))
        self.assertTrue(ctx.exception.retryable)
        self.assertEqual(ctx.exception.details["actual"]["state"], "ram")
        self.assertEqual(self.assert_group_state("ram")["bytes_cuda"], 0)
        self.assertEqual(self.trace.calls, [("open", self.library, 3), ("set_cuda", True)])

        self.trace.move_oom = False
        self.action("ram2vram")
        self.assert_group_state("vram")
        self.assertEqual(self.trace.calls[1:], [("set_cuda", True), ("set_cuda", True)])

    def test_native_encode_oom_does_not_retry_evict_or_publish(self):
        self.use_fake_native()
        self.action("disk2ram")
        moved = self.action("ram2vram")
        self.trace.encode_oom = True
        request = self.encode_request()
        with self.assertRaises(OperationError) as ctx:
            self.runtime.run_infer_encode(request)
        self.assertEqual(ctx.exception.code, "CUDA_OOM")
        self.assertEqual(ctx.exception.http_status, 409)
        self.assertTrue(ctx.exception.retryable)
        self.assertEqual(self.assert_group_state("vram")["bytes_cuda"], moved["audit"]["cuda_bytes"])
        self.assertEqual(self.trace.calls[1:], [("set_cuda", True), ("encode", request["prompt"])])
        self.assertEqual(self.runtime.artifacts.list(), [])

    def test_same_size_allocation_replacement_is_detected_before_publish(self):
        self.use_fake_native()
        self.action("disk2ram")
        self.action("ram2vram")
        self.trace.replace_allocation = True
        with self.assertRaises(OperationError) as ctx:
            self.runtime.run_infer_encode(self.encode_request())
        self.assertEqual(ctx.exception.code, "WEIGHT_MUTATED")
        self.assertFalse(self.runtime.device_healthy)
        self.assertEqual(self.runtime.artifacts.list(), [])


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
