"""TE 整组权重与 resident encode：Comfy 或 sdcpp，显式搬运，不自动换入。

te.model 与 te.proj 必须一起选择。Comfy CPU 构造权重；sdcpp 只构造
catalog，模型与投影的 CUDA 计算权重都在 ram2vram 准备。编码不分配
或移动权重，执行结束后审计驻留与存储归属。

本模块不 import torch/Comfy：只有真正执行动作时才惰性导入。
"""
import contextlib
import base64
import os
import sys
import time

from dit_svc import weights as W
from dit_svc.group_weights import GroupBackend, suggestions
from dit_svc.operations import OperationError
from dit_svc import te_sdcpp
from dit_svc.te_sdcpp_residency import SdcppResidency

MODEL_ID = "te"
UNIT_MODEL = "te.model"
UNIT_PROJ = "te.proj"
ADAPTER_VERSION = "te-comfy-v0"
VALID_KINDS = ("4b", "gguf", "checkpoint", "sdcpp")


class TeBackend(GroupBackend):
    MODEL_ID = MODEL_ID
    ADAPTER_VERSION = ADAPTER_VERSION
    VALID_KINDS = VALID_KINDS
    PRIMARY_UNIT = UNIT_MODEL

    def __init__(self, runtime, registry):
        super().__init__(runtime, registry)
        self._clip = None
        self._projected = False
        self.encoded = 0
        self._sdcpp_residence = SdcppResidency(runtime)
        self.sdcpp_tap = None
        self.sdcpp_proj = None

    def is_sdcpp(self):
        return bool(self.config) and self.config.get("kind") == "sdcpp"

    # ---------------------------------------------------------- 兼容属性
    @property
    def pc(self):
        return self.obj

    @pc.setter
    def pc(self, value):
        self.obj = value

    def extra_state(self):
        return {
            "kind": (self.config or {}).get("kind"),
            "path": (self.config or {}).get("path"),
            "proj": (self.config or {}).get("proj"),
            "mmproj": (self.config or {}).get("mmproj"),
            "encoded": self.encoded,
        }

    # ---------------------------------------------------------- catalog
    def default_kind(self, cfg):
        path = (cfg.get("path") or "").lower()
        if cfg.get("mmproj") and path.endswith(".gguf"):
            return "gguf"
        if cfg.get("proj"):
            return "4b"
        if path.endswith(".gguf"):
            return "gguf"
        return "checkpoint"

    def validate_config(self, cfg):
        if cfg["kind"] == "gguf" and not cfg["path"].lower().endswith(".gguf"):
            raise ValueError("te.kind=gguf 需要 .gguf 主权重")
        if cfg["kind"] == "sdcpp":
            lower = cfg["path"].lower()
            if not (lower.endswith(".gguf") or lower.endswith(".safetensors")):
                raise ValueError("te.kind=sdcpp 需要 .gguf 或 .safetensors 主权重（GGUF/convrot 都吃）")
            if not cfg.get("proj"):
                raise ValueError("te.kind=sdcpp 需要 proj（celeb-mlp 投影文件）")
        return cfg

    def build_units(self, cfg):
        factory = "te-sdcpp-v1" if cfg.get("kind") == "sdcpp" else "te-comfy-v1"
        units = [W.UnitInfo(
            id=UNIT_MODEL, checkpoint_keys=(),
            expected_bytes=os.path.getsize(cfg["path"]),
            groups=(MODEL_ID,), factory=factory,
            capabilities={"encode": True, "text_only": False})]
        if cfg.get("proj"):
            proj_path = cfg["proj"]
            expected = (os.path.getsize(proj_path)
                        if os.path.isabs(proj_path) else 0)
            units.append(W.UnitInfo(
                id=UNIT_PROJ, checkpoint_keys=(),
                expected_bytes=expected, groups=(MODEL_ID,),
                factory="clipproj-v1", capabilities={"encode": True}))
        return units

    def _require_group(self, units):
        configured = (self.catalog.unit_ids() if self.catalog else [])
        if UNIT_MODEL in units and UNIT_PROJ in configured \
                and UNIT_PROJ not in units:
            raise OperationError(
                "SHARED_UNIT_REQUIRED",
                "te.proj 是 te.model 的构造依赖，必须一起选择", 409, False,
                {"missing": [UNIT_PROJ],
                 "hint": "用 mode=all，或 units=[\"te.model\",\"te.proj\"]"})
        if UNIT_PROJ in units and UNIT_MODEL not in units:
            raise OperationError(
                "SHARED_UNIT_REQUIRED",
                "te.proj 不能脱离 te.model 单独装载", 409, False,
                {"missing": [UNIT_MODEL]})

    def run_action(self, action, request, operation=None):
        if action == "vram2ram":
            with self._lock:
                units = self.unit_ids(request)
                self._require_group(units)
                if any(self.registry.unit_record(MODEL_ID, uid)["state"]
                       in ("mixed", "error") for uid in units):
                    # Explicit whole-TE recovery only; never repair during inference.
                    if request.get("dry_run"):
                        return self._dry_run(action, units)
                    return self._vram2ram(units, operation)
        return super().run_action(action, request, operation)

    # ---------------------------------------------------------- 构造/搬运
    def construct_cpu(self, operation=None):
        kind = self.config["kind"]
        if kind == "sdcpp":
            tap = te_sdcpp.validate_recipe_files(self.config)
            session = te_sdcpp.SdcppSession(self.config, tap)
            try:
                if session.inspect() != (0, 0):
                    raise OperationError("INTERNAL_STATE", "sdcpp catalog 持有 CUDA 权重",
                                         500, False)
            except BaseException:
                session.close()
                raise
            self.sdcpp_tap = tap
            self.obj = session
            return

        import torch

        if kind == "gguf":
            clip = self._load_gguf_clip(torch)
        else:
            clip = self._load_checkpoint_clip(torch)
        pc = clip
        self._projected = False
        if self.config.get("proj"):
            pc = self._wrap_projected(clip)
            self._projected = True
        self._clip = clip
        self.obj = pc
        self._clip_model().eval().requires_grad_(False)

    def _clip_model(self):
        return self.obj.patcher.model if self.obj is not None else None

    def move_to(self, device):
        if self.is_sdcpp():
            self._sdcpp_residence.move(self, device)
            return
        if self.obj is None:
            raise RuntimeError("TE 未加载")
        self.runtime.te_residence.move(self, device)

    def drop_caches(self):
        if self.is_sdcpp():
            return  # Native offload already drops its separate projection.
        if self._projected and self.obj is not None:
            self.obj.clear_projection()

    def _disk2ram(self, units, operation=None):
        try:
            return super()._disk2ram(units, operation)
        except Exception:
            if self.is_sdcpp() and self.obj is None:
                # A failed catalog open publishes no resources and may be retried.
                with self.registry.locked():
                    for unit in units:
                        self.registry.set_unit_absent(MODEL_ID, unit)
            raise

    def _ram2vram(self, units, operation=None):
        try:
            return super()._ram2vram(units, operation)
        except OperationError as exc:
            native_error = self._native_move_error(exc)
            error = native_error or exc
            # An atomic projection-cache failure can leave a valid GPU TE + CPU
            # projection. Report that partial state and allow explicit retry/offload.
            try:
                self._refresh()
                error.details = dict(error.details or {})
                error.details["actual"] = self._safe_state()
            except Exception:
                pass  # mixed/uninspectable weights remain error, not ghost resident
            if native_error is not None:
                raise native_error from None
            raise

    def _native_move_error(self, exc):
        if (self.is_sdcpp() and exc.code == "MOVE_FAILED"
                and isinstance(exc.__cause__, OperationError)):
            return exc.__cause__
        return None

    def _vram2ram(self, units, operation=None):
        try:
            return super()._vram2ram(units, operation)
        except OperationError as exc:
            native_error = self._native_move_error(exc)
            if native_error is not None:
                native_error.details = {**(native_error.details or {}), "actual": self._safe_state()}
                raise native_error from None
            raise

    def release(self):
        if self.is_sdcpp():
            if self.obj is None:
                return []
            refs = [self._release_ref(self.obj)]
            if self.sdcpp_proj is not None or self.obj.inspect() != (0, 0):
                raise OperationError("TRANSITION_CONFLICT", "sdcpp TE 仍在 CUDA，先 vram2ram",
                                     409, False)
            self.obj.close()
            self.obj = None
            self.sdcpp_tap = None
            return refs
        self.runtime.te_residence.unregister()
        refs = []
        model = self._clip_model()
        if model is not None:
            refs.append(self._release_ref(model))
        if self.obj is not None:
            refs.append(self._release_ref(self.obj))
            if self._projected:
                refs.extend(self._release_ref(tensor) for _, tensor in
                            W._walk_tensors(self.obj.projection_cpu))
        self.drop_caches()
        if self._projected and self.obj is not None:
            self.obj.__dict__.update(_proj_cpu={}, _proj={})
        self.obj = None
        self._clip = None
        self._projected = False
        return refs

    def inventory(self):
        if self.is_sdcpp():
            with self._lock:
                return self._sdcpp_residence.inventory(self)
        out = {"units": {}, "uninspectable": [], "storage_digest": []}
        model = self._clip_model()
        if model is None:
            return out
        inv = W.storage_inventory(model, owner=UNIT_MODEL)
        out["units"][UNIT_MODEL] = {
            "device": self.dominant_device(model),
            "cpu": inv.total_cpu, "cuda": inv.total_cuda}
        out["uninspectable"] += list(inv.uninspectable)
        digest = [entry["storage_id"] for entry in inv.entries]
        if self._projected:
            proj = self.obj.projection_cpu
            gpu = self.obj.__dict__.get("_gpu") or {}
            inv_proj = W.storage_inventory(proj, owner=UNIT_PROJ)
            inv_gpu = W.storage_inventory(
                {"cache": gpu, "sink_out": self.obj.__dict__["_proj"].get("sink_out")},
                owner=UNIT_PROJ + ".gpu")
            out["units"][UNIT_PROJ] = {
                "device": "cuda:0" if inv_gpu.total_cuda > 0 else "cpu",
                "cpu": inv_proj.total_cpu, "cuda": inv_gpu.total_cuda}
            out["uninspectable"] += (list(inv_proj.uninspectable)
                                     + list(inv_gpu.uninspectable))
            digest += [e["storage_id"] for e in inv_proj.entries]
            digest += [e["storage_id"] for e in inv_gpu.entries]
        elif self.catalog is not None and UNIT_PROJ in self.catalog.units:
            out["units"][UNIT_PROJ] = {"device": "cpu", "cpu": 0, "cuda": 0}
        out["storage_digest"] = digest
        return out

    def _cuda_bytes(self, torch):
        native = self.obj.inspect()[0] if self.is_sdcpp() and self.obj is not None else 0
        return super()._cuda_bytes(torch) + native

    def _load_checkpoint_clip(self, torch):
        import comfy.sd
        path = self.config["path"]
        print("[te] load_clip: %s" % os.path.basename(path), flush=True)
        return comfy.sd.load_clip(
            ckpt_paths=[path], embedding_directory=[],
            clip_type=comfy.sd.CLIPType.MINIMAX, disable_dynamic=True,
            model_options={
                "initial_device": torch.device("cpu"),
                "load_device": torch.device("cuda:0"),
                "offload_device": torch.device("cpu"),
            })

    def _load_gguf_clip(self, torch):
        import importlib
        import types
        import comfy.sd

        path = self.config["path"]
        mmproj = self.config.get("mmproj")
        root = self._comfy_root()
        pkg_dir = os.path.join(root, "custom_nodes", "ComfyUI-GGUF")
        if not os.path.isdir(pkg_dir):
            raise FileNotFoundError("找不到 ComfyUI-GGUF: %s" % pkg_dir)
        if "comfyui_gguf" not in sys.modules:
            pkg = types.ModuleType("comfyui_gguf")
            pkg.__path__ = [pkg_dir]
            sys.modules["comfyui_gguf"] = pkg
        loader = importlib.import_module("comfyui_gguf.loader")
        ops = importlib.import_module("comfyui_gguf.ops")
        print("[te] 读 GGUF: %s" % os.path.basename(path), flush=True)
        state = loader.gguf_clip_loader(path)
        has_vis = any(k.startswith(("visual.", "model.visual.")) for k in state)
        if not has_vis and mmproj and os.path.isfile(mmproj):
            print("[te] 追加 mmproj: %s" % os.path.basename(mmproj), flush=True)
            state.update(loader.gguf_qwen3vl_mmproj_loader(mmproj))
            has_vis = any(k.startswith(("visual.", "model.visual.")) for k in state)
        print("[te] GGUF 张量 %d 个，视觉塔=%s" % (len(state), has_vis), flush=True)
        renamed = 0
        for key in [k for k in list(state) if k.startswith("model.visual.")]:
            state[key[len("model."):]] = state.pop(key)
            renamed += 1
        if renamed:
            print("[te] 视觉键 model.visual.* -> visual.*: %d" % renamed,
                  flush=True)
        clip = comfy.sd.load_text_encoder_state_dicts(
            clip_type=comfy.sd.CLIPType.MINIMAX, state_dicts=[state],
            model_options={
                "custom_operations": ops.GGMLOps,
                "initial_device": torch.device("cpu"),
                "load_device": torch.device("cuda:0"),
                "offload_device": torch.device("cpu"),
            }, embedding_directory=[], disable_dynamic=True)
        state.clear()
        return clip

    def _wrap_projected(self, clip):
        root = self._comfy_root()
        custom = os.path.join(root, "custom_nodes")
        if custom not in sys.path:
            sys.path.insert(0, custom)
        if not os.path.isdir(os.path.join(custom, "clipproj")):
            raise FileNotFoundError("custom_nodes/clipproj 缺失（ClipProj 未安装）")
        from clipproj.clipproj_projection import register_folder
        import folder_paths
        from dit_svc.clipproj_resident import wrap_resident_projected

        register_folder()
        name = self._projection_name(folder_paths)
        print("[te] ClipProj 投影: %s" % name, flush=True)
        return wrap_resident_projected(clip, name)

    def _projection_name(self, folder_paths):
        value = self.config["proj"]
        if os.path.isabs(value):
            folder = os.path.dirname(value)
            entry = folder_paths.folder_names_and_paths.get("clip_projections")
            if entry is None:
                folder_paths.folder_names_and_paths["clip_projections"] = (
                    [folder], {".pt", ".safetensors"})
            elif folder not in entry[0]:
                entry[0].append(folder)
            return os.path.basename(value)
        return value

    def _comfy_root(self):
        import comfy
        candidates = []
        package_path = getattr(comfy, "__path__", None)
        if package_path:
            candidates.append(os.path.dirname(os.path.abspath(list(package_path)[0])))
        package_file = getattr(comfy, "__file__", None)
        if package_file:
            candidates.append(os.path.dirname(os.path.dirname(
                os.path.abspath(package_file))))
        candidates.extend(os.path.abspath(p) for p in sys.path if p)
        for candidate in candidates:
            if os.path.isdir(os.path.join(candidate, "custom_nodes")):
                return candidate
        raise FileNotFoundError("找不到 ComfyUI 根目录（custom_nodes 所在处）")

    # ---------------------------------------------------------- encode
    def preflight_encode(self, request=None):
        """要求 TE 及其已配置投影都在 vram；缺资源给有序建议，绝不自动搬。"""
        self._require_configured()
        record = self.registry.unit_record(MODEL_ID, UNIT_MODEL)
        missing = [name for name in self.catalog.unit_ids()
                   if self.registry.unit_record(MODEL_ID, name)["state"] != "vram"]
        if missing:
            raise OperationError(
                "MISSING_UNITS", "encode 所需 TE/投影层未全部上卡", 409, False,
                {"missing": missing, "state": record["state"],
                 "suggested": suggestions(MODEL_ID, record["state"])})
        if not self.runtime.device_healthy:
            raise OperationError("DEVICE_UNHEALTHY", "CUDA 设备不可用", 503, False)

    def run_encode(self, request, operation=None):
        with self._lock:
            self.preflight_encode(request)
            if self.is_sdcpp():
                self._sdcpp_residence.require(self)
            import torch
            t_all = time.perf_counter()
            self._stage("TE 预处理参考图（CPU）", operation)
            _, ref_items, qwen_sizes = self._preprocess(
                request["image_b64s"], request["mode"], request["width"],
                request["height"], request["ref_image_size"])
            self._stage("TE 推理", operation)
            before = self._cuda_bytes(torch)
            try:
                out, stats = self._encode_tokens(
                    request["prompt"], ref_items, request["mode"], operation)
            except OperationError:
                raise
            except Exception as exc:
                self._mark_error()
                raise OperationError(
                    "ENCODE_FAILED", "TE 编码失败: %s: %s"
                    % (type(exc).__name__, exc), 500, True,
                    {"actual": self._safe_state()}) from exc
            audit = self._refresh()
            if audit["units"][UNIT_MODEL]["device"] != "cuda:0":
                self._mark_error()
                raise OperationError(
                    "WEIGHT_MUTATED",
                    "encode 期间 TE 权重设备被改变（actual %s）"
                    % audit["units"][UNIT_MODEL]["device"], 500, False, audit)
            artifact = self._save_cond(out, request, stats)
            self.encoded += 1
            total_s = time.perf_counter() - t_all
            result = {
                "artifact": artifact,
                "stats": dict(stats),
                "audit": audit,
                "elapsed_s": round(total_s, 3),
                "cuda_bytes_before": before,
                "cuda_bytes_after": self._cuda_bytes(torch),
            }
            print("[te] encode %d tokens | %d 图 | %.2fs | %s"
                  % (stats["n_tokens"], len(qwen_sizes), stats["encode_s"],
                     artifact["id"]), flush=True)
            return result

    def _preprocess(self, image_b64s, mode, width, height, ref_image_size):
        import io
        import numpy as np
        import torch
        from PIL import Image
        from common.protocol import target_frame_size

        sdcpp = self.is_sdcpp()
        if not sdcpp:
            import comfy.utils as cu

        imgs = []
        for value in image_b64s:
            if value.startswith("data:"):
                value = value.split(",", 1)[1]
            imgs.append(base64.b64decode(value))
        if not (1 <= len(imgs) <= 9):
            raise ValueError("参考图须为 1–9 张")
        if mode == "fl2va" and len(imgs) != 1:
            raise ValueError("fl2va 仅支持单图")

        qwen_sizes = []
        ref_items = []
        for raw in imgs:
            with Image.open(io.BytesIO(raw)) as source:
                img = source.convert("RGB")
            rw, rh = img.size
            tw, th = target_frame_size(mode, rw, rh, width, height, ref_image_size)
            if sdcpp and (rw, rh) != (tw, th):
                img = img.resize((tw, th), Image.Resampling.LANCZOS)
            arr = np.asarray(img, dtype=np.float32)
            arr /= 255.0
            rz = torch.from_numpy(arr).unsqueeze(0)
            if not sdcpp:
                samples = cu.common_upscale(rz.movedim(-1, 1), tw, th, "lanczos", "disabled")
                rz = samples.movedim(1, -1)
            qwen_sizes.append([int(rz.shape[1]), int(rz.shape[2])])
            ref_items.append({"type": "image", "data": rz})
        return imgs, ref_items, qwen_sizes

    @contextlib.contextmanager
    def _encode_session(self, operation=None):
        """One guarded session can encode once or perform a whole probe batch."""
        import torch
        with self._lock:
            self.preflight_encode()
            sdcpp = self.is_sdcpp()
            residence = self._sdcpp_residence if sdcpp else self.runtime.te_residence
            with residence.inference(self, operation) as proof:
                def encode(prompt, refs, mode):
                    if not sdcpp:
                        self.preflight_encode()
                    try:
                        with torch.no_grad():
                            return self._encode_tokens_impl(prompt, refs, mode)
                    except torch.OutOfMemoryError as exc:
                        # Classify encoder workspace OOM, not unrelated CPU setup failures.
                        audit = self._refresh()
                        raise OperationError("CUDA_OOM", "TE 推理工作区不足，未自动卸载其它模型",
                                             409, True, {"actual": audit}) from exc
                yield encode, proof

    def _encode_tokens(self, prompt, ref_items, mode, operation=None):
        """All callers share the same resident session, including legacy endpoints."""
        with self._encode_session(operation) as (encode, proof):
            out, stats = encode(prompt, ref_items, mode)
        stats["residence"] = proof
        return out, stats

    def _encode_tokens_impl(self, prompt, ref_items, mode):
        if self.is_sdcpp():
            return self._encode_sdcpp(prompt, ref_items, mode)
        pc = self.obj
        if pc is None:
            raise RuntimeError("TE 未加载")
        prompt = (prompt or "").strip()
        if not prompt:
            raise ValueError("prompt 不能为空")
        t0 = time.perf_counter()
        if mode == "fl2va":
            tokens = pc.tokenize(prompt, images=[ref_items[0]["data"]])
        else:
            tokens = pc.tokenize(prompt, minimax_ref_items=ref_items)
        tokenize_s = time.perf_counter() - t0
        import torch
        if torch.cuda.is_initialized():
            torch.cuda.synchronize(self.obj.patcher.load_device)
        t0 = time.perf_counter()
        cond_list = pc.encode_from_tokens_scheduled(tokens)
        if torch.cuda.is_initialized():
            torch.cuda.synchronize(self.obj.patcher.load_device)
        encode_s = time.perf_counter() - t0
        tensor, values = cond_list[0][0], cond_list[0][1]
        tags = values.get("minimax_token_tags")
        if tags is None:
            raise OperationError(
                "INCOMPATIBLE_COND",
                "TE 没有返回 minimax_token_tags，不能写缺少必需 key 的 cond",
                422, False)
        out = {"cond": tensor.detach().float().cpu().contiguous(),
               "minimax_token_tags": tags.detach().cpu().contiguous()}
        stats = {"n_tokens": int(tensor.shape[1]),
                 "cond_shape": list(tensor.shape),
                 "tokenize_s": round(tokenize_s, 3),
                 "encode_s": round(encode_s, 3),
                 "mode": mode}
        return out, stats

    def _encode_sdcpp(self, prompt, ref_items, mode):
        import torch

        prompt = (prompt or "").strip()
        if not prompt:
            raise OperationError("INVALID_REQUEST", "prompt 不能为空", 400, False)
        start = time.perf_counter()
        hidden, tags, tokenize_s = self.obj.encode(prompt, ref_items)
        n_tokens = hidden.shape[1] if hidden.ndim == 3 else 0
        if (not n_tokens or tuple(hidden.shape) != (1, n_tokens, te_sdcpp.ENCODER_WIDTH)
                or tuple(tags.shape) != (1, n_tokens)):
            raise OperationError("INCOMPATIBLE_COND", "sdcpp hidden/tags 形状不匹配", 422, False)
        projection = self.sdcpp_proj
        tensor = te_sdcpp.apply_celeb_projection(hidden, projection["proj"], projection["mlp"])
        tensor = tensor.detach().cpu().contiguous()
        if tuple(tensor.shape) != (1, n_tokens, te_sdcpp.COND_WIDTH):
            raise OperationError("INCOMPATIBLE_COND", "sdcpp cond 形状无效", 422, False)
        lo, hi = torch.aminmax(tensor)
        if not (torch.isfinite(lo) & torch.isfinite(hi)):
            raise OperationError("NONFINITE_COND", "TE 条件输出包含 NaN/Inf", 422, False)
        out = {"cond": tensor, "minimax_token_tags": tags.detach().view(-1).long()}
        stats = {"n_tokens": n_tokens, "cond_shape": list(tensor.shape), "mode": mode,
                 "tokenize_s": round(tokenize_s, 3),
                 "encode_s": round(max(0.0, time.perf_counter() - start - tokenize_s), 3)}
        return out, stats

    def _save_cond(self, out, request, stats):
        from safetensors.torch import save

        metadata = {
            "format": "h3.cond.v1",
            "mode": request["mode"],
            "width": str(request["width"]),
            "height": str(request["height"]),
            "ref_image_size": request["ref_image_size"],
            "n_tokens": str(stats["n_tokens"]),
            "n_images": str(len(request["image_b64s"])),
            "te_kind": (self.config or {}).get("kind", ""),
            "te_recipe": os.path.basename((self.config or {}).get("path", "")),
            "encode_s": str(stats["encode_s"]),
        }
        data = save(out, metadata=metadata)
        artifacts = getattr(self.runtime, "artifacts", None)
        filename = "cond_te_%d_%s.safetensors" % (
            int(time.time()), os.urandom(3).hex())
        if artifacts is None:
            raise OperationError("ENV_NOT_READY", "artifact store 未初始化",
                                 503, True)
        return artifacts.commit("cond", filename, data, metadata=metadata,
                                fmt="h3.cond.v1")


# 兼容旧导入名
TeManager = TeBackend
