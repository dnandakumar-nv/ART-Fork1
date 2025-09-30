import asyncio
import asyncio
import sys
import types
from types import SimpleNamespace
from typing_extensions import TypedDict

import pytest


def _ensure_torchtune_stub() -> None:
    if "torchtune" not in sys.modules:
        torchtune_stub = types.ModuleType("torchtune")
        torchtune_stub.__file__ = "/opt/torchtune/__init__.py"
        sys.modules["torchtune"] = torchtune_stub


def _ensure_torch_stub() -> None:
    if "torch" in sys.modules:
        return

    torch_stub = types.ModuleType("torch")
    torch_stub.cuda = SimpleNamespace(device_count=lambda: 1)

    class _Layout:
        def __init__(self, *args, **kwargs):
            pass

    class _ParallelStyle:
        def __init__(self, *args, **kwargs):
            pass

    distributed_stub = types.ModuleType("torch.distributed")
    tensor_stub = types.ModuleType("torch.distributed.tensor")
    parallel_stub = types.ModuleType("torch.distributed.tensor.parallel")
    style_stub = types.ModuleType("torch.distributed.tensor.parallel.style")

    tensor_stub.Replicate = _Layout
    tensor_stub.Shard = _Layout

    parallel_stub.ColwiseParallel = _ParallelStyle
    parallel_stub.RowwiseParallel = _ParallelStyle
    parallel_stub.SequenceParallel = _ParallelStyle
    parallel_stub.PrepareModuleInput = _ParallelStyle

    style_stub.ParallelStyle = _ParallelStyle

    sys.modules["torch"] = torch_stub
    sys.modules["torch.distributed"] = distributed_stub
    sys.modules["torch.distributed.tensor"] = tensor_stub
    sys.modules["torch.distributed.tensor.parallel"] = parallel_stub
    sys.modules["torch.distributed.tensor.parallel.style"] = style_stub

    torch_stub.distributed = distributed_stub
    distributed_stub.tensor = tensor_stub
    tensor_stub.parallel = parallel_stub


_ensure_torch_stub()
_ensure_torchtune_stub()


def _ensure_safetensors_stub() -> None:
    if "safetensors" in sys.modules:
        return

    safetensors_stub = types.ModuleType("safetensors")
    torch_stub = types.ModuleType("safetensors.torch")

    def _load_file(*args, **kwargs):
        return {}

    torch_stub.load_file = _load_file

    safetensors_stub.torch = torch_stub

    sys.modules["safetensors"] = safetensors_stub
    sys.modules["safetensors.torch"] = torch_stub


_ensure_safetensors_stub()


def _ensure_vllm_stub() -> None:
    if "vllm" in sys.modules:
        return

    vllm_stub = types.ModuleType("vllm")

    class _AsyncEngineArgs:
        def __init__(self, *args, **kwargs):
            pass

    vllm_stub.AsyncEngineArgs = _AsyncEngineArgs

    v1_stub = types.ModuleType("vllm.v1")
    engine_stub = types.ModuleType("vllm.v1.engine")
    async_llm_stub = types.ModuleType("vllm.v1.engine.async_llm")

    class _AsyncLLM:
        pass

    async_llm_stub.AsyncLLM = _AsyncLLM

    engine_stub.async_llm = async_llm_stub
    v1_stub.engine = engine_stub

    sys.modules["vllm"] = vllm_stub
    sys.modules["vllm.v1"] = v1_stub
    sys.modules["vllm.v1.engine"] = engine_stub
    sys.modules["vllm.v1.engine.async_llm"] = async_llm_stub

    vllm_stub.v1 = v1_stub


_ensure_vllm_stub()


def _ensure_transformers_stub() -> None:
    if "transformers" in sys.modules:
        return

    transformers_stub = types.ModuleType("transformers")
    token_base_stub = types.ModuleType("transformers.tokenization_utils_base")

    class _PreTrainedTokenizerBase:
        pass

    token_base_stub.PreTrainedTokenizerBase = _PreTrainedTokenizerBase

    transformers_stub.tokenization_utils_base = token_base_stub

    sys.modules["transformers"] = transformers_stub
    sys.modules["transformers.tokenization_utils_base"] = token_base_stub


_ensure_transformers_stub()


def _ensure_pack_stub() -> None:
    if "art.preprocessing.pack" in sys.modules:
        return

    pack_stub = types.ModuleType("art.preprocessing.pack")

    class _DiskPackedTensors(TypedDict, total=False):
        dir: str
        num_sequences: int
        sequence_length: int

    pack_stub.DiskPackedTensors = _DiskPackedTensors

    sys.modules["art.preprocessing.pack"] = pack_stub


_ensure_pack_stub()


def _ensure_art_vllm_stub() -> None:
    if "art.vllm" in sys.modules:
        return

    art_vllm_stub = types.ModuleType("art.vllm")

    async def _noop_async(*args, **kwargs):
        return None

    def _noop(*args, **kwargs):
        return None

    art_vllm_stub.get_llm = _noop_async
    art_vllm_stub.get_worker = _noop
    art_vllm_stub.openai_server_task = _noop_async
    art_vllm_stub.run_on_workers = _noop_async

    sys.modules["art.vllm"] = art_vllm_stub


_ensure_art_vllm_stub()


def _ensure_art_local_checkpoints_stub() -> None:
    if "art.local.checkpoints" in sys.modules:
        return

    checkpoints_stub = types.ModuleType("art.local.checkpoints")
    checkpoints_stub.migrate_checkpoints_to_new_structure = lambda output_dir: None
    checkpoints_stub.get_last_checkpoint_dir = lambda output_dir: None

    sys.modules["art.local.checkpoints"] = checkpoints_stub
    local_module = sys.modules.get("art.local")
    if local_module is None:
        local_module = types.ModuleType("art.local")
        sys.modules["art.local"] = local_module
    setattr(local_module, "checkpoints", checkpoints_stub)
    import art  # type: ignore

    setattr(art, "local", local_module)


_ensure_art_local_checkpoints_stub()

from art.torchtune.service import TorchtuneService


class _DummyProcess:
    def __init__(self) -> None:
        self.stdout = None
        self.stderr = None

    async def wait(self) -> None:
        return None


async def _invoke_get_train_process(
    service: TorchtuneService,
    monkeypatch: pytest.MonkeyPatch,
    checkpoint_dir: str,
    glob_paths: list[str],
    device_count: int,
):
    async def fake_get_checkpoint_dir(self: TorchtuneService) -> str:
        return checkpoint_dir

    monkeypatch.setattr(TorchtuneService, "get_checkpoint_dir", fake_get_checkpoint_dir)

    monkeypatch.setattr(
        "art.local.checkpoints.migrate_checkpoints_to_new_structure", lambda _output_dir: None
    )

    monkeypatch.setattr("glob.glob", lambda pattern: list(glob_paths))

    torch_module = sys.modules["torch"]
    monkeypatch.setattr(torch_module.cuda, "device_count", lambda: device_count)

    captured: dict[str, object] = {}

    async def fake_create_subprocess_exec(*args, **kwargs):
        captured["args"] = list(args)
        captured["kwargs"] = kwargs
        return _DummyProcess()

    monkeypatch.setattr(
        asyncio.subprocess,
        "create_subprocess_exec",
        fake_create_subprocess_exec,
    )

    await service.get_train_process()

    return captured


@pytest.mark.asyncio
async def test_qwen_tensor_parallel_plan_default(monkeypatch, tmp_path):
    checkpoint_dir = tmp_path / "checkpoint"
    checkpoint_dir.mkdir()
    glob_path = checkpoint_dir / "iter-0001.safetensors"

    service = TorchtuneService(
        model_name="qwen2_7b",
        base_model="qwen2-base",
        config={
            "torchtune_args": {
                "model": "qwen2_7b",
                "model_type": "QWEN2",
                "tensor_parallel_dim": 2,
            }
        },
        output_dir=str(tmp_path),
    )

    captured = await _invoke_get_train_process(
        service,
        monkeypatch,
        str(checkpoint_dir),
        [str(glob_path)],
        device_count=2,
    )

    args = captured["args"]
    assert (
        "tensor_parallel_plan._component_=art.torchtune.parallelism.qwen_tensor_parallel_plan"
        in args
    )
    assert "tensor_parallel_dim=2" in args


@pytest.mark.asyncio
async def test_tensor_parallel_plan_override_respected(monkeypatch, tmp_path):
    checkpoint_dir = tmp_path / "checkpoint"
    checkpoint_dir.mkdir()
    glob_path = checkpoint_dir / "iter-0001.safetensors"

    override_component = "custom.parallel.plan"

    service = TorchtuneService(
        model_name="qwen2_7b",
        base_model="qwen2-base",
        config={
            "torchtune_args": {
                "model": "qwen2_7b",
                "model_type": "QWEN2",
                "tensor_parallel_dim": 2,
                "tensor_parallel_plan_component": override_component,
            }
        },
        output_dir=str(tmp_path),
    )

    captured = await _invoke_get_train_process(
        service,
        monkeypatch,
        str(checkpoint_dir),
        [str(glob_path)],
        device_count=2,
    )

    args = captured["args"]
    expected = f"tensor_parallel_plan._component_={override_component}"
    assert expected in args
    assert (
        "tensor_parallel_plan._component_=art.torchtune.parallelism.qwen_tensor_parallel_plan"
        not in args
    )
