import asyncio
import glob
import logging
import math
import os
import time
from collections import Counter, deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import AsyncIterator

import torch
import torchtune
from safetensors.torch import load_file
from vllm import AsyncEngineArgs
from vllm.v1.engine.async_llm import AsyncLLM

from .. import dev, types
from ..preprocessing.pack import DiskPackedTensors
from ..vllm import get_llm, get_worker, openai_server_task, run_on_workers
from .batch import Batch

logger = logging.getLogger(__name__)


@dataclass
class TorchtuneService:
    model_name: str
    base_model: str
    config: dev.InternalModelConfig
    output_dir: str
    _is_sleeping: bool = field(default=False, init=False)
    _llm_task: asyncio.Task[AsyncLLM] | None = field(default=None, init=False)
    _train_queue_task: asyncio.Task[asyncio.Queue[dict[str, float]]] | None = field(
        default=None, init=False
    )
    _train_process_task: asyncio.Task[asyncio.subprocess.Process] | None = field(
        default=None, init=False
    )
    _openai_server_task: asyncio.Task[None] | None = field(
        default=None, init=False
    )

    async def start_openai_server(
            self, config: dev.OpenAIServerConfig | None
    ) -> None:
        # Cancel previous server task if it exists
        if self._openai_server_task:
            self._openai_server_task.cancel()
            try:
                await self._openai_server_task
            except asyncio.CancelledError:
                pass
            self._openai_server_task = None

        # Start new server task
        self._openai_server_task = await openai_server_task(
            engine=await self.llm,
            config=dev.get_openai_server_config(
                model_name=self.model_name,
                base_model=self.get_last_checkpoint_dir() or self.base_model,
                log_file=f"{self.output_dir}/logs/vllm.log",
                config=config,
            ),
        )

    async def vllm_engine_is_sleeping(self) -> bool:
        return self._is_sleeping

    async def train(
            self,
            disk_packed_tensors: DiskPackedTensors,
            config: types.TrainConfig,
            _config: dev.TrainConfig,
            verbose: bool = False,
    ) -> AsyncIterator[dict[str, float]]:
        # Estimate gradient steps based on packed tensors and parallelism
        estimated_gradient_steps = disk_packed_tensors["num_sequences"]
        torchtune_args = self.torchtune_args
        tp = torchtune_args.get("tensor_parallel_dim", 1)
        cp = torchtune_args.get("context_parallel_dim", 1)
        world_size = torch.cuda.device_count()
        dp = world_size // (tp * cp)
        estimated_gradient_steps = math.ceil(estimated_gradient_steps / dp)

        llm = await self.llm
        pids_path = f"{self.output_dir}/pids.txt"
        # reset the pids file
        with open(pids_path, "w") as f:
            f.write("")
        weights_path = "/dev/shm/weights.safetensors"
        # remove the weights file if it exists
        Path(weights_path).unlink(missing_ok=True)
        async_weight_syncing = self.torchtune_args.get("async_weight_syncing", False)
        # start putting the workers to sleep
        sleep_task = asyncio.create_task(
            run_on_workers(
                llm,
                sleep,
                # level=1 if llm.output_processor.has_unfinished_requests() else 2,
                level=1,
                pids_path=pids_path,
                weights_path=None if async_weight_syncing else weights_path,
                profile=verbose,
            )
        )
        # wait for the workers to write their pids twice, indicating that they are asleep
        while True:
            pids = Counter(open(pids_path).read().splitlines())
            if set(pids.values()) == {2}:
                break
            await asyncio.sleep(0.25)
        self._is_sleeping = True
        # acquire the train process and queue
        train_process = await self.train_process
        train_queue = await self.train_queue
        # write the batch to communicate with the train process
        with open(f"{self.output_dir}/batches.jsonl", "a") as f:
            f.write(
                Batch(
                    disk_packed_tensors=disk_packed_tensors,
                    config=config,
                    dev_config=_config,
                ).model_dump_json()
                + "\n"
            )
        # consume the batch gradient step results
        steps_yielded = 0
        # Use estimated steps as initial value
        expected_steps = estimated_gradient_steps

        # Yield initial result to prevent ASGI timeout
        yield {"num_gradient_steps": expected_steps, "status": "started"}

        # Track consecutive timeouts to detect if torchtune is not outputting metrics
        consecutive_timeouts = 0
        max_consecutive_timeouts = 3

        while steps_yielded < expected_steps:
            # Create tasks that we can properly cancel if needed
            queue_task = asyncio.create_task(train_queue.get())
            process_task = asyncio.create_task(train_process.wait())

            try:
                done, pending = await asyncio.wait(
                    [queue_task, process_task],
                    return_when=asyncio.FIRST_COMPLETED,
                    timeout=600,
                )
            except asyncio.TimeoutError:
                # Both tasks are still pending after timeout
                done = set()
                pending = {queue_task, process_task}

            # Cancel any pending tasks to avoid warnings
            for task in pending:
                task.cancel()
                try:
                    await task
                except asyncio.CancelledError:
                    pass

            # If we got no results (timeout), yield a status update
            if not done:
                consecutive_timeouts += 1
                logger.info(
                    "Timeout waiting for training results (timeout %d/%d). "
                    "Steps completed: %d/%d",
                    consecutive_timeouts,
                    max_consecutive_timeouts,
                    steps_yielded,
                    expected_steps,
                )

                # If we've had too many consecutive timeouts, assume training is
                # progressing but not outputting metrics in the expected format
                if consecutive_timeouts >= max_consecutive_timeouts:
                    # Yield a synthetic progress update
                    steps_yielded += 1
                    consecutive_timeouts = 0
                    logger.warning(
                        "Multiple timeouts detected. Assuming training is "
                        "progressing. Yielding synthetic progress: %d/%d",
                        steps_yielded,
                        expected_steps,
                    )
                    yield {
                        "num_gradient_steps": expected_steps,
                        "status": "running",
                        "steps_completed": steps_yielded,
                        "synthetic": True,
                    }
                else:
                    yield {
                        "num_gradient_steps": expected_steps,
                        "status": "waiting",
                        "steps_completed": steps_yielded,
                    }
                continue

            for task in done:
                result = task.result()
                if isinstance(result, dict):
                    # Reset timeout counter on successful result
                    consecutive_timeouts = 0

                    # Always include num_gradient_steps in the result
                    if "num_gradient_steps" not in result:
                        result["num_gradient_steps"] = expected_steps
                    else:
                        # Update expected steps from the recipe if provided
                        new_expected = int(result["num_gradient_steps"])
                        if new_expected != expected_steps:
                            logger.info(
                                "Updating expected gradient steps from %d to %d",
                                expected_steps,
                                new_expected,
                            )
                            expected_steps = new_expected

                    yield result
                    steps_yielded += 1

                    # Exit if we've yielded all expected steps
                    if steps_yielded >= expected_steps:
                        break
                else:
                    exit_code = int(result)
                    log_path = f"{self.output_dir}/logs/train.log"
                    log_tail = tail_file(log_path, 40)
                    raise RuntimeError(
                        "Train process exited early with exit code "
                        f"{exit_code}. See {log_path} for full details. "
                        "Last 40 log lines:\n"
                        f"{log_tail}"
                    )
        # wait for the workers to wake up
        await sleep_task
        self._is_sleeping = False
        # update the weights after wake up if async_weight_syncing is enabled
        if async_weight_syncing:
            asyncio.create_task(self.update_worker_weights(llm, weights_path, verbose))
        else:
            # remove the weights file
            Path(weights_path).unlink(missing_ok=True)

    async def set_temperature(self, temperature: float) -> None:
        self.config.setdefault("trainer_args", {})["temperature"] = temperature
        override_generation_config = self.config.setdefault(
            "engine_args", {}
        ).setdefault("override_generation_config", {})
        override_generation_config["temperature"] = temperature
        # Only restart the server if it's already running
        if self._openai_server_task:
            await self.start_openai_server(
                dev.OpenAIServerConfig(
                    engine_args=dev.EngineArgs(
                        override_generation_config={"temperature": temperature}
                    )
                )
            )

    async def update_worker_weights(
            self, llm: AsyncLLM, weights_path: str, profile: bool
    ) -> None:
        while True:
            if os.path.exists(weights_path):
                break
            else:
                time.sleep(1)
                continue
        await run_on_workers(
            llm,
            update_weights,
            weights_path=weights_path,
            profile=profile,
        )
        # remove the weights file
        Path(weights_path).unlink(missing_ok=True)

    @property
    def torchtune_args(self) -> dev.TorchtuneArgs:
        torchtune_args = self.config.get("torchtune_args")
        assert torchtune_args is not None, (
            'TorchtuneService created without config["torchtune_args"]'
        )
        return torchtune_args

    @property
    def llm(self) -> asyncio.Task[AsyncLLM]:
        if self._llm_task is None:
            self._llm_task = asyncio.create_task(
                get_llm(
                    AsyncEngineArgs(**self.config.get("engine_args", {}))  # type: ignore
                )
            )
        return self._llm_task

    @property
    def train_queue(self) -> asyncio.Task[asyncio.Queue[dict[str, float]]]:
        if self._train_queue_task is None:
            self._train_queue_task = asyncio.create_task(
                self.get_train_queue()
            )
        return self._train_queue_task

    @property
    def train_process(self) -> asyncio.Task[asyncio.subprocess.Process]:
        if self._train_process_task is None:
            self._train_process_task = asyncio.create_task(
                self.get_train_process()
            )
        return self._train_process_task

    async def get_train_process(self) -> asyncio.subprocess.Process:
        # Migrate existing checkpoints to new structure if needed
        from ..local.checkpoints import migrate_checkpoints_to_new_structure

        migrate_checkpoints_to_new_structure(self.output_dir)

        Path(f"{self.output_dir}/batches.jsonl").unlink(missing_ok=True)
        checkpoint_dir = await self.get_checkpoint_dir()
        torchtune_args = self.torchtune_args

        # Get the list of safetensor files
        safetensor_files = glob.glob(f"{checkpoint_dir}/*.safetensors")
        checkpoint_files = [os.path.basename(f) for f in safetensor_files]
        checkpoint_files_str = (
                "[" + ", ".join(f'"{f}"' for f in checkpoint_files) + "]"
        )

        def model_dir(model: str) -> str:
            for prefix in [
                "llama3_1",
                "llama3_2_vision",
                "llama3_2",
                "llama3_3",
                "qwen2_5",
            ]:
                if model.startswith(prefix):
                    return prefix
            return model.split("_")[0]

        program_and_args = [
            "python",  # Use Python interpreter
            f"{os.path.dirname(torchtune.__file__)}/_cli/tune.py",
            "run",
            "--nproc-per-node",
            str(torch.cuda.device_count()),
            "art.torchtune.recipe.FullFinetuneRecipeDistributed",
            "--config",
            f"{os.path.dirname(__file__)}/config.yaml",
            f"model._component_=torchtune.models."
            f"{model_dir(torchtune_args['model'])}."
            f"{torchtune_args['model']}",
            f"checkpointer.checkpoint_dir={checkpoint_dir}",
            f"checkpointer.checkpoint_files={checkpoint_files_str}",
            f"checkpointer.model_type={torchtune_args['model_type']}",
            f"tensor_parallel_dim="
            f"{torchtune_args.get('tensor_parallel_dim', 1)}",
            f"context_parallel_dim="
            f"{torchtune_args.get('context_parallel_dim', 1)}",
            f"output_dir={self.output_dir}",
            "clip_grad_norm=0.1",
            "metric_logger._component_="
            "torchtune.training.metric_logging.StdoutLogger",
            "metric_logger.log_dir=null",
            f"enable_activation_offloading="
            f"{torchtune_args.get('enable_activation_offloading', False)}",
        ]
        logger.info(
            "Starting torchtune train process with command: %s",
            " ".join(program_and_args),
        )
        return await asyncio.subprocess.create_subprocess_exec(
            *program_and_args,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )

    async def get_train_queue(self) -> asyncio.Queue[dict[str, float]]:
        process = await self.train_process
        queue = asyncio.Queue()

        async def read(reader: asyncio.StreamReader) -> None:
            async for line in reader:
                line_str = line.decode("utf-8")
                with open(f"{self.output_dir}/logs/train.log", "a") as f:
                    f.write(line_str)
                line_str = line_str.strip()
                if line_str:
                    logger.info("[torchtune] %s", line_str)
                # Also look for lines that might contain metrics in other formats
                is_step_line = line_str.startswith("Step ") and " | " in line_str
                has_metrics = "loss:" in line_str.lower() and any(
                    metric in line_str.lower()
                    for metric in ["lr:", "grad_norm:", "tokens_per_second"]
                )
                if is_step_line or has_metrics:
                    metrics: dict[str, float] = {}

                    # Try to parse Step X | metric:value format
                    if " | " in line_str:
                        parts = line_str.split(" | ", 1)
                        metric_str = parts[1] if len(parts) > 1 else line_str
                    else:
                        metric_str = line_str

                    # Parse metrics from the string
                    for part in metric_str.split():
                        if ":" in part:
                            name, value = part.split(":", 1)
                            try:
                                metrics[name] = float(value)
                            except ValueError:
                                # Skip non-numeric values
                                pass

                    # Only queue if we found some metrics
                    if metrics:
                        logger.debug("Parsed metrics: %s", metrics)
                        await queue.put(metrics)

        assert process.stdout and process.stderr
        asyncio.create_task(read(process.stdout))
        asyncio.create_task(read(process.stderr))
        return queue

    async def get_checkpoint_dir(self) -> str:
        # Use the last of any existing checkpoints to resume training
        if last_checkpoint_dir := self.get_last_checkpoint_dir():
            return last_checkpoint_dir
        # Check if self.base_model is a directory
        if os.path.isdir(self.base_model):
            return self.base_model
        # Otherwise, assume it's a HuggingFace model id and download it
        process = await asyncio.subprocess.create_subprocess_exec(
            "huggingface-cli",
            "download",
            self.base_model,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        stdout, _ = await process.communicate()
        return stdout.decode("utf-8").splitlines()[-1].strip()

    def get_last_checkpoint_dir(self) -> str | None:
        from ..local.checkpoints import get_last_checkpoint_dir

        return get_last_checkpoint_dir(self.output_dir)


def sleep(
        *, level: int, pids_path: str, weights_path: str | None, profile: bool
) -> None:
    """
    Put the worker to sleep until the new model weights are loaded.

    Args:
        level: The sleep level: 1 to offload the kv cache, 2 to discard the kv cache.
        pids_path: The path to the file that contains the PIDs of the workers.
        weights_path: The path to the weights file.
        profile: Whether to profile
    """
    from vllm.device_allocator.cumem import CuMemAllocator
    from vllm.v1.worker.gpu_worker import logger

    with open(pids_path, "a") as f:
        f.write(f"{os.getpid()}\n")
    worker = get_worker()
    allocator = CuMemAllocator.get_instance()
    try:
        if not (profile and worker.rank == 0):
            logger.setLevel(logging.CRITICAL)
        setattr(allocator, "_override_tags", {"weights", "kv_cache"})
        with worker.time("sleep"):
            worker.sleep(level)
        with open(pids_path, "a") as f:
            f.write(f"{os.getpid()}\n")
        weights = None
        while True:
            if weights_path:
                # wait for the weights file to be created
                try:
                    with worker.time("load_file"):
                        weights = load_file(weights_path)
                    break
                except FileNotFoundError:
                    time.sleep(1)
                    continue
            elif os.path.exists(pids_path):
                time.sleep(1)
                continue
            else:
                # no pids file indicates we can wake up
                break
        with worker.time("wake_up"):
            worker.wake_up()
        if weights is None:
            return
        with worker.time("load_weights"):
            worker.model_runner.model.load_weights(weights.items())  # type: ignore
    finally:
        logger.setLevel(logging.INFO)
        delattr(allocator, "_override_tags")


def update_weights(weights_path: str, profile: bool) -> None:
    from vllm.v1.worker.gpu_worker import logger

    worker = get_worker()
    try:
        if not (profile and worker.rank == 0):
            logger.setLevel(logging.CRITICAL)
        with worker.time("load_file"):
            weights = load_file(weights_path)
        with worker.time("load_weights"):
            worker.model_runner.model.load_weights(weights.items())  # type: ignore
    finally:
        logger.setLevel(logging.INFO)


def tail_file(path: str, num_lines: int) -> str:
    """Return the last ``num_lines`` lines from ``path``.

    If the file cannot be read, a helpful placeholder message is returned
    instead of raising a secondary exception that could hide the original
    training failure.
    """

    try:
        with open(path, "r") as f:
            lines = deque(f, maxlen=num_lines)
    except FileNotFoundError:
        return f"<log file {path} not found>"
    except OSError as exc:
        return f"<unable to read {path}: {exc}>"
    return "".join(lines).rstrip()
