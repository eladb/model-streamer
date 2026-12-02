# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""RUNAI_STREAMER_DEFERRED_GROUP=1 runs the two startup reductions on gloo, so a load submits its
read before any collective runs on the device group.

The multi-process tests run four real processes on gloo, named as two nodes by faking the hostname.
A group asked for with backend "nccl" is created on gloo instead and recorded as the device group,
and the device is cpu:0, kept apart from the host so that it takes the device path. Every collective
is recorded with the kind of group it ran on, and every read with whether it was the model's.
"""

import logging
import multiprocessing
import os
import pickle
import shutil
import tempfile
import time
import traceback
import types
import unittest
from datetime import timedelta
from unittest.mock import MagicMock, patch

import torch

from runai_model_streamer.distributed_streamer import distributed_streamer as module
from runai_model_streamer.distributed_streamer.distributed_streamer import (
    DEFERRED_GROUP_ENV_VAR_NAME,
    _agree_on_gloo,
    _discovery_entry,
    _distributedStreamer,
    _settle_deferred_group,
    deferred_group_requested,
)
from runai_model_streamer.file_streamer import FileChunks
from runai_model_streamer.file_streamer.file_streamer import FileStreamer
from runai_model_streamer.safetensors_streamer.safetensors_streamer import SafetensorsStreamer
from runai_model_streamer.safetensors_streamer.tests.test_metadata_ordering import write_safetensors


class TheSwitchIsOnlyTheDigitOne(unittest.TestCase):
    def test_values(self):
        for value, requested in ((None, False), ("1", True), ("0", False), ("", False),
                                 ("true", False), ("yes", False), ("2", False)):
            with self.subTest(value=value), patch.dict(os.environ):
                os.environ.pop(DEFERRED_GROUP_ENV_VAR_NAME, None)
                if value is not None:
                    os.environ[DEFERRED_GROUP_ENV_VAR_NAME] = value
                self.assertEqual(deferred_group_requested(), requested)


class DiscoveryCarriesTheSwitch(unittest.TestCase):
    def entry(self, value, bound_device_id=None):
        fake_dist = MagicMock()
        fake_dist.group.WORLD.bound_device_id = bound_device_id
        with patch.dict(os.environ), patch.object(module, "dist", fake_dist), \
                patch.object(module.socket, "gethostname", return_value="node-a"):
            os.environ.pop(DEFERRED_GROUP_ENV_VAR_NAME, None)
            if value is not None:
                os.environ[DEFERRED_GROUP_ENV_VAR_NAME] = value
            return _discovery_entry()

    def test_off_sends_the_plain_hostname(self):
        self.assertEqual(self.entry(None), "node-a")
        self.assertEqual(self.entry("0"), "node-a")

    def test_on_tags_the_hostname(self):
        self.assertEqual(self.entry("1"), ("node-a", False))

    def test_on_reports_a_bound_device(self):
        self.assertEqual(self.entry("1", torch.device("cuda", 0)), ("node-a", True))


class TheRanksSettleTheSwitchTogether(unittest.TestCase):
    def settle(self, entries, rank=0):
        fake_dist = MagicMock()
        fake_dist.get_rank.return_value = rank
        with patch.object(module, "dist", fake_dist), patch.object(module, "logger") as logger:
            hostnames, agreed = _settle_deferred_group(entries)
        return hostnames, agreed, logger

    def test_no_rank_asking_is_the_stock_gather(self):
        hostnames, agreed, logger = self.settle(["a", "a", "b", "b"])
        self.assertEqual(hostnames, ["a", "a", "b", "b"])
        self.assertFalse(agreed)
        logger.info.assert_not_called()
        logger.warning.assert_not_called()

    def assertSilentOn(self, entries, *ranks):
        for rank in ranks:
            logger = self.settle(entries, rank=rank)[2]
            logger.info.assert_not_called()
            logger.warning.assert_not_called()

    def test_every_rank_asking_defers(self):
        entries = [("a", False), ("a", False), ("b", False), ("b", False)]
        hostnames, agreed, logger = self.settle(entries, rank=0)
        self.assertEqual(hostnames, ["a", "a", "b", "b"])
        self.assertTrue(agreed)
        logger.info.assert_called_once()
        logger.warning.assert_not_called()
        self.assertSilentOn(entries, 1, 2, 3)

    def test_a_rank_that_does_not_ask_turns_it_off_everywhere(self):
        entries = ["a", ("a", False), ("b", False), ("b", False)]
        for rank in range(4):
            self.assertFalse(self.settle(entries, rank=rank)[1])
        logger = self.settle(entries, rank=1)[2]
        message = logger.warning.call_args.args[0] % logger.warning.call_args.args[1:]
        self.assertIn("3 of 4 ranks", message)
        self.assertSilentOn(entries, 0, 2, 3)

    def test_a_bound_device_turns_it_off_everywhere(self):
        entries = [("a", True), ("a", True)]
        _, agreed, logger = self.settle(entries, rank=0)
        self.assertFalse(agreed)
        message = logger.warning.call_args.args[0] % logger.warning.call_args.args[1:]
        self.assertIn("device_id", message)
        self.assertSilentOn(entries, 1)


class TheAgreementGroup(unittest.TestCase):
    def setUp(self):
        self.created = []
        for patcher in (patch.object(module, "_group_cache", {}),
                        patch.object(module, "_cache_job", None),
                        patch.object(module.dist, "is_initialized", return_value=False),
                        patch.object(module.dist, "get_world_size", return_value=4),
                        patch.object(module.dist, "new_group", side_effect=self.new_group),
                        patch.dict(os.environ)):
            patcher.start()
            self.addCleanup(patcher.stop)
        os.environ.pop("RUNAI_STREAMER_DIST_GLOBAL", None)

    def new_group(self, **kwargs):
        self.created.append(kwargs)
        return object()

    def group(self, seconds):
        params = types.SimpleNamespace(groups_by_ranks=[[0, 1], [2, 3]], my_global_rank=2,
                                       broadcast_timeout=timedelta(seconds=seconds))
        return module.DistributedStreamer.get_agreement_group(types.SimpleNamespace(params=params))

    def test_per_node_on_gloo_with_the_streamer_timeout(self):
        self.group(7)
        self.assertEqual(self.created, [
            {"ranks": [0, 1], "timeout": timedelta(seconds=7), "backend": "gloo"},
            {"ranks": [2, 3], "timeout": timedelta(seconds=7), "backend": "gloo"},
        ])

    def test_global_spans_the_job(self):
        os.environ["RUNAI_STREAMER_DIST_GLOBAL"] = "1"
        self.group(7)
        self.assertEqual([kwargs["ranks"] for kwargs in self.created], [[0, 1, 2, 3]])

    def test_kept_for_the_job_per_timeout(self):
        first = self.group(7)
        self.assertIs(self.group(7), first)
        self.assertEqual(len(self.created), 2)
        self.assertIsNot(self.group(8), first)
        self.assertEqual(len(self.created), 4)


class AFailedAgreementLosesDistribution(unittest.TestCase):
    def test_the_loss_is_recorded_and_the_error_raised(self):
        with patch.object(module.dist, "all_reduce", side_effect=RuntimeError("timed out")), \
                patch.object(module, "_lose_distribution") as lose:
            with self.assertRaisesRegex(RuntimeError, "timed out"):
                _agree_on_gloo(torch.zeros(1, dtype=torch.int64), module.dist.ReduceOp.MIN, object())
        lose.assert_called_once_with()


class AnIdleGroupIsDestroyedWithoutABarrier(unittest.TestCase):
    def exit(self, idle):
        streamer = _distributedStreamer(MagicMock())
        group = object()
        streamer.distribution_group = group
        streamer.group_is_cached = False
        streamer.group_is_idle = idle
        with patch.object(module.torch.distributed, "barrier") as barrier, \
                patch.object(module.dist, "destroy_process_group") as destroy:
            streamer.__exit__(None, None, None)
        destroy.assert_called_once_with(group=group)
        self.assertIsNone(streamer.distribution_group)
        return barrier

    def test_an_idle_group_gets_no_barrier(self):
        self.exit(idle=True).assert_not_called()

    def test_a_group_streamed_through_keeps_the_barrier(self):
        self.exit(idle=False).assert_called_once()


WORLD_SIZE = 4
TWO_NODES = ["node-a", "node-a", "node-b", "node-b"]
ONE_NODE = ["node-a"] * WORLD_SIZE
NODE_A = (0, 1)
PLENTY = 64 << 30
TOO_LITTLE = 1 << 10
ON = {DEFERRED_GROUP_ENV_VAR_NAME: "1"}
COLLECTIVES = ("all_reduce", "broadcast", "barrier")

# Inherited from the parent process, where other tests may have left them behind.
_RESET = (
    "RUNAI_STREAMER_DIST",
    "RUNAI_STREAMER_DIST_GLOBAL",
    "RUNAI_STREAMER_DIST_TIMEOUT",
    "RUNAI_STREAMER_PROCESS_GROUP_SIZE",
    DEFERRED_GROUP_ENV_VAR_NAME,
)
_BASE_ENV = {
    "GLOO_SOCKET_IFNAME": "lo",
    "RUNAI_STREAMER_DIST_TIMEOUT": "60",
    # Staging buffers live in host memory here, one gibibyte each by default.
    "RUNAI_STREAMER_DIST_BUFFER_MIN_BYTESIZE": str(1 << 20),
}


def _write_model(path):
    """Tensors of uneven sizes, so the ranks' shares differ. Returns each tensor's bytes by name."""
    generator = torch.Generator().manual_seed(7)
    entries, data, tensors = [], bytearray(), {}
    for index in range(24):
        size = 1024 * (1 + index % 5) + 3 * index
        payload = bytes(torch.randint(0, 256, (size,), dtype=torch.uint8, generator=generator).tolist())
        entries.append((f"t{index}", {"dtype": "U8", "shape": [size],
                                      "data_offsets": [len(data), len(data) + size]}))
        data += payload
        tensors[f"t{index}"] = payload
    write_safetensors(path, entries, bytes(data))
    return tensors


class _Recorder(logging.Handler):
    def __init__(self):
        super().__init__(logging.INFO)
        self.events = []
        self.logs = []
        self.device_groups = []
        self.fail_at = None
        self.fail_reduction = None
        self.host_reductions = 0

    def emit(self, record):
        self.logs.append((record.levelname, record.getMessage()))

    def kind(self, group):
        return "device" if any(group is device for device in self.device_groups) else "host"


def _emulate(rank, scenario, recorder):
    hostname = scenario["hosts"][rank]
    free_memory = scenario["free_memory"].get(rank, PLENTY)
    module.socket = types.SimpleNamespace(gethostname=lambda: hostname)
    module.host_or_device = lambda device: "cpu" if device is None or str(device) == "cpu" else str(device)
    module.get_backend_for_device = lambda device: "nccl"
    module.can_measure_device_memory = lambda device: True
    module.device_free_memory = lambda device: free_memory
    if scenario["binds_a_device"]:
        module._default_group_binds_a_device = lambda: True
    module.logger.setLevel(logging.INFO)
    module.logger.addHandler(recorder)

    c10d = torch.distributed
    new_group, destroy_process_group = c10d.new_group, c10d.destroy_process_group

    def emulated_new_group(*args, backend=None, **kwargs):
        if backend != "nccl":
            return new_group(*args, backend=backend, **kwargs)
        group = new_group(*args, backend="gloo", **kwargs)
        if group is not c10d.GroupMember.NON_GROUP_MEMBER:
            recorder.device_groups.append(group)
        return group

    def emulated_destroy_process_group(group=None):
        if recorder.kind(group) != "device":
            return destroy_process_group(group)
        # Recorded, and kept alive by device_groups: tearing a gloo group down is the hazard the
        # module's _group_cache describes, and an NCCL group has nothing of the kind.
        recorder.events.append(("destroy", "device"))

    def recorded(name):
        collective = getattr(c10d, name)

        def call(*args, **kwargs):
            kind = recorder.kind(kwargs.get("group"))
            recorder.events.append((name, kind))
            if name == "all_reduce" and kind == "host":
                recorder.host_reductions += 1
                if recorder.host_reductions == recorder.fail_reduction:
                    raise RuntimeError("the gloo agreement failed")
            return collective(*args, **kwargs)
        return call

    for name in COLLECTIVES + ("all_gather_object",):
        setattr(c10d, name, recorded(name))
    c10d.new_group = emulated_new_group
    c10d.destroy_process_group = emulated_destroy_process_group

    stream_files = FileStreamer.stream_files
    missing = os.path.join(os.path.dirname(scenario["path"]), "missing.safetensors")

    def recorded_stream_files(self, file_stream_requests, *args, **kwargs):
        # The safetensors metadata reads are the ones asking for a single buffer.
        kind = "metadata" if kwargs.get("ring_buffers") == 1 else "model"
        if kind == "model" and recorder.fail_at == "submit":
            raise RuntimeError("the storage refused the request")
        if kind == "model" and recorder.fail_at == "response":
            # Opened by the library's workers, so the error arrives with the responses.
            file_stream_requests = [FileChunks(chunks.id, missing, chunks.offsets, chunks.sizes)
                                    for chunks in file_stream_requests]
        submitted = stream_files(self, file_stream_requests, *args, **kwargs)
        recorder.events.append(("read", kind))
        return submitted

    FileStreamer.stream_files = recorded_stream_files


def _load(rank, scenario, load, recorder):
    recorder.events.clear()
    recorder.fail_at = load.get("fail_at", {}).get(rank)
    recorder.fail_reduction = load.get("fail_reduction", {}).get(rank)
    recorder.host_reductions = 0
    os.environ.update(load.get("env", {}))
    loaded, error = {}, None
    try:
        with SafetensorsStreamer() as streamer:
            streamer.stream_files([scenario["path"]], device="cpu:0", is_distributed=True)
            for name, tensor in streamer.get_tensors():
                loaded[name] = bytes(tensor.tolist())
    except Exception as caught:
        error = f"{type(caught).__name__}: {caught}"
    return {
        "error": error,
        "matches": error is None and loaded == scenario["tensors"],
        "events": list(recorder.events),
        "lost": module._distribution_is_lost(),
    }


def _run_rank(rank, out_dir, scenario):
    for name in _RESET:
        os.environ.pop(name, None)
    os.environ.update(_BASE_ENV)
    os.environ.update(scenario["env"])
    os.environ.update(scenario["rank_env"].get(rank, {}))
    torch.distributed.init_process_group(
        "gloo", init_method="file://" + os.path.join(out_dir, "store"), rank=rank,
        world_size=WORLD_SIZE, timeout=timedelta(seconds=60))
    torch.distributed.barrier()

    recorder = _Recorder()
    _emulate(rank, scenario, recorder)
    loads = [_load(rank, scenario, load, recorder) for load in scenario["loads"]]
    return {"loads": loads, "logs": recorder.logs}


def _rank_main(rank, out_dir, scenario):
    with open(os.path.join(out_dir, f"{rank}.log"), "w") as log:
        os.dup2(log.fileno(), 1)
        os.dup2(log.fileno(), 2)
    try:
        result = _run_rank(rank, out_dir, scenario)
    except BaseException:
        result = {"crashed": traceback.format_exc()}
    with open(os.path.join(out_dir, f"{rank}.pickle"), "wb") as out:
        pickle.dump(result, out)
    # No interpreter teardown: gloo's group destructors can block on peers that have already exited.
    os._exit(0)


def _rank_logs(out_dir):
    tails = []
    for rank in range(WORLD_SIZE):
        path = os.path.join(out_dir, f"{rank}.log")
        if os.path.exists(path):
            with open(path) as log:
                tails.append(f"--- rank {rank} ---\n" + log.read()[-4000:])
    return "\n".join(tails)


def _run_ranks(scenario, timeout=240):
    out_dir = tempfile.mkdtemp()
    try:
        context = multiprocessing.get_context("spawn")
        processes = [context.Process(target=_rank_main, args=(rank, out_dir, scenario), daemon=True)
                     for rank in range(WORLD_SIZE)]
        for process in processes:
            process.start()
        deadline = time.monotonic() + timeout
        for process in processes:
            process.join(max(0.0, deadline - time.monotonic()))
        hung = [rank for rank, process in enumerate(processes) if process.is_alive()]
        for process in processes:
            if process.is_alive():
                process.kill()
                process.join()
        if hung:
            raise AssertionError(f"ranks {hung} still running after {timeout} s\n{_rank_logs(out_dir)}")
        results = []
        for rank in range(WORLD_SIZE):
            path = os.path.join(out_dir, f"{rank}.pickle")
            if not os.path.exists(path):
                raise AssertionError(f"rank {rank} wrote no result\n{_rank_logs(out_dir)}")
            with open(path, "rb") as out:
                result = pickle.load(out)
            if "crashed" in result:
                raise AssertionError(f"rank {rank} crashed:\n{result['crashed']}\n{_rank_logs(out_dir)}")
            results.append(result)
        return results
    finally:
        shutil.rmtree(out_dir, ignore_errors=True)


def _first(events, wanted):
    return next((index for index, event in enumerate(events) if wanted(event)), None)


def _model_read(events):
    return _first(events, lambda event: event == ("read", "model"))


def _device_collective(events):
    return _first(events, lambda event: event[1] == "device" and event[0] in COLLECTIVES)


class TheDeferredGroupAcrossProcesses(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp_dir = tempfile.mkdtemp()
        cls.path = os.path.join(cls.temp_dir, "model.safetensors")
        cls.tensors = _write_model(cls.path)

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.temp_dir, ignore_errors=True)

    def run_ranks(self, hosts, env=None, loads=({},), rank_env=None, free_memory=None,
                  binds_a_device=False):
        return _run_ranks({
            "hosts": hosts,
            "env": env or {},
            "rank_env": rank_env or {},
            "free_memory": free_memory or {},
            "binds_a_device": binds_a_device,
            "loads": list(loads),
            "path": self.path,
            "tensors": self.tensors,
        })

    def assertLoaded(self, load, lost=False):
        self.assertIsNone(load["error"])
        self.assertTrue(load["matches"], "the tensors differ from the file")
        self.assertEqual(load["lost"], lost)

    def assertReadBeforeTheDeviceGroup(self, load):
        events = load["events"]
        read, device = _model_read(events), _device_collective(events)
        self.assertIsNotNone(read, events)
        self.assertIsNotNone(device, events)
        self.assertLess(read, device, events)
        # The free memory and the slot size, both agreed on gloo.
        self.assertEqual(events[:read].count(("all_reduce", "host")), 2, events)
        self.assertNotIn(("all_reduce", "device"), events)
        self.assertEqual(events[-2:], [("barrier", "device"), ("destroy", "device")], events)

    def assertStock(self, load):
        events = load["events"]
        read, device = _model_read(events), _device_collective(events)
        self.assertIsNotNone(read, events)
        self.assertIsNotNone(device, events)
        self.assertLess(device, read, events)
        self.assertEqual(events[device], ("all_reduce", "device"), events)
        self.assertNotIn(("all_reduce", "host"), events)
        self.assertEqual(events[-2:], [("barrier", "device"), ("destroy", "device")], events)

    def logged(self, result, level, text):
        return any(level == got and text in message for got, message in result["logs"])

    def test_per_node(self):
        results = self.run_ranks(TWO_NODES, env=ON)
        for rank, result in enumerate(results):
            with self.subTest(rank=rank):
                self.assertLoaded(result["loads"][0])
                self.assertReadBeforeTheDeviceGroup(result["loads"][0])
                self.assertEqual(self.logged(result, "INFO", "startup reductions run on gloo"),
                                 rank == 0)

    def test_per_node_with_the_switch_off_is_stock(self):
        for rank, result in enumerate(self.run_ranks(TWO_NODES)):
            with self.subTest(rank=rank):
                self.assertLoaded(result["loads"][0])
                self.assertStock(result["loads"][0])
                self.assertFalse(any(DEFERRED_GROUP_ENV_VAR_NAME in message
                                     for _, message in result["logs"]))

    def test_global(self):
        results = self.run_ranks(TWO_NODES, env={**ON, "RUNAI_STREAMER_DIST_GLOBAL": "1"})
        for rank, result in enumerate(results):
            with self.subTest(rank=rank):
                self.assertLoaded(result["loads"][0])
                self.assertReadBeforeTheDeviceGroup(result["loads"][0])

    def test_single_node(self):
        for rank, result in enumerate(self.run_ranks(ONE_NODE, env=ON)):
            with self.subTest(rank=rank):
                self.assertLoaded(result["loads"][0])
                self.assertReadBeforeTheDeviceGroup(result["loads"][0])

    def test_ranks_that_disagree_all_stay_stock(self):
        results = self.run_ranks(TWO_NODES, env=ON, rank_env={3: {DEFERRED_GROUP_ENV_VAR_NAME: "0"}})
        for rank, result in enumerate(results):
            with self.subTest(rank=rank):
                self.assertLoaded(result["loads"][0])
                self.assertStock(result["loads"][0])
                self.assertEqual(self.logged(result, "WARNING", "is set on 3 of 4 ranks"), rank == 0)

    def test_a_bound_device_stays_stock(self):
        for rank, result in enumerate(self.run_ranks(TWO_NODES, env=ON, binds_a_device=True)):
            with self.subTest(rank=rank):
                self.assertLoaded(result["loads"][0])
                self.assertStock(result["loads"][0])
                self.assertEqual(self.logged(result, "WARNING", "device_id"), rank == 0)

    def test_a_node_short_of_memory_creates_no_communicator(self):
        short = {rank: TOO_LITTLE for rank in NODE_A}
        deferred = self.run_ranks(TWO_NODES, env=ON, free_memory=short)
        stock = self.run_ranks(TWO_NODES, free_memory=short)
        for rank in range(WORLD_SIZE):
            with self.subTest(rank=rank):
                self.assertLoaded(deferred[rank]["loads"][0])
                self.assertLoaded(stock[rank]["loads"][0])
                if rank not in NODE_A:
                    self.assertReadBeforeTheDeviceGroup(deferred[rank]["loads"][0])
                    self.assertStock(stock[rank]["loads"][0])
                    continue
                # Read plainly. Nothing ran on the device group, and the group was still destroyed.
                events = deferred[rank]["loads"][0]["events"]
                self.assertIsNotNone(_model_read(events), events)
                self.assertIsNone(_device_collective(events), events)
                self.assertEqual(events[-1], ("destroy", "device"), events)
                # Stock reduces on the device group and meets there again at exit.
                self.assertStock(stock[rank]["loads"][0])

    def test_a_failed_agreement_falls_back(self):
        # Rank 0 fails the free memory agreement and rank 2 the slot size one, the first and second
        # reductions on gloo. Their peers time out in the same reductions.
        results = self.run_ranks(TWO_NODES, env=ON, loads=(
            {"env": {"RUNAI_STREAMER_DIST_TIMEOUT": "5"}, "fail_reduction": {0: 1, 2: 2}}, {}))
        for rank, result in enumerate(results):
            for index, load in enumerate(result["loads"]):
                events = load["events"]
                with self.subTest(rank=rank, load=index):
                    self.assertLoaded(load, lost=True)
                    self.assertIsNotNone(_model_read(events), events)
                    self.assertIsNone(_device_collective(events), events)
                    # The device group of the load that fell back is destroyed; later loads make none.
                    self.assertEqual(("destroy", "device") in events, index == 0, events)
            self.assertTrue(self.logged(result, "WARNING", "fallback to non distributed streaming"))

    def test_a_storage_error_on_one_node(self):
        # The timeout is short where rank 1 waits that long for the broadcast rank 0 never posts,
        # and long on the retry, which rank 0 reaches while rank 1 still waits.
        def failing(at):
            return {"env": {"RUNAI_STREAMER_DIST_TIMEOUT": "5"}, "fail_at": {0: at}}
        retry = {"env": {"RUNAI_STREAMER_DIST_TIMEOUT": "60"}}
        results = self.run_ranks(TWO_NODES, env=ON,
                                 loads=(failing("submit"), retry, failing("response"), retry))
        for rank, result in enumerate(results):
            for index, load in enumerate(result["loads"]):
                with self.subTest(rank=rank, load=index):
                    if rank in NODE_A and index in (0, 2):
                        self.assertIsNotNone(load["error"])
                        self.assertFalse(load["lost"])
                    else:
                        self.assertLoaded(load)
                        self.assertReadBeforeTheDeviceGroup(load)


if __name__ == "__main__":
    unittest.main()
