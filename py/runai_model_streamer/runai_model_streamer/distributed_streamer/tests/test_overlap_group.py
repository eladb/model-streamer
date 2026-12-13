# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""RUNAI_STREAMER_OVERLAP_GROUP=1: the distribution group is built on a thread of its own from the
start of the load, each rank hands over its first slots without waiting for it, and only the exchange
between the ranks waits for the group. RUNAI_STREAMER_PREPIN_ORDER places the prefill against that
build.

dist_test_distributed_streamer runs the same paths over a real gloo job."""

import contextlib
import os
import threading
import unittest
from unittest.mock import MagicMock, call, patch

import torch

from runai_model_streamer.distributed_streamer import distributed_streamer as module
from runai_model_streamer.distributed_streamer.distribution_source import Filled, SlotRange
from runai_model_streamer.distributed_streamer.distributed_streamer import (
    PREPIN_WAIT_SECONDS,
    DistributedStreamer,
    GroupLost,
    _GroupBuilder,
    _distributedStreamer,
    _distributedStreamerParams,
    dist_device_bytes_required,
    overlap_group_enabled,
    prepin_order,
)
from runai_model_streamer.file_streamer.requests_iterator import FileChunks

OVERLAP = "RUNAI_STREAMER_OVERLAP_GROUP"
ORDER = "RUNAI_STREAMER_PREPIN_ORDER"
MIN_BYTESIZE_ENV = "RUNAI_STREAMER_DIST_BUFFER_MIN_BYTESIZE"
# set_is_distributed runs here without a request, which leaves the metadata height at one row.
EMPTY_REQUEST_ROWS = 1


class TestTheFlag(unittest.TestCase):
    def test_only_1_turns_it_on(self):
        for value, expected in ((None, False), ("1", True), ("0", False), ("true", False), ("", False)):
            with self.subTest(value=value):
                environment = {} if value is None else {OVERLAP: value}
                with patch.dict(os.environ, environment, clear=True):
                    self.assertEqual(overlap_group_enabled(), expected)


class TestThePrepinOrder(unittest.TestCase):
    def test_before_unless_set_to_another_order(self):
        for value, expected in ((None, "before"), ("before", "before"), ("with", "with"),
                                ("after", "after")):
            with self.subTest(value=value):
                environment = {} if value is None else {ORDER: value}
                with patch.dict(os.environ, environment, clear=True):
                    self.assertEqual(prepin_order(), expected)

    @patch.dict(os.environ, {ORDER: "first"}, clear=True)
    def test_anything_else_is_before_with_a_warning(self):
        with self.assertLogs(module.logger, level="WARNING"):
            self.assertEqual(prepin_order(), "before")


class TestDistributionMembers(unittest.TestCase):
    """The members the group will have, known before it exists."""

    @staticmethod
    def params(my_rank, groups):
        params = _distributedStreamerParams()
        params.my_global_rank = my_rank
        params.groups_by_ranks = groups
        return params

    @patch.dict(os.environ, {}, clear=True)
    def test_per_node_they_are_this_nodes_ranks_ascending(self):
        self.assertEqual(self.params(5, [[0, 1, 2], [7, 5, 6]]).distribution_members(), [5, 6, 7])

    @patch.dict(os.environ, {"RUNAI_STREAMER_DIST_GLOBAL": "1"}, clear=True)
    def test_global_distribution_takes_every_rank(self):
        with patch("torch.distributed.get_world_size", return_value=4):
            self.assertEqual(self.params(2, [[0, 1], [2, 3]]).distribution_members(), [0, 1, 2, 3])

    @patch.dict(os.environ, {}, clear=True)
    def test_a_rank_in_no_discovered_group_raises(self):
        with self.assertRaises(RuntimeError):
            self.params(9, [[0, 1]]).distribution_members()


class Job:
    """A fake job seen from my_rank, whose readings arrive through the discovery group."""

    def __init__(self, free_by_rank, my_rank, groups_by_ranks):
        self.free_by_rank = list(free_by_rank)
        self.my_rank = my_rank
        self.groups_by_ranks = groups_by_ranks
        self.discovery = MagicMock(name="discovery_group")
        self.events = MagicMock()

    def streamer(self, max_chunk=4096):
        streamer = DistributedStreamer()
        streamer.params.max_chunk = max_chunk
        streamer.params.my_global_rank = self.my_rank
        streamer.params.groups_by_ranks = self.groups_by_ranks
        streamer.distributed_streamer.create_group = self.events.create_group
        streamer.distributed_streamer.release_group = self.events.release_group
        streamer.distributed_streamer.abandon_builder = self.events.abandon_builder
        return streamer

    @contextlib.contextmanager
    def patched(self, own_reading=None):
        def all_gather(readings, mine, group=None):
            self.events.all_gather(group, mine.device.type)
            for rank, reading in enumerate(readings):
                reading.fill_(int(mine.item()) if rank == self.my_rank else self.free_by_rank[rank])

        if own_reading is None:
            own = patch.object(DistributedStreamer, "get_device_free_memory",
                               return_value=self.free_by_rank[self.my_rank])
        else:
            own = patch.object(DistributedStreamer, "get_device_free_memory", side_effect=own_reading)
        with patch.object(module, "can_measure_device_memory", return_value=True), \
                patch.object(module, "_group_cache", {("discovery",): self.discovery}), \
                patch.object(module, "_caches_for_this_job", return_value=None), \
                patch.object(module, "_distribution_is_lost", return_value=False), \
                patch("torch.distributed.is_initialized", return_value=True), \
                patch("torch.distributed.get_world_size", return_value=len(self.free_by_rank)), \
                patch("torch.distributed.get_backend_config", return_value="cuda:nccl"), \
                patch("torch.distributed.all_gather", side_effect=all_gather), \
                patch("torch.distributed.all_reduce",
                      side_effect=AssertionError("a collective on the distribution group")), \
                own:
            yield


class TestFreeMemoryBeforeTheGroup(unittest.TestCase):
    def test_it_is_the_smallest_reading_in_this_ranks_group(self):
        job = Job([50, 40, 90, 70], my_rank=2, groups_by_ranks=[[0, 1], [2, 3]])
        with job.patched():
            self.assertEqual(job.streamer().agree_free_memory_before_the_group("cuda:2"), 70)

    @patch.dict(os.environ, {"RUNAI_STREAMER_DIST_GLOBAL": "1"})
    def test_global_distribution_takes_every_reading(self):
        job = Job([50, 40, 90, 70], my_rank=2, groups_by_ranks=[[0, 1], [2, 3]])
        with job.patched():
            self.assertEqual(job.streamer().agree_free_memory_before_the_group("cuda:2"), 40)

    def test_one_gather_over_the_discovery_group_on_the_cpu_and_no_group(self):
        job = Job([50, 40], my_rank=0, groups_by_ranks=[[0, 1]])
        with job.patched():
            job.streamer().agree_free_memory_before_the_group("cuda:0")
        self.assertEqual(job.events.mock_calls, [call.all_gather(job.discovery, "cpu")])

    def test_a_rank_that_cannot_read_fails_its_own_group_only(self):
        other_node = Job([50, -1, 90, 70], my_rank=2, groups_by_ranks=[[0, 1], [2, 3]])
        with other_node.patched():
            self.assertEqual(other_node.streamer().agree_free_memory_before_the_group("cuda:2"), 70)

        same_node = Job([50, 40, 90, 70], my_rank=1, groups_by_ranks=[[0, 1], [2, 3]])
        with same_node.patched(own_reading=RuntimeError("no mem_get_info")):
            with self.assertRaises(RuntimeError):
                same_node.streamer().agree_free_memory_before_the_group("cuda:1")

    def test_a_failed_gather_loses_distribution(self):
        job = Job([50, 40], my_rank=0, groups_by_ranks=[[0, 1]])
        with job.patched(), \
                patch("torch.distributed.all_gather", side_effect=RuntimeError("peer gone")), \
                patch.object(module, "_lose_distribution") as lose:
            with self.assertRaises(RuntimeError):
                job.streamer().agree_free_memory_before_the_group("cuda:0")
        lose.assert_called_once_with()


class TestTheDecisionLeavesTheGroupToTheBuilder(unittest.TestCase):
    """Every rank's builder creates every node's group, so the decision creates none."""

    def setUp(self):
        patcher = patch.dict(os.environ, {"RUNAI_STREAMER_DIST": "1", MIN_BYTESIZE_ENV: "0"})
        patcher.start()
        self.addCleanup(patcher.stop)
        self.required = dist_device_bytes_required(4096, EMPTY_REQUEST_ROWS)

    def decide(self, free_by_rank, my_rank=0, groups_by_ranks=None):
        job = Job(free_by_rank, my_rank, groups_by_ranks or [list(range(len(free_by_rank)))])
        streamer = job.streamer()
        with job.patched():
            streamer.set_is_distributed(True, "cuda:1", defer_group=True)
        return streamer, job

    def test_enough_memory_distributes_and_creates_no_group(self):
        streamer, job = self.decide([self.required + 5, self.required])
        self.assertTrue(streamer.is_distributed)
        self.assertEqual(streamer.params.min_device_free_memory, self.required)
        self.assertEqual(streamer.params.distribution_backend, "nccl")
        job.events.create_group.assert_not_called()

    def test_a_node_that_falls_back_creates_no_group_either(self):
        streamer, job = self.decide([10 ** 12, 10 ** 12, 10 ** 12, self.required - 1],
                                    my_rank=2, groups_by_ranks=[[0, 1], [2, 3]])
        self.assertFalse(streamer.is_distributed)
        job.events.create_group.assert_not_called()
        job.events.abandon_builder.assert_not_called()

    def test_a_group_that_cannot_read_its_memory_raises_without_a_group(self):
        job = Job([50, 40], my_rank=1, groups_by_ranks=[[0, 1]])
        streamer = job.streamer()
        with job.patched(own_reading=RuntimeError("no mem_get_info")):
            with self.assertRaises(RuntimeError):
                streamer.set_is_distributed(True, "cuda:1", defer_group=True)
        job.events.create_group.assert_not_called()

    def test_a_lost_vote_falls_back_and_gives_up_the_build(self):
        job = Job([50, 40], my_rank=0, groups_by_ranks=[[0, 1]])
        streamer = job.streamer()
        lost = []
        with job.patched(), \
                patch("torch.distributed.all_gather", side_effect=RuntimeError("peer gone")), \
                patch.object(module, "_lose_distribution", side_effect=lambda: lost.append(True)), \
                patch.object(module, "_distribution_is_lost", side_effect=lambda: bool(lost)):
            streamer.set_is_distributed(True, "cuda:1", defer_group=True)
        self.assertFalse(streamer.is_distributed)
        job.events.create_group.assert_not_called()
        job.events.abandon_builder.assert_called_once_with()


def inner_params():
    params = _distributedStreamerParams()
    params.my_global_rank = 1
    params.groups_by_ranks = [[0, 1]]
    params.num_processes_on_node = 2
    params.max_chunk = 8
    return params


class TestTheInnerStreamLeavesTheGroupToGetChunks(unittest.TestCase):
    """The share is dispatched, and the group is left for get_chunks to take."""

    def stream(self, overlap=True, share_is_empty=False):
        events = self.events = MagicMock()
        request = FileChunks(id=0, path="m.safetensors", offsets=[0], sizes=[8])
        streamer = _distributedStreamer(MagicMock())
        streamer.file_streamer.stream_files = events.read
        self.params = inner_params()

        span = MagicMock()
        span.partition = [] if share_is_empty else [(request, {})]
        span.total_chunks = 1
        span.sizes_by_rank = [0, 8]

        def create_group(self, params):
            events.create_group()
            self.distribution_group = MagicMock(name="distribution_group")

        fake_dist = MagicMock()
        fake_dist.get_rank.side_effect = lambda group=None: 1
        fake_dist.get_world_size.return_value = 2

        with patch.dict(os.environ, {"RUNAI_STREAMER_DIST_GLOBAL": "0"}), \
                patch.object(module, "dist", fake_dist), \
                patch.object(module, "partition_for_rank", return_value=span) as cut, \
                patch.object(module, "agreed_slot_shape", return_value=None), \
                patch.object(module, "device_support", return_value=None), \
                patch.object(module, "log_partition_info"), \
                patch.object(module, "log_rank_span_info"), \
                patch.object(_distributedStreamer, "create_group", create_group), \
                patch.object(_distributedStreamer, "check_the_group_agreed",
                             lambda self: events.agree()), \
                patch.object(_distributedStreamer, "rank_memory_limit", lambda self: None):
            streamer.stream_files([request], None, "cpu", self.params, owned=True, overlap=overlap)
            self.cut = cut
        return streamer, [name for name, _, _ in events.mock_calls]

    def test_the_reads_are_dispatched_and_the_group_is_left_for_get_chunks(self):
        streamer, order = self.stream()
        self.assertEqual(order, ["read"])
        self.assertIs(streamer._join_params, self.params)
        self.assertTrue(streamer.reading_from_storage)
        self.assertEqual((self.cut.call_args.args[1], self.cut.call_args.args[2]), (2, 1),
                         "the share was not cut for the position the group gives this rank")

    def test_without_the_flag_the_group_comes_first(self):
        streamer, order = self.stream(overlap=False)
        self.assertEqual(order, ["create_group", "agree", "read"])
        self.assertIsNone(streamer._join_params)

    def test_a_rank_with_nothing_to_read_still_leaves_the_group_for_get_chunks(self):
        streamer, order = self.stream(share_is_empty=True)
        self.assertEqual(order, [])
        self.assertIs(streamer._join_params, self.params)
        self.assertFalse(streamer.reading_from_storage)


class TestJoinGroup(unittest.TestCase):
    def streamer(self):
        streamer = _distributedStreamer(MagicMock())
        streamer.group_size, streamer.rank = 2, 1
        streamer.reading_from_storage = True
        self.events = MagicMock()
        return streamer

    @contextlib.contextmanager
    def patched(self, group_rank=1):
        def create_group(streamer, params):
            self.events.create_group()
            streamer.distribution_group = MagicMock(name="created")

        fake_dist = MagicMock()
        fake_dist.get_rank.side_effect = lambda group=None: 1 if group is None else group_rank
        fake_dist.get_world_size.return_value = 2
        with patch.object(module, "dist", fake_dist), \
                patch.object(_distributedStreamer, "create_group", create_group), \
                patch.object(_distributedStreamer, "check_the_group_agreed",
                             lambda streamer: self.events.agree()):
            yield

    def test_it_takes_the_group_built_ahead(self):
        streamer = self.streamer()
        builder = streamer.builder = MagicMock()
        builder.adopt.side_effect = lambda target: setattr(target, "distribution_group", "built")
        with self.patched():
            streamer.join_group(_distributedStreamerParams())
        builder.adopt.assert_called_once_with(streamer)
        self.assertIsNone(streamer.builder)
        self.assertEqual(streamer.distribution_group, "built")
        self.assertEqual([name for name, _, _ in self.events.mock_calls], ["agree"])

    def test_without_a_builder_it_creates_the_group(self):
        streamer = self.streamer()
        with self.patched():
            streamer.join_group(_distributedStreamerParams())
        self.assertEqual([name for name, _, _ in self.events.mock_calls], ["create_group", "agree"])

    def test_a_group_that_places_this_rank_elsewhere_is_refused_after_the_reads_drain(self):
        streamer = self.streamer()
        with self.patched(group_rank=0), self.assertRaises(RuntimeError):
            streamer.join_group(_distributedStreamerParams())
        streamer.file_streamer.drain_live_submissions.assert_called_once_with()
        self.assertEqual([name for name, _, _ in self.events.mock_calls], ["create_group"])

    def test_a_failed_join_marks_the_stream_failed(self):
        streamer = self.streamer()
        streamer.builder = MagicMock()
        streamer.builder.adopt.side_effect = RuntimeError("timed out")
        with self.patched(), self.assertRaises(RuntimeError):
            streamer.join_group(_distributedStreamerParams())
        streamer.file_streamer.drain_live_submissions.assert_called_once_with()
        self.assertTrue(streamer.is_error, "the exit must not run a barrier on this group")
        self.assertFalse(streamer.reading_from_storage)


def builder_params(backend):
    params = _distributedStreamerParams()
    params.distribution_backend = backend
    return params


class TestTheGroupBuilder(unittest.TestCase):
    def setUp(self):
        self.events = []
        self.threads = []
        self.group = MagicMock(name="distribution_group")
        for name in ("_group_cache", "_abandoned_builds"):
            patcher = patch.object(module, name, {} if name == "_group_cache" else [])
            patcher.start()
            self.addCleanup(patcher.stop)

    def create_group(self, hold=None):
        test = self

        def create_group(streamer, params):
            test.threads.append(threading.current_thread())
            if hold is not None:
                hold.wait(10)
            test.events.append("create_group")
            streamer.distribution_group = test.group
            streamer.group_is_cached = params.distribution_backend == "gloo"
            streamer.group_job = "job"
            return test.group
        return create_group

    def all_reduce(self, tensor, group=None):
        self.events.append(("all_reduce", group))

    @contextlib.contextmanager
    def patched(self, hold=None, all_reduce=None):
        with patch.object(_distributedStreamer, "create_group", self.create_group(hold)), \
                patch.object(module.dist, "all_reduce", side_effect=all_reduce or self.all_reduce):
            yield

    def test_it_builds_on_a_thread_of_its_own_after_the_wait_then_builds_the_communicator(self):
        target = _distributedStreamer(MagicMock())
        with self.patched():
            builder = _GroupBuilder(builder_params("nccl"), torch.device("cpu"),
                                    before=lambda: self.events.append("before"))
            builder.adopt(target)
        self.assertEqual(self.events, ["before", "create_group", ("all_reduce", self.group)])
        self.assertIsNot(self.threads[0], threading.current_thread())
        self.assertIs(target.distribution_group, self.group)
        self.assertEqual(target.group_job, "job")
        self.assertIsNone(builder._streamer.distribution_group, "the group has one holder")

    def test_a_gloo_group_has_no_communicator_to_build(self):
        target = _distributedStreamer(MagicMock())
        with self.patched():
            _GroupBuilder(builder_params("gloo"), torch.device("cpu")).adopt(target)
        self.assertEqual(self.events, ["create_group"])

    def test_a_failed_wait_does_not_stop_the_build(self):
        def failing():
            raise RuntimeError("the library went away")

        target = _distributedStreamer(MagicMock())
        with self.patched():
            _GroupBuilder(builder_params("gloo"), torch.device("cpu"), before=failing).adopt(target)
        self.assertIs(target.distribution_group, self.group)

    def test_adopt_hands_over_the_group_and_raises_what_the_build_raised(self):
        target = _distributedStreamer(MagicMock())
        with self.patched(all_reduce=RuntimeError("the first collective timed out")):
            builder = _GroupBuilder(builder_params("nccl"), torch.device("cpu"))
            with self.assertRaisesRegex(RuntimeError, "timed out"):
                builder.adopt(target)
        self.assertIs(target.distribution_group, self.group, "the exit poisons and releases it")

    def test_its_failure_is_known_once_it_has_ended(self):
        hold = threading.Event()
        with self.patched(hold=hold, all_reduce=RuntimeError("the first collective timed out")):
            builder = _GroupBuilder(builder_params("nccl"), torch.device("cpu"))
            self.assertIsNone(builder.failure(), "still building")
            hold.set()
            builder.wait()
            self.assertRegex(str(builder.failure()), "timed out")
        with self.patched():
            builder = _GroupBuilder(builder_params("gloo"), torch.device("cpu"))
            builder.wait()
            self.assertIsNone(builder.failure())

    def test_abandoning_a_build_in_progress_leaves_the_thread_to_retire_its_group(self):
        hold = threading.Event()
        with self.patched(hold=hold), \
                patch("torch.distributed.destroy_process_group") as destroy:
            builder = _GroupBuilder(builder_params("nccl"), torch.device("cpu"))
            builder.abandon()
            self.assertFalse(builder.done())
            self.assertEqual(module._abandoned_builds, [builder], "the next load waits for it")
            hold.set()
            builder.wait()
        destroy.assert_not_called()
        self.assertIn(self.group, module._group_cache[("retired",)])
        self.assertIsNone(builder._streamer.distribution_group)

    def test_abandoning_a_finished_build_releases_its_group(self):
        with self.patched(), \
                patch.object(_distributedStreamer, "release_group") as release:
            builder = _GroupBuilder(builder_params("nccl"), torch.device("cpu"))
            builder.wait()
            builder.abandon()
        release.assert_called_once_with(poisoned=True)
        self.assertEqual(module._abandoned_builds, [], "nothing is left to wait for")

    def test_abandon_returns_only_once_the_wait_has(self):
        """The wait asks the library, whose handle the context's exit ends right after."""
        waiting = threading.Event()
        release = threading.Event()

        def before():
            waiting.set()
            release.wait(10)
            self.events.append("waited")

        with self.patched():
            builder = _GroupBuilder(builder_params("gloo"), torch.device("cpu"), before=before)
            waiting.wait(10)
            abandoning = threading.Thread(target=lambda: (builder.abandon(), self.events.append("abandoned")))
            abandoning.start()
            abandoning.join(0.2)
            self.assertTrue(abandoning.is_alive())
            release.set()
            abandoning.join(10)
            builder.wait()
        self.assertLess(self.events.index("waited"), self.events.index("abandoned"))


class TestTheExitTakesTheBuild(unittest.TestCase):
    def test_a_clean_exit_takes_the_group_and_meets_the_peers(self):
        streamer = _distributedStreamer(MagicMock())
        builder = streamer.builder = MagicMock()
        builder.adopt.side_effect = lambda target: setattr(target, "distribution_group", "built")
        with patch("torch.distributed.barrier") as barrier, \
                patch.object(_distributedStreamer, "release_group") as release:
            streamer.__exit__(None, None, None)
        builder.adopt.assert_called_once_with(streamer)
        barrier.assert_called_once_with(group="built")
        release.assert_called_once_with(poisoned=False)

    def test_a_failed_build_is_released_without_a_barrier(self):
        streamer = _distributedStreamer(MagicMock())
        builder = streamer.builder = MagicMock()

        def adopt(target):
            target.distribution_group = "built"
            raise RuntimeError("the first collective timed out")

        builder.adopt.side_effect = adopt
        with patch("torch.distributed.barrier") as barrier, \
                patch.object(_distributedStreamer, "release_group") as release:
            streamer.__exit__(None, None, None)
        barrier.assert_not_called()
        release.assert_called_once_with(poisoned=True)

    def test_a_failing_exit_does_not_wait_for_a_build_in_progress(self):
        streamer = _distributedStreamer(MagicMock())
        builder = streamer.builder = MagicMock()
        builder.done.return_value = False
        streamer.__exit__(RuntimeError, RuntimeError("load failed"), None)
        builder.abandon.assert_called_once_with()
        builder.adopt.assert_not_called()


class TestTheNextLoadWaitsForAnAbandonedBuild(unittest.TestCase):
    """A failed load can leave its group build running. Every rank must create its groups in the same
    order, so the next load runs its first collective only once that build has ended."""

    def setUp(self):
        self.events = []
        self.hold = threading.Event()

        def create_group(streamer, params):
            self.hold.wait(10)
            self.events.append("the abandoned build created its group")
            streamer.distribution_group = MagicMock(name="abandoned_group")
            return streamer.distribution_group

        for target, name, value in ((module, "_group_cache", {}), (module, "_abandoned_builds", []),
                                    (_distributedStreamer, "create_group", create_group),
                                    (_distributedStreamerParams, "discover_local_ranks",
                                     lambda params: self.events.append("the next load discovered its ranks"))):
            patcher = patch.object(target, name, value)
            patcher.start()
            self.addCleanup(patcher.stop)

    def abandoned_build(self):
        build = _GroupBuilder(builder_params("gloo"), torch.device("cpu"))
        build.abandon()
        # Cleanups run last first: the hold is let go before the build is waited for.
        self.addCleanup(build.wait)
        self.addCleanup(self.hold.set)
        return build

    def assert_waits_for_the_build(self, load):
        build = self.abandoned_build()
        loading = threading.Thread(target=load)
        loading.start()
        loading.join(0.2)
        self.assertTrue(loading.is_alive(), "the next load waits for the build")
        self.hold.set()
        loading.join(10)
        self.assertFalse(loading.is_alive())
        self.assertTrue(build.done())
        self.assertEqual(module._abandoned_builds, [])

    def test_the_next_load_discovers_its_ranks_once_the_build_has_ended(self):
        self.assert_waits_for_the_build(lambda: _distributedStreamerParams().set_layout(True))
        self.assertEqual(self.events, ["the abandoned build created its group",
                                       "the next load discovered its ranks"])

    @patch.dict(os.environ, {OVERLAP: "1"})
    def test_the_next_build_starts_once_the_abandoned_one_has_ended(self):
        streamer = DistributedStreamer()
        streamer.distribution_backend_for = MagicMock(return_value="gloo")
        with patch.object(module, "_GroupBuilder",
                          side_effect=lambda *args: self.events.append("the next build started")):
            self.assert_waits_for_the_build(lambda: streamer.start_group("cpu"))
        self.assertEqual(self.events, ["the abandoned build created its group",
                                       "the next load discovered its ranks", "the next build started"])

    def test_a_load_without_discovery_runs_no_collective_and_does_not_wait(self):
        build = self.abandoned_build()
        _distributedStreamerParams().set_layout(False)
        self.assertFalse(build.done())

    def test_once_distribution_is_lost_nothing_waits(self):
        build = self.abandoned_build()
        with patch.object(module, "_distribution_is_lost", return_value=True):
            _distributedStreamerParams().set_layout(True)
        self.assertFalse(build.done())
        self.assertEqual(module._abandoned_builds, [build], "a new job still waits for it")
        self.assertEqual(self.events, ["the next load discovered its ranks"])


class TestStartGroup(unittest.TestCase):
    def setUp(self):
        environment = patch.dict(os.environ, {OVERLAP: "1"})
        environment.start()
        self.addCleanup(environment.stop)

        self.streamer = DistributedStreamer()
        self.streamer.params.set_layout = MagicMock()
        self.streamer.params.my_global_rank = 3
        self.streamer.params.groups_by_ranks = [[2, 3]]
        self.streamer.distribution_backend_for = MagicMock(return_value="nccl")
        self.streamer.file_streamer.prepin_wait = MagicMock(return_value=True)

        for name, value in (("_GroupBuilder", MagicMock(name="builder")),
                            ("resolve_device", MagicMock(return_value="cuda:3"))):
            patcher = patch.object(module, name, value)
            patcher.start()
            self.addCleanup(patcher.stop)

    def test_it_starts_once_with_a_copy_of_the_params_that_names_the_backend(self):
        self.streamer.start_group("cuda")
        self.streamer.start_group("cuda")

        module._GroupBuilder.assert_called_once()
        params, device, before = module._GroupBuilder.call_args.args
        self.assertIsNot(params, self.streamer.params)
        self.assertEqual((params.distribution_backend, params.my_global_rank, params.groups_by_ranks),
                         ("nccl", 3, [[2, 3]]))
        self.assertEqual(device, "cuda:3")
        self.assertIsNone(before)
        self.streamer.params.set_layout.assert_called_once_with(True)

    def test_neither_the_build_nor_a_prefill_resets_what_the_request_set(self):
        """stream_files sets the request's sizes first; the staging buffers are cut from them."""
        del self.streamer.params.set_layout
        self.streamer.params.max_chunk, self.streamer.params.metadata_rows = 512, 9
        with patch.object(module._distributedStreamerParams, "find_local_ranks",
                          return_value=(2, 3, [[2, 3]])), \
                patch.dict(os.environ, {"RUNAI_STREAMER_PREPIN": "1"}):
            self.streamer.start_group("cuda")
            self.streamer.prepin(["/m"], 10, "cuda", True)
        module._GroupBuilder.assert_called_once()
        self.assertEqual((self.streamer.params.max_chunk, self.streamer.params.metadata_rows), (512, 9))

    def test_the_build_waits_for_the_pins_prepare_started(self):
        self.streamer._pins_before_group = True
        self.streamer.start_group("cuda")
        before = module._GroupBuilder.call_args.args[2]
        before()
        self.streamer.file_streamer.prepin_wait.assert_called_once_with(PREPIN_WAIT_SECONDS)

    def test_nothing_is_built_without_the_flag(self):
        with patch.dict(os.environ, {OVERLAP: "0"}):
            self.streamer.start_group("cuda")
        module._GroupBuilder.assert_not_called()
        self.streamer.params.set_layout.assert_not_called()

    def test_nothing_is_built_where_the_load_would_stream_plainly(self):
        self.streamer.distribution_backend_for.return_value = None
        self.streamer.start_group("cuda")
        module._GroupBuilder.assert_not_called()

    def test_a_held_group_is_not_built_again(self):
        with patch.object(_distributedStreamer, "holds_group", return_value=True):
            self.streamer.start_group("cuda")
        module._GroupBuilder.assert_not_called()

    def test_a_failed_discovery_builds_nothing_and_raises_nothing(self):
        self.streamer.params.set_layout.side_effect = RuntimeError("no gloo")
        self.streamer.start_group("cuda")
        module._GroupBuilder.assert_not_called()


class TestPrepare(unittest.TestCase):
    PATHS = ["/model/a.safetensors"]

    def setUp(self):
        environment = patch.dict(os.environ, {"RUNAI_STREAMER_PREPIN": "1"})
        environment.start()
        self.addCleanup(environment.stop)
        os.environ.pop(ORDER, None)
        self.streamer = DistributedStreamer()
        self.streamer.prepin = MagicMock(return_value=True)
        self.streamer.start_group = MagicMock()

    def test_before_pins_now_and_has_the_group_wait_for_the_pins(self):
        self.streamer.prepare("cuda", (self.PATHS, 100))
        self.streamer.prepin.assert_called_once_with(self.PATHS, 100, "cuda", True)
        self.assertTrue(self.streamer._pins_before_group)
        self.assertIsNone(self.streamer._prepin_pending)
        self.streamer.start_group.assert_called_once_with("cuda")

    def test_a_prefill_the_library_refused_holds_nothing_up(self):
        self.streamer.prepin.return_value = False
        self.streamer.prepare("cuda", (self.PATHS, 100))
        self.assertFalse(self.streamer._pins_before_group)

    def test_with_and_after_leave_the_prefill_for_the_stream(self):
        for order in ("with", "after"):
            with self.subTest(order=order), patch.dict(os.environ, {ORDER: order}):
                self.streamer.prepare("cuda", (self.PATHS, 100))
                self.streamer.prepin.assert_not_called()
                self.assertEqual(self.streamer._prepin_pending, (order, self.PATHS, 100))
                self.assertFalse(self.streamer._pins_before_group)

    def test_no_prefill_still_starts_the_group(self):
        self.streamer._prepin_pending = ("with", self.PATHS, 1)
        self.streamer.prepare("cuda", None)
        self.streamer.prepin.assert_not_called()
        self.assertIsNone(self.streamer._prepin_pending, "a pending prefill of an earlier load")
        self.streamer.start_group.assert_called_once_with("cuda")

    def test_with_prepin_off_nothing_is_pinned(self):
        with patch.dict(os.environ, {"RUNAI_STREAMER_PREPIN": "0"}):
            self.streamer.prepare("cuda", (self.PATHS, 100))
        self.streamer.prepin.assert_not_called()
        self.assertIsNone(self.streamer._prepin_pending)


class TestTheOuterStream(unittest.TestCase):
    def streamer(self, distributes=True):
        streamer = DistributedStreamer()
        events = MagicMock()
        file_streamer = MagicMock()
        file_streamer.stream_files = events.plain_read
        file_streamer.requests_iterator = None
        streamer.file_streamer = file_streamer
        streamer.distributed_streamer.file_streamer = file_streamer
        streamer.distributed_streamer.stream_files = events.distributed_read
        streamer.distributed_streamer.create_group = events.create_group
        streamer.distributed_streamer.release_group = events.release_group
        streamer.distributed_streamer.abandon_builder = events.abandon_builder
        streamer.distributed_streamer.wait_for_builder = events.wait_for_builder
        streamer.params.set_params = MagicMock()
        streamer.start_group = events.start_group
        streamer.prepin = events.prepin
        streamer._wait_for_pins = events.wait_for_pins

        def decide(is_distributed, device, defer_group=False):
            events.decide(defer_group)
            streamer.is_distributed = distributes

        streamer.set_is_distributed = decide
        return streamer, events

    @staticmethod
    def names(events):
        return [name for name, _, _ in events.mock_calls]

    @patch.dict(os.environ, {OVERLAP: "1"})
    def test_the_flag_starts_the_build_and_leaves_the_group_to_it(self):
        streamer, events = self.streamer()
        streamer.stream_files([], None, "cpu", True)
        self.assertEqual(self.names(events), ["start_group", "decide", "distributed_read"])
        events.decide.assert_called_once_with(True)
        self.assertTrue(events.distributed_read.call_args.kwargs["overlap"])
        self.assertEqual(streamer._plain_request, ([], None, "cpu", True, None, None))

    @patch.dict(os.environ, {OVERLAP: "1"})
    def test_a_node_that_fell_back_reads_plainly_and_creates_no_group(self):
        streamer, events = self.streamer(distributes=False)
        streamer.stream_files([], None, "cpu", True)
        self.assertEqual(self.names(events), ["start_group", "decide", "plain_read"])

    @staticmethod
    def building(streamer, failure=None):
        """A build under way, or one that ended with `failure`."""
        streamer.distributed_streamer.builder = MagicMock(name="builder")
        streamer.distributed_streamer.builder.failure.return_value = failure

    @patch.dict(os.environ, {OVERLAP: "1"})
    def test_a_failure_of_the_reads_is_raised_even_where_distribution_is_lost(self):
        """The build can lose distribution for the job while the reads fail for a reason of their own."""
        streamer, events = self.streamer()
        self.building(streamer)
        events.distributed_read.side_effect = RuntimeError("the ring could not be built")
        with patch.object(module, "_distribution_is_lost", return_value=True):
            with self.assertRaisesRegex(RuntimeError, "the ring could not be built") as raised:
                streamer.stream_files([], None, "cpu", True, owned=False)
        self.assertIsNone(raised.exception.__cause__)
        events.plain_read.assert_not_called()
        events.abandon_builder.assert_not_called()
        events.release_group.assert_not_called()

    @patch.dict(os.environ, {OVERLAP: "1"})
    def test_a_build_that_failed_as_well_is_chained_to_the_failure_of_the_reads(self):
        streamer, events = self.streamer()
        build_failure = RuntimeError("the group could not be created")
        self.building(streamer, build_failure)
        events.distributed_read.side_effect = RuntimeError("the ring could not be built")
        with patch.object(module, "_distribution_is_lost", return_value=True):
            with self.assertRaisesRegex(RuntimeError, "the ring could not be built") as raised:
                streamer.stream_files([], None, "cpu", True)
        self.assertIs(raised.exception.__cause__, build_failure)
        events.plain_read.assert_not_called()

    @patch.dict(os.environ, {OVERLAP: "1"})
    def test_a_failure_with_a_cause_of_its_own_keeps_it_and_the_failed_build_is_logged(self):
        streamer, events = self.streamer()
        self.building(streamer, RuntimeError("the group could not be created"))
        own_cause = MemoryError("out of device memory")
        reads_failure = RuntimeError("the ring could not be built")
        reads_failure.__cause__ = own_cause
        events.distributed_read.side_effect = reads_failure
        with self.assertLogs(module.logger, level="WARNING") as logs, \
                self.assertRaises(RuntimeError) as raised:
            streamer.stream_files([], None, "cpu", True)
        self.assertIs(raised.exception, reads_failure)
        self.assertIs(raised.exception.__cause__, own_cause)
        self.assertIn("the group could not be created", "\n".join(logs.output))
        events.plain_read.assert_not_called()

    @patch.dict(os.environ, {OVERLAP: "1"})
    def test_any_other_failure_after_dispatch_is_raised(self):
        streamer, events = self.streamer()
        events.distributed_read.side_effect = RuntimeError("the slot sizes differ")
        with patch.object(module, "_distribution_is_lost", return_value=False):
            with self.assertRaises(RuntimeError):
                streamer.stream_files([], None, "cpu", True)
        events.plain_read.assert_not_called()

    @patch.dict(os.environ, {}, clear=True)
    def test_without_the_flag_the_group_waits_for_the_pins_and_a_failure_is_raised(self):
        streamer, events = self.streamer()
        events.distributed_read.side_effect = RuntimeError("broadcast timed out")
        with patch.object(module, "_distribution_is_lost", return_value=True):
            with self.assertRaises(RuntimeError):
                streamer.stream_files([], None, "cpu", True)
        self.assertEqual(self.names(events),
                         ["start_group", "wait_for_pins", "decide", "create_group", "distributed_read"])
        events.decide.assert_called_once_with(False)
        events.plain_read.assert_not_called()
        self.assertIsNone(streamer._plain_request)

    @patch.dict(os.environ, {}, clear=True)
    def test_a_prefill_left_with_the_stream_runs_first(self):
        streamer, events = self.streamer()
        streamer._prepin_pending = ("with", ["/m"], 10)
        streamer.stream_files([], None, "cuda:0", True)
        self.assertEqual(self.names(events)[0], "prepin")
        events.prepin.assert_called_once_with(["/m"], 10, "cuda:0", True)

    @patch.dict(os.environ, {OVERLAP: "1"})
    def test_a_prefill_left_for_after_runs_once_the_group_is_built(self):
        streamer, events = self.streamer()
        streamer._prepin_pending = ("after", ["/m"], 10)
        streamer.stream_files([], None, "cuda:0", True)
        self.assertEqual(self.names(events),
                         ["start_group", "decide", "wait_for_builder", "prepin", "distributed_read"])

    @patch.dict(os.environ, {}, clear=True)
    def test_the_header_reads_leave_the_prefill_alone(self):
        streamer, events = self.streamer(distributes=False)
        streamer._prepin_pending = ("after", ["/m"], 10)
        streamer.stream_files([], None, "cpu", False)
        events.prepin.assert_not_called()
        events.start_group.assert_not_called()
        self.assertEqual(streamer._prepin_pending, ("after", ["/m"], 10))


class FakeSource:
    def __init__(self, fills, reads=None):
        self.fills = list(fills)
        self.closed = False
        self.released = []
        self.ahead = []
        self.settled = 0
        # How many polls each read release_ahead() starts takes to finish.
        self.reads = reads

    def next_slot(self):
        return self.fills.pop(0) if self.fills else None

    def release(self, filled, done=None):
        self.released.append(filled)

    def release_ahead(self, filled, done=None):
        self.ahead.append(filled)
        self.polls_left = 0 if self.reads is None else self.reads

    def wait_ahead(self, timeout=None):
        self.polls_left -= 1
        return self.polls_left < 0

    def settle(self):
        self.settled += 1

    def close(self):
        self.closed = True


class FakeBuilder:
    """A group build that finishes once it has been asked `polls_left` times."""

    def __init__(self, polls_left):
        self.polls_left = polls_left

    def done(self):
        self.polls_left -= 1
        return self.polls_left < 0

    def adopt(self, streamer):
        pass


ROWS = [SlotRange(4, 0, 0, 3), SlotRange(4, 1, 3, 2)]


def early_fill(first=0):
    rows = [SlotRange(4, first, 0, 3), SlotRange(4, first + 1, 3, 2)]
    return Filled(memory=torch.arange(5, dtype=torch.uint8), ranges=rows)


class TestTheFirstSlotIsHandedOverBeforeTheGroup(unittest.TestCase):
    """get_chunks under the flag: this rank's first slot goes to the caller, then the group is
    taken, then the slot is sent in its turn without going to the caller again."""

    def streamer(self, sends_directly, reading=True):
        streamer = _distributedStreamer(MagicMock())
        streamer.device = torch.device("cpu")
        streamer.max_chunk = 8
        streamer.metadata_rows = 4
        streamer.slot_shape = (8, 2)
        streamer.sends_directly = sends_directly
        streamer.predicted = [[ROWS]] if sends_directly else None
        streamer.reading_from_storage = reading
        streamer.total_chunks_to_read = 2
        streamer.owned = True
        streamer._join_params = _distributedStreamerParams()
        self.events = []
        self.source = FakeSource([early_fill()] if reading else [])
        return streamer

    @contextlib.contextmanager
    def patched(self, join=None, predicted_raises=None):
        staging = (torch.zeros(16, dtype=torch.uint8), torch.zeros(16, dtype=torch.uint8),
                   torch.zeros(4, 4, dtype=torch.int64), torch.zeros(4, 4, dtype=torch.int64))

        def joined(streamer, params, settle=None):
            self.events.append("join")
            self.settle_at_join = settle
            if join is not None:
                raise join

        def predicted(streamer, source, received, send_stream, outstanding, early):
            self.events.append(("predicted", tuple(early), tuple(outstanding)))
            if predicted_raises is not None:
                raise predicted_raises
            return iter(())

        def broadcast(streamer, chunks_to_read, *args, yield_own=True):
            self.events.append(("broadcast", yield_own))
            chunks_to_read[0] = 0
            return iter(())

        with patch.object(module, "allocate_dist_staging", return_value=staging), \
                patch.object(module, "DirectDistributionSource", return_value=self.source), \
                patch.object(module, "StagedDistributionSource", return_value=self.source), \
                patch.object(module, "device_support", return_value=None), \
                patch.object(_distributedStreamer, "join_group", joined), \
                patch.object(_distributedStreamer, "stream_predicted", predicted), \
                patch.object(_distributedStreamer, "broadcast", broadcast):
            yield

    def consume(self, streamer):
        for file_id, index, tensor in streamer.get_chunks():
            self.events.append(("tensor", file_id, index, bytes(tensor.tolist())))

    def test_direct_the_slot_reaches_the_caller_before_the_group_and_the_send_after(self):
        streamer = self.streamer(sends_directly=True)
        early = self.source.fills[0]
        with self.patched():
            self.consume(streamer)
        self.assertEqual(self.events, [("tensor", 4, 0, bytes([0, 1, 2])), ("tensor", 4, 1, bytes([3, 4])),
                                       "join", ("predicted", (early,), (early,))])
        self.assertIsNone(streamer._join_params)

    def test_staged_the_first_round_sends_the_slot_without_handing_it_over_again(self):
        streamer = self.streamer(sends_directly=False)
        with self.patched():
            self.consume(streamer)
        self.assertEqual(self.events, [("tensor", 4, 0, bytes([0, 1, 2])), ("tensor", 4, 1, bytes([3, 4])),
                                       "join", ("broadcast", False)])

    def test_a_rank_with_nothing_to_read_takes_the_group_first(self):
        streamer = self.streamer(sends_directly=True, reading=False)
        with self.patched():
            self.consume(streamer)
        self.assertEqual(self.events, ["join", ("predicted", (), ())])

    def test_a_lost_group_closes_the_source_and_says_what_was_handed_over(self):
        streamer = self.streamer(sends_directly=True)
        with self.patched(join=RuntimeError("group creation timed out")), \
                patch.object(module, "_distribution_is_lost", return_value=True):
            with self.assertRaises(GroupLost) as caught:
                self.consume(streamer)
        self.assertEqual(caught.exception.delivered, {(4, 0), (4, 1)})
        self.assertTrue(self.source.closed)
        self.assertEqual(self.source.released, [], "a release would have the ring read another slot")
        self.assertTrue(streamer.is_error)

    def test_any_other_failure_is_raised_as_it_is(self):
        streamer = self.streamer(sends_directly=False)
        with self.patched(join=RuntimeError("the slot sizes differ")), \
                patch.object(module, "_distribution_is_lost", return_value=False):
            with self.assertRaisesRegex(RuntimeError, "slot sizes differ"):
                self.consume(streamer)
        self.assertTrue(self.source.closed)

    def test_without_the_flag_nothing_comes_before_the_stream(self):
        streamer = self.streamer(sends_directly=False)
        streamer._join_params = None
        with self.patched():
            self.consume(streamer)
        self.assertEqual(self.events, [("broadcast", True)])


class TestOwnSlotsKeepComingWhileTheGroupIsBuilt(unittest.TestCase):
    """While the build runs, a rank keeps handing over its own slots. Each is copied out of the ring
    while the copies allow, and its ring slot is read into again while the copy waits for its turn.
    One that is not copied stays in the ring, as the first slot does under a hold of 1."""

    tensors = TestTheFirstSlotIsHandedOverBeforeTheGroup.consume
    patched = TestTheFirstSlotIsHandedOverBeforeTheGroup.patched

    def streamer(self, fills, copies, builder, reads=None):
        streamer = TestTheFirstSlotIsHandedOverBeforeTheGroup.streamer(self, sends_directly=True)
        streamer.predicted = [[fill.ranges for fill in fills]]
        streamer.builder = builder
        streamer.overlap_copies = copies
        self.source = FakeSource(fills, reads=reads)
        return streamer

    def handed_over(self):
        return [event[2] for event in self.events if event[0] == "tensor"]

    def sent(self):
        """What the predicted loop was given: its early slots, then what was outstanding."""
        (predicted,) = [event for event in self.events if event[0] == "predicted"]
        return predicted[1], predicted[2]

    def assertCopyOf(self, copied, filled):
        self.assertIsNot(copied, filled)
        self.assertIsNot(copied.memory, filled.memory)
        self.assertEqual(copied.ranges, filled.ranges)
        self.assertEqual(copied.memory.tolist(), filled.memory.tolist())

    def test_each_slot_but_the_last_is_copied_and_its_ring_slot_read_into_again(self):
        fills = [early_fill(2 * i) for i in range(5)]
        streamer = self.streamer(fills, copies=3, builder=FakeBuilder(polls_left=10))
        with self.patched():
            self.tensors(streamer)

        self.assertEqual(self.handed_over(), list(range(8)), "four slots of two tensors each")
        self.assertEqual(self.events[8], "join")
        early, outstanding = self.sent()
        for copied, filled in zip(early[:3], fills[:3]):
            self.assertCopyOf(copied, filled)
        self.assertIs(early[3], fills[3])
        self.assertEqual(outstanding, (fills[3],), "only the last is still a ring slot")
        self.assertEqual(self.source.ahead, fills[:3])
        self.assertEqual(self.source.fills, [fills[4]], "the fifth waits for the exchange")

    def test_a_hold_of_one_hands_over_the_first_slot_only_and_copies_nothing(self):
        fills = [early_fill(0), early_fill(2)]
        streamer = self.streamer(fills, copies=0, builder=FakeBuilder(polls_left=10))
        with self.patched():
            self.tensors(streamer)

        self.assertEqual(self.handed_over(), [0, 1])
        self.assertEqual(self.events[2:], ["join", ("predicted", (fills[0],), (fills[0],))])
        self.assertEqual(self.source.ahead, [])

    def test_it_stops_once_the_group_is_built(self):
        fills = [early_fill(2 * i) for i in range(4)]
        streamer = self.streamer(fills, copies=3, builder=FakeBuilder(polls_left=2))
        with self.patched():
            self.tensors(streamer)

        self.assertEqual(self.handed_over(), list(range(4)))
        early, outstanding = self.sent()
        self.assertCopyOf(early[0], fills[0])
        self.assertEqual(early[1:], (fills[1],))
        self.assertEqual(outstanding, (fills[1],))

    def test_a_group_built_while_the_next_slot_is_read_is_taken_without_waiting_for_it(self):
        fills = [early_fill(2 * i) for i in range(3)]
        streamer = self.streamer(fills, copies=3, builder=FakeBuilder(polls_left=3), reads=10)
        with self.patched():
            self.tensors(streamer)

        self.assertEqual(self.handed_over(), [0, 1])
        early, outstanding = self.sent()
        self.assertEqual(len(early), 1)
        self.assertCopyOf(early[0], fills[0])
        self.assertEqual(outstanding, (), "the slot being read goes to the exchange")
        self.assertEqual(self.source.fills, fills[1:])

    def test_it_stops_where_the_stream_ends(self):
        fills = [early_fill(0), early_fill(2)]
        streamer = self.streamer(fills, copies=3, builder=FakeBuilder(polls_left=10))
        with self.patched():
            self.tensors(streamer)

        self.assertEqual(self.handed_over(), list(range(4)))
        early, outstanding = self.sent()
        self.assertEqual(len(early), 2)
        for copied, filled in zip(early, fills):
            self.assertCopyOf(copied, filled)
        self.assertEqual(outstanding, ())

    def test_with_nothing_building_the_group_only_the_first_slot_comes_first(self):
        """join_group then creates the group itself, on this thread, so nothing else is handed over."""
        fills = [early_fill(0), early_fill(2)]
        streamer = self.streamer(fills, copies=3, builder=None)
        with self.patched():
            self.tensors(streamer)

        self.assertEqual(self.handed_over(), [0, 1])
        self.assertEqual(self.events[2:], ["join", ("predicted", (fills[0],), (fills[0],))])
        self.assertEqual(self.source.ahead, [])

    def test_no_room_for_a_copy_keeps_the_slot_in_the_ring(self):
        fills = [early_fill(0), early_fill(2)]
        streamer = self.streamer(fills, copies=3, builder=FakeBuilder(polls_left=10))
        with self.patched(), \
                patch.object(module, "aligned_device_buffer",
                             side_effect=torch.cuda.OutOfMemoryError("no room")):
            self.tensors(streamer)

        self.assertEqual(self.handed_over(), [0, 1])
        self.assertEqual(self.events[2:], ["join", ("predicted", (fills[0],), (fills[0],))])
        self.assertEqual(self.source.ahead, [])

    def test_a_lost_group_says_every_tensor_that_was_handed_over(self):
        fills = [early_fill(2 * i) for i in range(3)]
        streamer = self.streamer(fills, copies=2, builder=FakeBuilder(polls_left=10))
        with self.patched(join=RuntimeError("group creation timed out")), \
                patch.object(module, "_distribution_is_lost", return_value=True):
            with self.assertRaises(GroupLost) as caught:
                self.tensors(streamer)

        self.assertEqual(caught.exception.delivered, {(4, i) for i in range(6)})
        self.assertTrue(self.source.closed)
        self.assertEqual(self.source.released, [], "a release would have the ring read another slot")

    def test_the_stream_joins_a_read_still_running_on_the_way_out(self):
        fills = [early_fill(2 * i) for i in range(3)]
        streamer = self.streamer(fills, copies=3, builder=FakeBuilder(polls_left=3), reads=10)
        with self.patched(predicted_raises=RuntimeError("the first broadcast failed")):
            with self.assertRaisesRegex(RuntimeError, "first broadcast failed"):
                self.tensors(streamer)

        self.assertEqual(self.source.settled, 1)
        self.assertEqual(self.source.released, [])
        self.assertIsNone(streamer.reading_ahead)

    def test_the_join_is_given_the_sources_settle(self):
        fills = [early_fill(2 * i) for i in range(3)]
        streamer = self.streamer(fills, copies=3, builder=FakeBuilder(polls_left=10))
        with self.patched():
            self.tensors(streamer)
        self.assertEqual(self.settle_at_join, self.source.settle)

    def test_leaving_with_the_stream_suspended_settles_its_read_before_the_teardown(self):
        fills = [early_fill(2 * i) for i in range(3)]
        streamer = self.streamer(fills, copies=3, builder=FakeBuilder(polls_left=10))
        with self.patched(), contextlib.closing(streamer.get_chunks()) as chunks:
            next(chunks)
            self.assertIs(streamer.reading_ahead, self.source)
            streamer.__exit__(None, None, None)
            self.assertEqual(self.source.settled, 1)
            self.assertIsNone(streamer.reading_ahead)
            self.assertFalse(streamer.is_error)


class TestAFailedJoinSettlesTheReadAheadFirst(unittest.TestCase):
    """join_group drains the file streamer when it fails, and a read release_ahead() started may
    still be driving that streamer from its own thread."""

    def test_the_read_is_settled_before_the_drain(self):
        streamer = _distributedStreamer(MagicMock())
        calls = []
        streamer.file_streamer.drain_live_submissions.side_effect = lambda: calls.append("drain")
        builder = MagicMock()
        builder.adopt.side_effect = RuntimeError("the build failed")
        streamer.builder = builder
        with self.assertRaisesRegex(RuntimeError, "build failed"):
            streamer.join_group(_distributedStreamerParams(), lambda: calls.append("settle"))
        self.assertEqual(calls, ["settle", "drain"])

    def test_a_failed_read_does_not_hide_the_join_failure(self):
        streamer = _distributedStreamer(MagicMock())
        builder = MagicMock()
        builder.adopt.side_effect = RuntimeError("the build failed")
        streamer.builder = builder

        def settle():
            raise OSError("the read failed")

        with self.assertRaisesRegex(RuntimeError, "build failed"):
            streamer.join_group(_distributedStreamerParams(), settle)
        streamer.file_streamer.drain_live_submissions.assert_called_once_with()


class TestHowManySlotsAreCopied(unittest.TestCase):
    """RUNAI_STREAMER_OVERLAP_HOLD, less the slot that stays in the ring, as far as the device ring
    budget has room beside the ring and its receive buffers."""

    GIB = 1024 ** 3
    RING = module.AgreedRing(buffer_size=2 * GIB, num_buffers=4, receive_buffers=2)

    def copies(self, free, hold=None, ring=RING):
        env = {} if hold is None else {"RUNAI_STREAMER_OVERLAP_HOLD": hold}
        with patch.dict(os.environ, env), \
                patch.object(module, "device_ring_budget", side_effect=lambda free, files: free):
            if hold is None:
                os.environ.pop("RUNAI_STREAMER_OVERLAP_HOLD", None)
            return module.overlap_copies(free, [], ring)

    def test_the_default_hold_of_4_copies_3_where_there_is_room(self):
        self.assertEqual(self.copies(100 * self.GIB), 3)

    def test_a_hold_of_1_copies_nothing(self):
        self.assertEqual(self.copies(100 * self.GIB, hold="1"), 0)

    def test_the_budget_lowers_it(self):
        self.assertEqual(self.copies(14 * self.GIB, hold="8"), 1)
        self.assertEqual(self.copies(12 * self.GIB, hold="8"), 0)

    def test_nothing_without_a_figure_or_a_ring(self):
        self.assertEqual(self.copies(None), 0)
        self.assertEqual(self.copies(100 * self.GIB, ring=None), 0)

    def test_a_value_that_is_not_a_positive_integer_is_the_default(self):
        for value in ("0", "-2", "two"):
            with self.assertLogs(module.logger, level="WARNING"):
                self.assertEqual(self.copies(100 * self.GIB, hold=value), 3)


class TestALostGroupFallsBackWithoutHandingOverTwice(unittest.TestCase):
    def streamer(self):
        streamer = DistributedStreamer()
        streamer.is_distributed = True
        self.events = MagicMock()
        streamer.file_streamer = MagicMock()
        streamer.file_streamer.stream_files = self.events.plain_read
        streamer.file_streamer.get_chunks.return_value = iter(
            [(0, 0, "a"), (0, 1, "b"), (1, 0, "c")])
        streamer.distributed_streamer.release_group = self.events.release_group
        streamer._plain_request = (["requests"], "credentials", "cuda:0", False, 3, 1024)
        return streamer

    def test_the_rest_is_streamed_plainly(self):
        streamer = self.streamer()

        def lost_after_one():
            yield 0, 1, "early"
            raise GroupLost({(0, 1)})

        streamer.distributed_streamer.get_chunks = lost_after_one
        out = list(streamer.get_chunks())

        self.assertEqual(out, [(0, 1, "early"), (0, 0, "a"), (1, 0, "c")])
        self.events.plain_read.assert_called_once_with(["requests"], "credentials", "cuda:0",
                                                       owned=False, ring_buffers=3, memory_limit=1024)
        self.events.release_group.assert_called_once_with(poisoned=True)
        self.assertFalse(streamer.is_distributed)
        self.assertIsNone(streamer._plain_request)

    def test_a_stream_with_nothing_to_fall_back_to_raises(self):
        streamer = self.streamer()
        streamer._plain_request = None

        def lost():
            raise GroupLost(set())
            yield

        streamer.distributed_streamer.get_chunks = lost
        with self.assertRaises(GroupLost):
            list(streamer.get_chunks())


if __name__ == "__main__":
    unittest.main()
