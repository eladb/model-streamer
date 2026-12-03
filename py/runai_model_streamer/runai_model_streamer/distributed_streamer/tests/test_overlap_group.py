# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""RUNAI_STREAMER_OVERLAP_GROUP=1: each rank dispatches its own reads before the distribution group
is created, and only the exchange between the ranks waits for the group.

dist_test_overlap_group runs the same paths over a real gloo job."""

import contextlib
import os
import unittest
from unittest.mock import MagicMock, call, patch

from runai_model_streamer.distributed_streamer import distributed_streamer as module
from runai_model_streamer.distributed_streamer.distributed_streamer import (
    DistributedStreamer,
    _distributedStreamer,
    _distributedStreamerParams,
    dist_device_bytes_required,
    overlap_group_enabled,
)
from runai_model_streamer.file_streamer.requests_iterator import FileChunks

OVERLAP = "RUNAI_STREAMER_OVERLAP_GROUP"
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
        self.group = MagicMock(name="distribution_group")
        self.events = MagicMock()

    def streamer(self, max_chunk=4096):
        streamer = DistributedStreamer()
        streamer.params.max_chunk = max_chunk
        streamer.params.my_global_rank = self.my_rank
        streamer.params.groups_by_ranks = self.groups_by_ranks
        streamer.distributed_streamer.create_group = self.events.create_group
        streamer.distributed_streamer.release_group = self.events.release_group
        self.events.create_group.return_value = self.group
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


class TestTheDecisionDefersTheGroup(unittest.TestCase):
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

    def test_enough_memory_distributes_and_leaves_the_group_for_later(self):
        streamer, job = self.decide([self.required + 5, self.required])
        self.assertTrue(streamer.is_distributed)
        self.assertEqual(streamer.params.min_device_free_memory, self.required)
        job.events.create_group.assert_not_called()

    def test_a_node_that_falls_back_creates_the_group_once_when_asked(self):
        """Creating a group needs every rank of the job, and the other node creates its own after
        dispatching its reads."""
        streamer, job = self.decide([10 ** 12, 10 ** 12, 10 ** 12, self.required - 1],
                                    my_rank=2, groups_by_ranks=[[0, 1], [2, 3]])
        self.assertFalse(streamer.is_distributed)
        job.events.create_group.assert_not_called()

        streamer.create_owed_group()
        streamer.create_owed_group()
        job.events.create_group.assert_called_once_with(streamer.params)
        job.events.release_group.assert_not_called()

    def test_a_group_that_cannot_read_its_memory_creates_the_group_before_raising(self):
        job = Job([50, 40], my_rank=1, groups_by_ranks=[[0, 1]])
        streamer = job.streamer()
        with job.patched(own_reading=RuntimeError("no mem_get_info")):
            with self.assertRaises(RuntimeError):
                streamer.set_is_distributed(True, "cuda:1", defer_group=True)
        job.events.create_group.assert_called_once_with(streamer.params)

    def test_a_lost_vote_falls_back_and_owes_no_group(self):
        job = Job([50, 40], my_rank=0, groups_by_ranks=[[0, 1]])
        streamer = job.streamer()
        lost = []
        with job.patched(), \
                patch("torch.distributed.all_gather", side_effect=RuntimeError("peer gone")), \
                patch.object(module, "_lose_distribution", side_effect=lambda: lost.append(True)), \
                patch.object(module, "_distribution_is_lost", side_effect=lambda: bool(lost)):
            streamer.set_is_distributed(True, "cuda:1", defer_group=True)
            streamer.create_owed_group()
        self.assertFalse(streamer.is_distributed)
        job.events.create_group.assert_not_called()


class TestTheInnerStreamReadsFirst(unittest.TestCase):
    """The share is dispatched, then the group is created and its first collective runs."""

    def stream(self, overlap=True, share_is_empty=False, group_rank=1):
        events = self.events = MagicMock()
        request = FileChunks(id=0, path="m.safetensors", offsets=[0], sizes=[8])
        streamer = _distributedStreamer(MagicMock())
        streamer.file_streamer.stream_files = events.read
        streamer.file_streamer.drain_live_submissions = events.drain

        params = _distributedStreamerParams()
        params.my_global_rank = 1
        params.groups_by_ranks = [[0, 1]]
        params.num_processes_on_node = 2
        params.max_chunk = 8

        span = MagicMock()
        span.partition = [] if share_is_empty else [(request, {})]
        span.total_chunks = 1
        span.sizes_by_rank = [0, 8]

        group = MagicMock(name="distribution_group")

        def create_group(self, params):
            events.create_group()
            self.distribution_group = group

        fake_dist = MagicMock()
        fake_dist.get_rank.side_effect = lambda group=None: 1 if group is None else group_rank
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
            try:
                streamer.stream_files([request], None, "cpu", params, owned=True, overlap=overlap)
            finally:
                self.cut = cut
        return streamer, [name for name, _, _ in events.mock_calls]

    def test_the_reads_are_dispatched_before_the_group_is_created(self):
        streamer, order = self.stream()
        self.assertEqual(order, ["read", "create_group", "agree"])
        self.assertTrue(streamer.reading_from_storage)
        self.assertEqual((self.cut.call_args.args[1], self.cut.call_args.args[2]), (2, 1),
                         "the share was not cut for the position the group gives this rank")

    def test_without_the_flag_the_group_comes_first(self):
        _, order = self.stream(overlap=False)
        self.assertEqual(order, ["create_group", "agree", "read"])

    def test_a_rank_with_nothing_to_read_still_joins_the_group(self):
        streamer, order = self.stream(share_is_empty=True)
        self.assertEqual(order, ["create_group", "agree"])
        self.assertFalse(streamer.reading_from_storage)

    def test_a_group_that_places_this_rank_elsewhere_is_refused_after_the_reads_drain(self):
        with self.assertRaises(RuntimeError):
            self.stream(group_rank=0)
        self.assertEqual([name for name, _, _ in self.events.mock_calls],
                         ["read", "create_group", "drain"])

    def test_a_failed_join_marks_the_stream_failed(self):
        streamer = _distributedStreamer(MagicMock())
        streamer.group_size, streamer.rank = 2, 1
        streamer.reading_from_storage = True
        with patch.object(_distributedStreamer, "create_group", side_effect=RuntimeError("timed out")):
            with self.assertRaises(RuntimeError):
                streamer.join_group(_distributedStreamerParams())
        streamer.file_streamer.drain_live_submissions.assert_called_once_with()
        self.assertTrue(streamer.is_error, "the exit must not run a barrier on this group")
        self.assertFalse(streamer.reading_from_storage)


class TestTheOuterStream(unittest.TestCase):
    def streamer(self, distributes=True, owes_group=False):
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
        streamer.params.set_params = MagicMock()

        def decide(is_distributed, device, defer_group=False):
            events.decide(defer_group)
            streamer.is_distributed = distributes
            streamer._group_owed = owes_group and defer_group

        streamer.set_is_distributed = decide
        return streamer, events

    @patch.dict(os.environ, {OVERLAP: "1"})
    def test_the_flag_defers_the_group_to_the_inner_stream(self):
        streamer, events = self.streamer()
        streamer.stream_files([], None, "cpu", True)
        self.assertEqual([name for name, _, _ in events.mock_calls], ["decide", "distributed_read"])
        events.decide.assert_called_once_with(True)
        self.assertTrue(events.distributed_read.call_args.kwargs["overlap"])

    @patch.dict(os.environ, {OVERLAP: "1"})
    def test_a_node_that_fell_back_dispatches_before_it_creates_the_group_it_owes(self):
        streamer, events = self.streamer(distributes=False, owes_group=True)
        streamer.stream_files([], None, "cpu", True)
        self.assertEqual([name for name, _, _ in events.mock_calls],
                         ["decide", "plain_read", "create_group"])

    @patch.dict(os.environ, {OVERLAP: "1"})
    def test_a_group_lost_after_dispatch_falls_back_to_a_plain_stream(self):
        streamer, events = self.streamer()
        events.distributed_read.side_effect = RuntimeError("group creation timed out")
        with patch.object(module, "_distribution_is_lost", return_value=True):
            streamer.stream_files([], None, "cpu", True, owned=False)
        self.assertFalse(streamer.is_distributed)
        events.release_group.assert_called_once_with(poisoned=True)
        events.plain_read.assert_called_once_with([], None, "cpu", owned=False, ring_buffers=None)

    @patch.dict(os.environ, {OVERLAP: "1"})
    def test_any_other_failure_after_dispatch_is_raised(self):
        streamer, events = self.streamer()
        events.distributed_read.side_effect = RuntimeError("the slot sizes differ")
        with patch.object(module, "_distribution_is_lost", return_value=False):
            with self.assertRaises(RuntimeError):
                streamer.stream_files([], None, "cpu", True)
        events.plain_read.assert_not_called()

    @patch.dict(os.environ, {}, clear=True)
    def test_without_the_flag_a_failure_inside_the_stream_is_raised(self):
        streamer, events = self.streamer()
        events.distributed_read.side_effect = RuntimeError("broadcast timed out")
        with patch.object(module, "_distribution_is_lost", return_value=True):
            with self.assertRaises(RuntimeError):
                streamer.stream_files([], None, "cpu", True)
        events.decide.assert_called_once_with(False)
        events.create_group.assert_called_once()
        events.plain_read.assert_not_called()


if __name__ == "__main__":
    unittest.main()
