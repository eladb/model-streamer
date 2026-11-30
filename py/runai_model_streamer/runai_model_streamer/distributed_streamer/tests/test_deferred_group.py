# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""RUNAI_STREAMER_DEFERRED_GROUP stays off unless it is exactly "1".

The stock path builds the device group inside the free-memory reduction. The switch moves
that reduction onto a gloo group and builds or reuses the device group only after the first
read is submitted. These tests do not start a process group; the collectives are faked.
"""

import os
import unittest
from unittest.mock import MagicMock, patch

import torch

from runai_model_streamer.distributed_streamer import distributed_streamer as module
from runai_model_streamer.distributed_streamer.distributed_streamer import (
    DEFERRED_GROUP_ENV_VAR_NAME,
    DistributedStreamer,
    _distributedStreamer,
    _slot_size_disagreement,
    default_group_covers,
    deferred_group_enabled,
    distribution_ranks,
)

GROUP = object()
AGREE = object()
WORLD = object()


def _min_reduce(tensor, op=None, group=None):
    """Leave the local value in place. Records where the reduction ran."""
    _min_reduce.calls.append((str(tensor.device), group))


class TheSwitchIsOffUnlessItIsExactlyOne(unittest.TestCase):
    def tearDown(self):
        os.environ.pop(DEFERRED_GROUP_ENV_VAR_NAME, None)

    def test_unset_is_off(self):
        os.environ.pop(DEFERRED_GROUP_ENV_VAR_NAME, None)
        self.assertFalse(deferred_group_enabled())

    def test_only_the_digit_one_is_on(self):
        for value in ("1",):
            os.environ[DEFERRED_GROUP_ENV_VAR_NAME] = value
            self.assertTrue(deferred_group_enabled(), value)
        for value in ("", "0", "true", "True", "yes", "on", "2"):
            os.environ[DEFERRED_GROUP_ENV_VAR_NAME] = value
            self.assertFalse(deferred_group_enabled(), value)


class RankListsMatchTheDistributionGroup(unittest.TestCase):
    def test_local_ranks_are_this_nodes_list(self):
        with patch.object(module, "is_global_distribution", return_value=False):
            self.assertEqual(distribution_ranks(2, [[0, 1], [2, 3]]), [2, 3])
            self.assertEqual(distribution_ranks(2, [[0, 1], [2, 3]]).index(2), 0)

    def test_global_ranks_are_the_world_in_order(self):
        with patch.object(module, "is_global_distribution", return_value=True), \
                patch.object(module.dist, "is_initialized", return_value=True), \
                patch.object(module.dist, "get_world_size", return_value=4):
            self.assertEqual(distribution_ranks(3, [[0, 1], [2, 3]]), [0, 1, 2, 3])


class TheDefaultGroupIsReusedOnlyWhenItIsTheDistributionGroup(unittest.TestCase):
    def covers(self, ranks, backend, device, world_backend, world_size=None):
        if world_size is None:
            world_size = len(ranks)
        with patch.object(module.dist, "is_initialized", return_value=True), \
                patch.object(module.dist, "get_world_size", return_value=world_size), \
                patch.object(module, "_default_world_group", return_value=WORLD), \
                patch.object(module, "get_backend_for_device", return_value=world_backend):
            return default_group_covers(ranks, backend, device)

    def test_a_single_node_nccl_world_is_reused(self):
        self.assertTrue(self.covers([0, 1, 2, 3], "nccl", "cuda:0", "nccl"))

    def test_a_per_node_slice_is_not_the_world(self):
        self.assertFalse(self.covers([0, 1, 2, 3], "nccl", "cuda:0", "nccl", world_size=8))

    def test_a_gloo_world_is_not_a_device_group(self):
        self.assertFalse(self.covers([0, 1], "nccl", "cuda:0", "gloo"))

    def test_xccl_can_be_reused_for_xpu(self):
        self.assertTrue(self.covers([0, 1], "xccl", "xpu:0", "xccl"))


class FreeMemoryStaysOnTheStockGroupWhenTheSwitchIsOff(unittest.TestCase):
    def tearDown(self):
        os.environ.pop(DEFERRED_GROUP_ENV_VAR_NAME, None)

    def streamer(self):
        outer = DistributedStreamer.__new__(DistributedStreamer)
        inner = MagicMock()
        inner.create_group.return_value = GROUP
        outer.distributed_streamer = inner
        outer._agreement_group = None
        outer.params = MagicMock()
        return outer

    def _reduce_on_cpu(self):
        """all_reduce stand-in that records the requested device, then runs on CPU.

        This machine has no GPU, so a tensor on cuda cannot be built. The requested
        device is what the production code asked for.
        """
        real = torch.tensor

        def tensor(*args, **kwargs):
            _min_reduce.devices.append(str(kwargs.get("device")))
            kwargs = dict(kwargs)
            kwargs["device"] = "cpu"
            return real(*args, **kwargs)

        return tensor

    def test_stock_builds_the_device_group_and_reduces_on_the_device(self):
        os.environ.pop(DEFERRED_GROUP_ENV_VAR_NAME, None)
        outer = self.streamer()
        _min_reduce.calls = []
        _min_reduce.devices = []
        with patch.object(module, "device_free_memory", return_value=100), \
                patch.object(module.torch, "tensor", side_effect=self._reduce_on_cpu()), \
                patch.object(module.dist, "all_reduce", side_effect=_min_reduce):
            self.assertEqual(outer.get_min_device_free_memory("cuda:0"), 100)
        outer.distributed_streamer.create_group.assert_called_once()
        self.assertEqual(_min_reduce.devices, ["cuda:0"])
        self.assertEqual(_min_reduce.calls, [("cpu", GROUP)])

    def test_the_switch_reduces_on_gloo_and_does_not_build_the_device_group(self):
        os.environ[DEFERRED_GROUP_ENV_VAR_NAME] = "1"
        outer = self.streamer()
        outer._agreement_group = AGREE
        _min_reduce.calls = []
        _min_reduce.devices = []
        with patch.object(module, "device_free_memory", return_value=100), \
                patch.object(module.torch, "tensor", side_effect=self._reduce_on_cpu()), \
                patch.object(module.dist, "all_reduce", side_effect=_min_reduce), \
                patch.object(module, "_world_rank", return_value=0), \
                patch.object(module, "_rank_where", return_value="world rank 0"):
            self.assertEqual(outer.get_min_device_free_memory("cuda:0"), 100)
        outer.distributed_streamer.create_group.assert_not_called()
        self.assertEqual(_min_reduce.devices, ["cpu"])
        self.assertEqual(_min_reduce.calls, [("cpu", AGREE)])


class SlotAgreementOnGlooUsesTheSameContract(unittest.TestCase):
    def streamer(self, size, sends_directly):
        inner = _distributedStreamer.__new__(_distributedStreamer)
        inner.agreement_group = AGREE
        inner.slot_shape = (size, 2) if size else None
        inner.sends_directly = sends_directly
        return inner

    def test_peers_that_match_pass_and_the_tensor_is_on_cpu(self):
        seen = []

        def fake(tensor, op=None, group=None):
            seen.append((str(tensor.device), int(tensor[0].item()), group))

        with patch.object(module.dist, "all_reduce", side_effect=fake), \
                patch.object(module, "_rank_where", return_value="world rank 0"):
            self.streamer(32, True)._check_the_group_agreed_on_gloo()
        self.assertEqual(seen, [("cpu", 32, AGREE)])

    def test_a_peer_that_packed_differently_is_refused(self):
        def fake(tensor, op=None, group=None):
            tensor[0] = 64
            tensor[1] = -32

        with patch.object(module.dist, "all_reduce", side_effect=fake):
            with self.assertRaisesRegex(RuntimeError, "did not agree on the slot size"):
                self.streamer(32, True)._check_the_group_agreed_on_gloo()

    def test_the_message_is_the_stock_message(self):
        with self.assertRaises(RuntimeError) as caught:
            _slot_size_disagreement(32, 64)
        message = str(caught.exception)
        self.assertIn("32", message)
        self.assertIn("64", message)
        self.assertIn("RUNAI_STREAMER_DEVICE_RING_MIN_TOTAL_GIB", message)
        self.assertIn("RUNAI_STREAMER_DEVICE_MEMORY_FRACTION", message)


class ABorrowedGroupIsNotDestroyed(unittest.TestCase):
    def test_release_drops_the_reference_and_does_not_destroy_it(self):
        inner = _distributedStreamer(None)
        inner.distribution_group = WORLD
        inner.group_is_borrowed = True
        inner.group_is_cached = True
        with patch.object(module.dist, "destroy_process_group") as destroy:
            inner.release_group(poisoned=True)
        destroy.assert_not_called()
        self.assertIsNone(inner.distribution_group)
        self.assertFalse(inner.group_is_borrowed)


class TheDeviceGroupIsBuiltAfterTheRead(unittest.TestCase):
    def tearDown(self):
        os.environ.pop(DEFERRED_GROUP_ENV_VAR_NAME, None)

    def outer(self, still_distributed):
        os.environ[DEFERRED_GROUP_ENV_VAR_NAME] = "1"
        outer = DistributedStreamer.__new__(DistributedStreamer)
        inner = _distributedStreamer.__new__(_distributedStreamer)
        inner.stream_files_entered_at = 0.0
        inner.group_is_borrowed = False
        inner.create_group = MagicMock()
        outer.distributed_streamer = inner
        outer._defer_device_group = True
        outer._agreement_group = AGREE
        outer._stream_device = "cuda:1"
        outer.is_distributed = still_distributed
        outer.params = MagicMock()
        outer.params.my_global_rank = 1
        outer.params.groups_by_ranks = [[0, 1]]
        outer.params.distribution_backend = "nccl"
        outer.params.broadcast_timeout = None
        return outer

    def test_nobody_distributing_builds_nothing(self):
        outer = self.outer(False)

        def vote(tensor, op=None, group=None):
            tensor.fill_(0)

        with patch.object(module, "_group_cache", {("discovery",): object()}), \
                patch.object(module.dist, "all_reduce", side_effect=vote), \
                patch.object(module, "_rank_where", return_value="world rank 1"), \
                patch.object(module, "timer", return_value=1.25):
            outer._finish_deferred_device_group()
        outer.distributed_streamer.create_group.assert_not_called()
        self.assertFalse(outer._defer_device_group)
        self.assertFalse(outer.distributed_streamer.group_is_borrowed)

    def test_a_world_sized_nccl_group_is_the_callers_group(self):
        outer = self.outer(True)

        def vote(tensor, op=None, group=None):
            tensor.fill_(1)

        with patch.object(module, "_group_cache", {("discovery",): object()}), \
                patch.object(module.dist, "all_reduce", side_effect=vote), \
                patch.object(module, "distribution_ranks", return_value=[0, 1]), \
                patch.object(module, "default_group_covers", return_value=True), \
                patch.object(module, "_default_world_group", return_value=WORLD), \
                patch.object(module, "_caches_for_this_job", return_value="job"), \
                patch.object(module, "_rank_where", return_value="world rank 1 local rank 1"), \
                patch.object(module, "timer", return_value=2.5):
            outer._finish_deferred_device_group()
        outer.distributed_streamer.create_group.assert_not_called()
        self.assertIs(outer.distributed_streamer.distribution_group, WORLD)
        self.assertTrue(outer.distributed_streamer.group_is_borrowed)
        self.assertTrue(outer.distributed_streamer.group_is_cached)
        self.assertEqual(outer.distributed_streamer.group_job, "job")

    def test_a_smaller_group_is_built_and_not_borrowed(self):
        outer = self.outer(True)

        def vote(tensor, op=None, group=None):
            tensor.fill_(1)

        with patch.object(module, "_group_cache", {("discovery",): object()}), \
                patch.object(module.dist, "all_reduce", side_effect=vote), \
                patch.object(module, "distribution_ranks", return_value=[0, 1]), \
                patch.object(module, "default_group_covers", return_value=False), \
                patch.object(module, "_rank_where", return_value="world rank 1"), \
                patch.object(module, "timer", return_value=3.0):
            outer._finish_deferred_device_group()
        outer.distributed_streamer.create_group.assert_called_once_with(outer.params)
        self.assertFalse(outer.distributed_streamer.group_is_borrowed)


class TheFirstReadLogNamesTheRankAndTheSeconds(unittest.TestCase):
    def tearDown(self):
        os.environ.pop(DEFERRED_GROUP_ENV_VAR_NAME, None)

    def test_the_line_is_silent_when_the_switch_is_off(self):
        os.environ.pop(DEFERRED_GROUP_ENV_VAR_NAME, None)
        with patch.object(module.logger, "info") as info:
            module._log_first_read(0.0, True, "cuda:0")
        info.assert_not_called()

    def test_the_line_reports_the_seconds_from_entry(self):
        os.environ[DEFERRED_GROUP_ENV_VAR_NAME] = "1"
        with patch.object(module, "_rank_where", return_value="world rank 3 local rank 3"), \
                patch.object(module, "timer", return_value=10.5), \
                patch.object(module.logger, "info") as info:
            module._log_first_read(8.0, True, "cuda:3")
        message = info.call_args.args[0] % info.call_args.args[1:]
        self.assertIn("world rank 3 local rank 3", message)
        self.assertIn("cuda:3", message)
        self.assertIn("2.5000 s", message)
        self.assertIn("first read submitted", message)
        self.assertIn("stream_files() entry", message)


if __name__ == "__main__":
    unittest.main()
