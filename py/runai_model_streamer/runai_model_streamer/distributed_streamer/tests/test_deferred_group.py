# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""RUNAI_STREAMER_DEFERRED_GROUP=1 runs the two startup reductions on gloo, so a load submits its
read before any collective runs on the device group."""

import os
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


if __name__ == "__main__":
    unittest.main()
