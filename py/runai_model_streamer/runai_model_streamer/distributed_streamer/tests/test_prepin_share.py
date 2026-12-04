# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import os
import unittest
from unittest.mock import MagicMock, patch

from runai_model_streamer.distributed_streamer import distributed_streamer
from runai_model_streamer.distributed_streamer.distributed_streamer import (
    DistributedStreamer,
    _distributedStreamerParams,
)

PREPIN = "RUNAI_STREAMER_PREPIN"
PATHS = ["/model/a.safetensors", "/model/b.safetensors"]


class TestDistributedPrepin(unittest.TestCase):
    """DistributedStreamer.prepin discovers the local ranks before the readers are built, and asks for
    this rank's share of the load."""

    def setUp(self):
        dist = MagicMock()
        dist.is_initialized.return_value = True
        dist.get_world_size.return_value = 16
        dist.get_rank.return_value = 3

        def discovered():
            distributed_streamer._topology_cache = (8, 3, [list(range(8)), list(range(8, 16))])
            return distributed_streamer._topology_cache

        patches = [
            patch.object(distributed_streamer, "dist", dist),
            patch.object(_distributedStreamerParams, "find_local_ranks", side_effect=discovered),
            patch.dict(os.environ, {PREPIN: "1"}, clear=True),
            patch.object(distributed_streamer, "_topology_cache", None),
            patch.object(distributed_streamer, "_cache_job", None),
            patch.object(distributed_streamer, "_group_cache", {}),
        ]
        self.find_local_ranks = [p.start() for p in patches][1]
        for p in patches:
            self.addCleanup(p.stop)

        self.streamer = DistributedStreamer()
        self.streamer.file_streamer = MagicMock()
        self.streamer.file_streamer.prepin.return_value = True

    def asked(self):
        self.streamer.file_streamer.prepin.assert_called_once()
        return self.streamer.file_streamer.prepin.call_args.args

    def test_off_neither_discovers_nor_asks(self):
        os.environ.pop(PREPIN)
        self.assertFalse(self.streamer.prepin(PATHS, 1000, "cuda:0", True))
        self.find_local_ranks.assert_not_called()
        self.streamer.file_streamer.prepin.assert_not_called()

    def test_a_distributed_load_discovers_before_it_asks(self):
        order = []
        self.find_local_ranks.side_effect = lambda: order.append("discover") or (8, 3, [list(range(8))])
        self.streamer.file_streamer.prepin.side_effect = lambda *args: order.append("prepin") or True

        self.assertTrue(self.streamer.prepin(PATHS, 1000, "cuda:0", True))
        self.assertEqual(order, ["discover", "prepin"])
        self.assertEqual(os.environ["RUNAI_STREAMER_PROCESS_GROUP_SIZE"], "8")

    def test_a_distributed_load_asks_for_the_share_of_a_rank_on_its_node(self):
        self.streamer.prepin(PATHS, 1001, "cuda:0", True)
        self.assertEqual(self.asked(), (PATHS, 126, "cuda:0"))

    def test_a_global_distribution_asks_for_the_share_of_a_rank_in_the_job(self):
        os.environ["RUNAI_STREAMER_DIST_GLOBAL"] = "1"
        self.streamer.prepin(PATHS, 1001, "cuda:0", True)
        self.assertEqual(self.asked(), (PATHS, 63, "cuda:0"))

    def test_a_load_that_is_not_distributed_asks_for_all_of_it(self):
        self.streamer.prepin(PATHS, 1001, "cuda:0", False, discover_ranks=False)
        self.assertEqual(self.asked(), (PATHS, 1001, "cuda:0"))
        self.find_local_ranks.assert_not_called()

    def test_no_bound_stays_no_bound(self):
        self.streamer.prepin(PATHS, 0, "cuda:0", True)
        self.assertEqual(self.asked(), (PATHS, 0, "cuda:0"))

    def test_a_lost_distribution_asks_for_all_of_it(self):
        self.find_local_ranks.side_effect = RuntimeError("gloo is missing")
        with patch.object(distributed_streamer, "_distribution_is_lost", return_value=True), \
                self.assertLogs(distributed_streamer.logger, level="WARNING"):
            self.assertTrue(self.streamer.prepin(PATHS, 1001, "cuda:0", True))
        self.assertEqual(self.asked(), (PATHS, 1001, "cuda:0"))

    def test_a_discovery_failure_that_keeps_distribution_raises(self):
        self.find_local_ranks.side_effect = RuntimeError("peer failed")
        with patch.object(distributed_streamer, "_distribution_is_lost", return_value=False):
            with self.assertRaises(RuntimeError):
                self.streamer.prepin(PATHS, 1001, "cuda:0", True)
        self.streamer.file_streamer.prepin.assert_not_called()


if __name__ == "__main__":
    unittest.main()
