# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import os
import re
import shutil
import tempfile
import unittest

import torch
from safetensors.torch import save_file

from runai_model_streamer.safetensors_streamer.safetensors_streamer import SafetensorsStreamer


class TestTheStepsBeforeTheDataAreLogged(unittest.TestCase):
    def test_each_step_logs_how_long_it_took(self):
        temp_dir = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, temp_dir, ignore_errors=True)
        path = os.path.join(temp_dir, "model.safetensors")
        save_file({"a": torch.randn(4, 4)}, path)

        with self.assertLogs("runai_model_streamer", level="DEBUG") as logs, SafetensorsStreamer() as streamer:
            streamer.stream_files([path])
            list(streamer.get_tensors())

        messages = [record.getMessage() for record in logs.records]
        for step in (r"read the headers of 1 file\(s\) in [0-9.]+ ms",
                     r"built the read requests in [0-9.]+ ms",
                     r"set the stream parameters in [0-9.]+ ms",
                     r"chose plain streaming in [0-9.]+ ms"):
            self.assertTrue(any(re.search(step, message) for message in messages), step)


if __name__ == "__main__":
    unittest.main()
