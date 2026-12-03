# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import os
import unittest
from unittest.mock import patch

import torch

from runai_model_streamer.file_streamer import file_streamer as file_streamer_module
from runai_model_streamer.file_streamer.device_support import DeviceSupport
from runai_model_streamer.file_streamer.file_streamer import FileStreamer
from runai_model_streamer.libstreamer import RUNAI_FILE_STREAMER_DEVICE_CUDA
from runai_model_streamer.libstreamer import libstreamer

PREPIN = "RUNAI_STREAMER_PREPIN"
TIMESTAMP = r"\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}\.\d{3}"
SUPPORT = DeviceSupport(api_type=RUNAI_FILE_STREAMER_DEVICE_CUDA, new_event=None, current_stream=None)


class TestFileStreamerPrepin(unittest.TestCase):
    def setUp(self):
        environment = patch.dict(os.environ)
        environment.start()
        self.addCleanup(environment.stop)
        os.environ[PREPIN] = "1"

        patches = [
            patch.object(file_streamer_module, "device_support",
                         side_effect=lambda device: SUPPORT if device.startswith("cuda") else None),
            patch.object(file_streamer_module, "resolve_device", return_value=torch.device("cuda", 3)),
            patch.object(file_streamer_module, "runai_prepin", return_value=True),
        ]
        for p in patches:
            p.start()
            self.addCleanup(p.stop)
        self.runai_prepin = file_streamer_module.runai_prepin

    def test_off_unless_set_to_one(self):
        for value in (None, "0", "true", ""):
            with self.subTest(value=value):
                if value is None:
                    os.environ.pop(PREPIN, None)
                else:
                    os.environ[PREPIN] = value
                with FileStreamer() as fs:
                    self.assertFalse(fs.prepin(["/model/a.safetensors"], 1 << 20, "cuda"))
        self.runai_prepin.assert_not_called()

    def test_outside_the_context_does_nothing(self):
        self.assertFalse(FileStreamer().prepin(["/model/a.safetensors"], 1 << 20, "cuda"))
        self.runai_prepin.assert_not_called()

    def test_the_host_reads_through_no_staging(self):
        with FileStreamer() as fs:
            for device in (None, "cpu", torch.device("cpu")):
                with self.subTest(device=device):
                    self.assertFalse(fs.prepin(["/model/a.safetensors"], 1 << 20, device))
        self.runai_prepin.assert_not_called()

    def test_a_device_read_asks_for_its_local_files_on_the_resolved_device(self):
        paths = ["/model/a.safetensors", "s3://bucket/b.safetensors", "/model/c.safetensors",
                 "gs://bucket/d.safetensors", "az://container/e.safetensors"]
        with FileStreamer() as fs:
            self.assertTrue(fs.prepin(paths, 12345, "cuda"))
            self.runai_prepin.assert_called_once_with(
                fs.streamer, ["/model/a.safetensors", "/model/c.safetensors"], 12345,
                RUNAI_FILE_STREAMER_DEVICE_CUDA, 3)

    def test_object_storage_reads_through_no_staging(self):
        with FileStreamer() as fs:
            self.assertFalse(fs.prepin(["s3://bucket/a.safetensors"], 1 << 20, "cuda"))
        self.runai_prepin.assert_not_called()

    def test_never_raises(self):
        self.runai_prepin.side_effect = RuntimeError("library failure")
        with FileStreamer() as fs:
            self.assertFalse(fs.prepin(["/model/a.safetensors"], 1 << 20, "cuda"))

        self.runai_prepin.side_effect = None
        with patch.object(file_streamer_module, "resolve_device", side_effect=RuntimeError("no device")), \
                FileStreamer() as fs:
            self.assertFalse(fs.prepin(["/model/a.safetensors"], 1 << 20, "cuda"))

    def test_a_request_the_library_refuses_is_answered_false(self):
        self.runai_prepin.return_value = False
        with FileStreamer() as fs:
            self.assertFalse(fs.prepin(["/model/a.safetensors"], 1 << 20, "cuda"))

    def test_the_request_is_logged_with_timestamps(self):
        with FileStreamer() as fs, self.assertLogs(file_streamer_module.logger, level="DEBUG") as logs:
            fs.prepin(["/model/a.safetensors"], 0, "cuda")
        messages = [record.getMessage() for record in logs.records]
        self.assertEqual(len(messages), 2, messages)
        self.assertRegex(messages[0], rf"prepin request at {TIMESTAMP}: 1 file\(s\) to cuda:3, no bound")
        self.assertRegex(messages[1], rf"prepin request returned at {TIMESTAMP} after [0-9.]+ ms: accepted")

    def test_the_library_takes_the_request(self):
        # The real binding and whichever library the suite runs with. A device the library cannot
        # reach is not refused: its prefill fails inside the library, and the reads pin on demand.
        with patch.object(file_streamer_module, "runai_prepin", wraps=libstreamer.runai_prepin) as binding, \
                FileStreamer() as fs:
            self.assertTrue(fs.prepin([__file__], os.path.getsize(__file__), "cuda"))
        binding.assert_called_once()


if __name__ == "__main__":
    unittest.main()
