# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import os
import shutil
import tempfile
import unittest
from unittest.mock import patch

import torch
from safetensors.torch import load_file, save_file

from runai_model_streamer.distributed_streamer import DistributedStreamer
from runai_model_streamer.safetensors_streamer import safetensors_pytorch
from runai_model_streamer.safetensors_streamer.safetensors_streamer import SafetensorsStreamer

PREPIN = "RUNAI_STREAMER_PREPIN"


class TestSafetensorsPrepin(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.temp_dir, ignore_errors=True)
        environment = patch.dict(os.environ)
        environment.start()
        self.addCleanup(environment.stop)
        os.environ.pop(PREPIN, None)
        os.environ.pop("RUNAI_STREAMER_PREPIN_ORDER", None)

        self.paths = []
        for i in range(3):
            path = os.path.join(self.temp_dir, f"model-{i}.safetensors")
            save_file({f"w{i}": torch.randn(8 + i, 4), f"b{i}": torch.arange(i + 2, dtype=torch.int64)}, path)
            self.paths.append(path)

        self.order = []
        original_prepare = safetensors_pytorch.prepare_request

        def preparing(*args, **kwargs):
            self.order.append("headers")
            return original_prepare(*args, **kwargs)

        prepare = patch.object(safetensors_pytorch, "prepare_request", preparing)
        prepare.start()
        self.addCleanup(prepare.stop)

        original_stream = DistributedStreamer.stream_files

        def streaming(streamer, *args, **kwargs):
            self.order.append("stream")
            return original_stream(streamer, *args, **kwargs)

        stream = patch.object(DistributedStreamer, "stream_files", streaming)
        stream.start()
        self.addCleanup(stream.stop)

        prepin = patch.object(DistributedStreamer, "prepin", autospec=True,
                              side_effect=lambda *args, **kwargs: self.order.append("prepin") or True)
        self.prepin = prepin.start()
        self.addCleanup(prepin.stop)

    def stream(self, paths, **kwargs):
        with SafetensorsStreamer() as streamer:
            streamer.stream_files(paths, **kwargs)
            return {name: tensor.clone() for name, tensor in streamer.get_tensors()}

    def expected(self):
        tensors = {}
        for path in self.paths:
            tensors.update(load_file(path))
        return tensors

    def assertSameTensors(self, streamed, expected):
        self.assertEqual(sorted(streamed), sorted(expected))
        for name, tensor in expected.items():
            self.assertTrue(torch.equal(streamed[name], tensor), name)

    def test_off_unless_set_to_one(self):
        for value in (None, "0", "true"):
            for is_distributed in (False, True):
                with self.subTest(value=value, is_distributed=is_distributed):
                    if value is None:
                        os.environ.pop(PREPIN, None)
                    else:
                        os.environ[PREPIN] = value
                    self.assertSameTensors(self.stream(self.paths, is_distributed=is_distributed),
                                           self.expected())
        self.prepin.assert_not_called()

    def test_asks_after_the_headers_and_before_the_data_for_the_size_of_the_files(self):
        os.environ[PREPIN] = "1"
        self.assertSameTensors(self.stream(self.paths, device="cpu"), self.expected())

        self.assertEqual(self.order[0], "headers")
        self.assertEqual(self.order[-2:], ["prepin", "stream"])
        self.assertEqual(self.order.count("prepin"), 1)
        _, paths, bytesize, device, is_distributed = self.prepin.call_args.args
        self.assertEqual(paths, self.paths)
        self.assertEqual(bytesize, sum(os.path.getsize(path) for path in self.paths))
        self.assertEqual((device, is_distributed), ("cpu", False))
        self.assertEqual(self.prepin.call_args.kwargs, {"discover_ranks": False})

    def test_a_distributed_load_pins_before_the_headers(self):
        os.environ[PREPIN] = "1"
        self.assertSameTensors(self.stream(self.paths, is_distributed=True), self.expected())
        self.assertEqual(self.order[:2], ["prepin", "headers"])
        self.assertEqual(self.order.count("prepin"), 1)
        _, paths, bytesize, _, is_distributed = self.prepin.call_args.args
        self.assertEqual(paths, sorted(self.paths))
        self.assertEqual(bytesize, sum(os.path.getsize(path) for path in self.paths))
        self.assertTrue(is_distributed)

    def test_the_other_orders_pin_within_the_model_stream(self):
        os.environ[PREPIN] = "1"
        for order in ("with", "after"):
            with self.subTest(order=order), patch.dict(os.environ, {"RUNAI_STREAMER_PREPIN_ORDER": order}):
                self.order.clear()
                self.assertSameTensors(self.stream(self.paths, is_distributed=True), self.expected())
                self.assertEqual(self.order[0], "headers")
                self.assertEqual(self.order[-2:], ["stream", "prepin"])
                self.assertEqual(self.order.count("prepin"), 1)

    def test_a_filtered_load_pins_on_demand(self):
        os.environ[PREPIN] = "1"
        streamed = self.stream(self.paths, tensor_names=["w1"])
        self.assertEqual(sorted(streamed), ["w1"])
        self.prepin.assert_not_called()

    def test_object_storage_is_left_out(self):
        os.environ[PREPIN] = "1"
        self.assertEqual(
            SafetensorsStreamer._prepin_request(["s3://bucket/a.safetensors", self.paths[0]], None),
            ([self.paths[0]], os.path.getsize(self.paths[0])))
        self.assertIsNone(SafetensorsStreamer._prepin_request(["s3://bucket/a.safetensors"], None))

    def test_a_missing_file_raises_what_it_raises_without_the_prepin(self):
        paths = self.paths + [os.path.join(self.temp_dir, "missing.safetensors")]
        with self.assertRaises(Exception) as without:
            self.stream(paths)

        os.environ[PREPIN] = "1"
        with self.assertRaises(Exception) as with_prepin:
            self.stream(paths)
        self.assertEqual((type(with_prepin.exception), str(with_prepin.exception)),
                         (type(without.exception), str(without.exception)))
        self.prepin.assert_not_called()


class TestSafetensorsPrepinUnpatched(unittest.TestCase):
    """Nothing patched, with whichever library the suite runs with."""

    def test_a_load_with_prepin_streams_the_same_tensors(self):
        temp_dir = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, temp_dir, ignore_errors=True)
        path = os.path.join(temp_dir, "model.safetensors")
        expected = {"a": torch.randn(16, 16), "b": torch.arange(10, dtype=torch.int32)}
        save_file(expected, path)

        with patch.dict(os.environ, {PREPIN: "1"}), SafetensorsStreamer() as streamer:
            streamer.stream_files([path])
            streamed = {name: tensor.clone() for name, tensor in streamer.get_tensors()}

        self.assertEqual(sorted(streamed), sorted(expected))
        for name, tensor in expected.items():
            self.assertTrue(torch.equal(streamed[name], tensor), name)


if __name__ == "__main__":
    unittest.main()
