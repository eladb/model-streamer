# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import json
import os
import shutil
import struct
import tempfile
import threading
import unittest
from unittest.mock import patch

import torch
from safetensors.torch import load_file, save_file

from runai_model_streamer.distributed_streamer import DistributedStreamer
from runai_model_streamer.safetensors_streamer import safetensors_pytorch
from runai_model_streamer.safetensors_streamer.safetensors_streamer import SafetensorsStreamer

PARALLEL_HEADERS = "RUNAI_STREAMER_PARALLEL_HEADERS"
PARALLEL_HEADERS_THREADS = "RUNAI_STREAMER_PARALLEL_HEADERS_THREADS"
TIMESTAMP = r"\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}\.\d{3}"


def describe(prepared):
    """A prepare_request answer as plain values, so two answers compare field by field."""
    return [
        (offset, [(t.name, t.dtype, list(t.shape), t.offsets.start, t.offsets.end) for t in tensors], list(sizes))
        for offset, tensors, sizes in prepared
    ]


def header(entries):
    body = json.dumps(entries).encode("utf-8")
    return struct.pack("<Q", len(body)) + body


class TestParallelHeaders(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.temp_dir, ignore_errors=True)
        environment = patch.dict(os.environ)
        environment.start()
        self.addCleanup(environment.stop)
        os.environ.pop(PARALLEL_HEADERS, None)
        os.environ.pop(PARALLEL_HEADERS_THREADS, None)

    def model(self, files=5):
        paths = []
        for i in range(files):
            path = os.path.join(self.temp_dir, f"model-{i:05d}-of-{files:05d}.safetensors")
            save_file(
                {
                    f"layers.{i}.weight": torch.randn(4 + i, 3),
                    f"layers.{i}.bias": torch.arange(i + 1, dtype=torch.int32),
                    f"layers.{i}.scale": torch.ones(2, dtype=torch.bfloat16),
                },
                path,
                metadata={"shard": str(i)},
            )
            paths.append(path)
        return paths

    def raw_file(self, name, content):
        path = os.path.join(self.temp_dir, name)
        with open(path, "wb") as f:
            f.write(content)
        return path

    def prepare(self, paths):
        with DistributedStreamer() as fs:
            return describe(safetensors_pytorch.prepare_request(fs, paths, None, discover_ranks=False))

    def outcome(self, paths):
        try:
            return ("answer", self.prepare(paths))
        except Exception as e:
            return ("raised", type(e), str(e))

    def counting_streamer_reads(self):
        reads = []
        original = DistributedStreamer.stream_files

        def counting(streamer, *args, **kwargs):
            reads.append(args)
            return original(streamer, *args, **kwargs)

        return patch.object(DistributedStreamer, "stream_files", counting), reads

    def test_the_parallel_pass_answers_what_the_streamer_answers(self):
        paths = self.model()
        through_the_streamer = self.prepare(paths)

        os.environ[PARALLEL_HEADERS] = "1"
        refuse, reads = self.counting_streamer_reads()
        with refuse:
            parallel = self.prepare(paths)

        self.assertEqual(parallel, through_the_streamer)
        self.assertEqual(reads, [])

    def test_off_unless_set_to_one(self):
        paths = self.model(files=2)
        expected = self.prepare(paths)
        for value in (None, "0", "true", "yes", ""):
            with self.subTest(value=value):
                if value is None:
                    os.environ.pop(PARALLEL_HEADERS, None)
                else:
                    os.environ[PARALLEL_HEADERS] = value
                with patch.object(safetensors_pytorch, "_read_header", side_effect=AssertionError("read in parallel")):
                    self.assertEqual(self.prepare(paths), expected)

    def test_off_logs_nothing_new(self):
        paths = self.model(files=2)
        with self.assertNoLogs(safetensors_pytorch.logger, level="DEBUG"):
            self.prepare(paths)

    def test_the_headers_are_read_concurrently(self):
        paths = self.model(files=3)
        os.environ[PARALLEL_HEADERS] = "1"
        os.environ[PARALLEL_HEADERS_THREADS] = "3"
        # Passes only when all three reads are in flight at once.
        together = threading.Barrier(3, timeout=10)
        original = safetensors_pytorch._read_header

        def meeting(path):
            together.wait()
            return original(path)

        refuse, reads = self.counting_streamer_reads()
        with refuse, patch.object(safetensors_pytorch, "_read_header", meeting):
            self.prepare(paths)
        self.assertEqual(reads, [])

    def test_threads_are_capped_by_the_files(self):
        paths = self.model(files=3)
        os.environ[PARALLEL_HEADERS] = "1"
        workers = []
        executor = safetensors_pytorch.ThreadPoolExecutor

        def recording(max_workers, **kwargs):
            workers.append(max_workers)
            return executor(max_workers=max_workers, **kwargs)

        with patch.object(safetensors_pytorch, "ThreadPoolExecutor", recording):
            self.prepare(paths)
            os.environ[PARALLEL_HEADERS_THREADS] = "2"
            self.prepare(paths)
        self.assertEqual(workers, [3, 2])

    def test_thread_count(self):
        self.assertEqual(safetensors_pytorch.parallel_headers_threads(), 16)
        os.environ[PARALLEL_HEADERS_THREADS] = "4"
        self.assertEqual(safetensors_pytorch.parallel_headers_threads(), 4)
        for value in ("0", "-3", "four", ""):
            with self.subTest(value=value):
                os.environ[PARALLEL_HEADERS_THREADS] = value
                with self.assertLogs(safetensors_pytorch.logger, level="WARNING"):
                    self.assertEqual(safetensors_pytorch.parallel_headers_threads(), 16)

    def test_object_storage_reads_through_the_streamer(self):
        os.environ[PARALLEL_HEADERS] = "1"
        local = self.model(files=1)[0]
        for remote in ("s3://bucket/model.safetensors", "gs://bucket/model.safetensors",
                       "az://container/model.safetensors"):
            with self.subTest(remote=remote), \
                    patch.object(safetensors_pytorch, "_read_header", side_effect=AssertionError("read in parallel")):
                self.assertIsNone(safetensors_pytorch._read_headers_in_parallel([local, remote]))

    def test_a_bad_file_raises_what_it_raises_without_the_pass(self):
        valid = header({"t": {"dtype": "F32", "shape": [4], "data_offsets": [0, 16]}}) + bytes(16)
        cases = {
            "empty": b"",
            "truncated_size": b"\x01\x02\x03",
            "size_over_the_limit": struct.pack("<Q", safetensors_pytorch.MAX_HEADER_SIZE + 1) + b"{}",
            "truncated_header": struct.pack("<Q", 100) + b'{"t":',
            "not_utf8": struct.pack("<Q", 4) + b"\xff\xfe\xfd\xfc",
            "not_json": struct.pack("<Q", 5) + b"{abc}",
            "not_an_object": header([1, 2]),
            "gap": header({
                "a": {"dtype": "F32", "shape": [4], "data_offsets": [0, 16]},
                "b": {"dtype": "F32", "shape": [4], "data_offsets": [32, 48]},
            }) + bytes(48),
            "trailing_bytes": valid + b"extra",
            "truncated_data": valid[:-4],
        }
        good = self.model(files=2)
        for name, content in cases.items():
            with self.subTest(case=name):
                paths = [good[0], self.raw_file(f"{name}.safetensors", content), good[1]]
                os.environ.pop(PARALLEL_HEADERS, None)
                expected = self.outcome(paths)
                self.assertEqual(expected[0], "raised")

                os.environ[PARALLEL_HEADERS] = "1"
                self.assertEqual(self.outcome(paths), expected)

    def test_a_missing_file_raises_what_it_raises_without_the_pass(self):
        paths = self.model(files=2) + [os.path.join(self.temp_dir, "missing.safetensors")]
        expected = self.outcome(paths)
        self.assertEqual(expected[0], "raised")

        os.environ[PARALLEL_HEADERS] = "1"
        self.assertEqual(self.outcome(paths), expected)

    def test_a_failed_pass_reads_every_header_through_the_streamer(self):
        paths = self.model(files=3)
        expected = self.prepare(paths)
        os.environ[PARALLEL_HEADERS] = "1"
        original = safetensors_pytorch._read_header

        def failing_once(path):
            if path == paths[1]:
                raise OSError("EIO")
            return original(path)

        count, reads = self.counting_streamer_reads()
        with count, patch.object(safetensors_pytorch, "_read_header", failing_once), \
                self.assertLogs(safetensors_pytorch.logger, level="DEBUG") as logs:
            self.assertEqual(self.prepare(paths), expected)

        # the size pass and the header pass, each over every file
        self.assertEqual(len(reads), 2)
        self.assertEqual([len(requests) for requests, *_ in reads], [3, 3])
        messages = [record.getMessage() for record in logs.records]
        self.assertTrue(any("could not be read in parallel" in message for message in messages), messages)
        self.assertTrue(any("through the streamer" in message and "header pass end" in message
                            for message in messages), messages)

    def test_the_pass_is_logged_with_timestamps(self):
        paths = self.model(files=2)
        os.environ[PARALLEL_HEADERS] = "1"
        with self.assertLogs(safetensors_pytorch.logger, level="DEBUG") as logs:
            self.prepare(paths)
        messages = [record.getMessage() for record in logs.records]
        self.assertEqual(len(messages), 2, messages)
        self.assertRegex(messages[0], rf"header pass start at {TIMESTAMP}: 2 file\(s\), parallel on 2 thread\(s\)")
        self.assertRegex(messages[1], rf"header pass end at {TIMESTAMP} after [0-9.]+ ms: 2 header\(s\)")

    def test_a_load_streams_the_same_tensors(self):
        paths = self.model()
        os.environ[PARALLEL_HEADERS] = "1"
        expected = {}
        for path in paths:
            expected.update(load_file(path))

        with SafetensorsStreamer() as streamer:
            streamer.stream_files(paths)
            streamed = {name: tensor.clone() for name, tensor in streamer.get_tensors()}

        self.assertEqual(sorted(streamed), sorted(expected))
        for name, tensor in expected.items():
            with self.subTest(tensor=name):
                self.assertEqual(streamed[name].dtype, tensor.dtype)
                self.assertTrue(torch.equal(streamed[name], tensor))


if __name__ == "__main__":
    unittest.main()
