# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import os
import unittest
from unittest.mock import MagicMock, patch

from runai_model_streamer.libstreamer import (
    RUNAI_FILE_STREAMER_DEVICE_CPU,
    RUNAI_FILE_STREAMER_DEVICE_CUDA,
    dll,
)
from runai_model_streamer.libstreamer.libstreamer import (
    FILE_ACCESS_ERROR_CODE,
    SUCCESS_ERROR_CODE,
    TIMED_OUT_ERROR_CODE,
    prepin_enabled,
    runai_end,
    runai_prepin,
    runai_prepin_wait,
    runai_start,
)


class TestPrepinBinding(unittest.TestCase):
    def setUp(self):
        self.streamer = runai_start()
        self.addCleanup(runai_end, self.streamer)

    def test_the_library_takes_a_request(self):
        for device_type in (RUNAI_FILE_STREAMER_DEVICE_CUDA, RUNAI_FILE_STREAMER_DEVICE_CPU):
            with self.subTest(device_type=device_type):
                self.assertTrue(runai_prepin(self.streamer, [__file__], os.path.getsize(__file__), device_type))
                self.assertTrue(runai_prepin(self.streamer, [], 0, device_type))

    def test_a_library_without_the_call_is_not_asked(self):
        with patch.object(dll, "fn_runai_prepin", None):
            self.assertFalse(runai_prepin(self.streamer, [__file__], 0, RUNAI_FILE_STREAMER_DEVICE_CUDA))

    def test_values_that_do_not_fit_are_not_passed(self):
        call = MagicMock(return_value=SUCCESS_ERROR_CODE)
        with patch.object(dll, "fn_runai_prepin", call):
            self.assertFalse(runai_prepin(self.streamer, [__file__], 0, 99))
            self.assertFalse(runai_prepin(self.streamer, [__file__], 0, RUNAI_FILE_STREAMER_DEVICE_CUDA, -1))
            self.assertFalse(runai_prepin(self.streamer, [__file__], 0, RUNAI_FILE_STREAMER_DEVICE_CUDA, 1 << 31))
            self.assertFalse(runai_prepin(self.streamer, [__file__], -1, RUNAI_FILE_STREAMER_DEVICE_CUDA))
            self.assertFalse(runai_prepin(self.streamer, [__file__], 1 << 64, RUNAI_FILE_STREAMER_DEVICE_CUDA))
        call.assert_not_called()

    def test_a_code_the_library_returns_is_answered_false(self):
        with patch.object(dll, "fn_runai_prepin", MagicMock(return_value=FILE_ACCESS_ERROR_CODE)):
            self.assertFalse(runai_prepin(self.streamer, [__file__], 0, RUNAI_FILE_STREAMER_DEVICE_CUDA))

    def test_paths_and_device_reach_the_library(self):
        call = MagicMock(return_value=SUCCESS_ERROR_CODE)
        with patch.object(dll, "fn_runai_prepin", call):
            self.assertTrue(runai_prepin(self.streamer, ["/a", "/b"], 4096, RUNAI_FILE_STREAMER_DEVICE_CUDA, 2))
        streamer, paths, count, bytesize, device = call.call_args.args
        self.assertEqual([paths[i] for i in range(count)], [b"/a", b"/b"])
        self.assertEqual(bytesize.value, 4096)
        self.assertEqual((device.type, device.id), (RUNAI_FILE_STREAMER_DEVICE_CUDA, 2))

    def test_enabled_only_by_one(self):
        for value, expected in ((None, False), ("0", False), ("true", False), ("", False), ("1", True)):
            with self.subTest(value=value):
                environment = {} if value is None else {"RUNAI_STREAMER_PREPIN": value}
                with patch.dict(os.environ, environment, clear=True):
                    self.assertEqual(prepin_enabled(), expected)


class TestPrepinWaitBinding(unittest.TestCase):
    def setUp(self):
        self.streamer = runai_start()
        self.addCleanup(runai_end, self.streamer)

    def test_nothing_pinning_is_done_at_once(self):
        self.assertTrue(runai_prepin_wait(self.streamer, 1000))
        self.assertTrue(runai_prepin(self.streamer, [__file__], os.path.getsize(__file__),
                                     RUNAI_FILE_STREAMER_DEVICE_CUDA))
        self.assertTrue(runai_prepin_wait(self.streamer, 1000))

    def test_the_two_answers_and_anything_else(self):
        for code, expected in ((SUCCESS_ERROR_CODE, True), (TIMED_OUT_ERROR_CODE, False),
                               (FILE_ACCESS_ERROR_CODE, None)):
            with self.subTest(code=code):
                with patch.object(dll, "fn_runai_prepin_wait", MagicMock(return_value=code)):
                    self.assertIs(runai_prepin_wait(self.streamer, 10), expected)

    def test_a_library_without_the_call_cannot_say(self):
        with patch.object(dll, "fn_runai_prepin_wait", None):
            self.assertIsNone(runai_prepin_wait(self.streamer, 10))

    def test_the_bound_is_never_0_which_the_library_reads_as_none(self):
        call = MagicMock(return_value=SUCCESS_ERROR_CODE)
        with patch.object(dll, "fn_runai_prepin_wait", call):
            runai_prepin_wait(self.streamer, 0)
            runai_prepin_wait(self.streamer, 1 << 40)
        bounds = [args.args[1].value for args in call.call_args_list]
        self.assertEqual(bounds, [1, (1 << 32) - 1])


if __name__ == "__main__":
    unittest.main()
