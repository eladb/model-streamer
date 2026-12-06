# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

load("//:rules.bzl", "runai_cc_auto_library", "runai_cc_test")

runai_cc_auto_library(
    name = "event_fd",
    deps = [
        "//utils/logging",
    ],
)

runai_cc_test(
    name = "event_fd_test",
    srcs = ["event_fd_test.cc"],
    deps = [
        ":event_fd",
    ],
)
