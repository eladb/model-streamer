/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

namespace runai::llm::streamer::utils
{

// An eventfd that polls readable from signal() until drain(), for a thread that waits on it beside
// other descriptors. Safe to signal from any thread. fd() is -1 when the kernel gave none, and
// signal() and drain() then do nothing.
class EventFd
{
 public:
    EventFd();
    ~EventFd();

    EventFd(const EventFd &) = delete;
    EventFd & operator=(const EventFd &) = delete;

    int fd() const { return _fd; }

    void signal();
    void drain();

 private:
    const int _fd;
};

} // namespace runai::llm::streamer::utils
