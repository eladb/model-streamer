/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "utils/event_fd/event_fd.h"

#include <sys/eventfd.h>
#include <unistd.h>

#include <cerrno>
#include <cstdint>
#include <cstring>

#include "utils/logging/logging.h"

namespace runai::llm::streamer::utils
{

EventFd::EventFd() :
    _fd(::eventfd(0, EFD_NONBLOCK | EFD_CLOEXEC))
{
    if (_fd < 0)
    {
        LOG(WARNING) << "[RunAI Streamer] eventfd failed: " << std::strerror(errno);
    }
}

EventFd::~EventFd()
{
    if (_fd >= 0)
    {
        ::close(_fd);
    }
}

void EventFd::signal()
{
    if (_fd < 0)
    {
        return;
    }

    // Refused only at a count of 2^64 - 2, which is still readable.
    const uint64_t one = 1;
    const ssize_t written = ::write(_fd, &one, sizeof(one));
    (void)written;
}

void EventFd::drain()
{
    if (_fd < 0)
    {
        return;
    }

    // EAGAIN when nothing was signalled, which leaves it as drained as a read would.
    uint64_t count = 0;
    const ssize_t got = ::read(_fd, &count, sizeof(count));
    (void)got;
}

} // namespace runai::llm::streamer::utils
