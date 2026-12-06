/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "utils/event_fd/event_fd.h"

#include <gtest/gtest.h>

#include <poll.h>

#include <thread>

namespace runai::llm::streamer::utils
{

namespace
{

bool readable(const EventFd & event, int timeout_ms = 0)
{
    struct pollfd fds[1] = { { event.fd(), POLLIN, 0 } };
    return ::poll(fds, 1, timeout_ms) == 1 && (fds[0].revents & POLLIN) != 0;
}

} // namespace

TEST(EventFd, Polls_Readable_From_A_Signal_Until_It_Is_Drained)
{
    EventFd event;
    ASSERT_GE(event.fd(), 0);
    EXPECT_FALSE(readable(event));

    event.signal();
    event.signal();
    EXPECT_TRUE(readable(event));

    event.drain();
    EXPECT_FALSE(readable(event)) << "one drain takes every signal";

    event.drain();
    EXPECT_FALSE(readable(event)) << "draining nothing neither blocks nor signals";
}

TEST(EventFd, A_Signal_From_Another_Thread_Wakes_A_Poll)
{
    EventFd event;
    ASSERT_GE(event.fd(), 0);

    std::thread signaller([&event]() { event.signal(); });
    EXPECT_TRUE(readable(event, 5000));
    signaller.join();
}

} // namespace runai::llm::streamer::utils
