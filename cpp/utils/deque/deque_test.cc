/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "utils/deque/deque.h"

#include <gtest/gtest.h>

#include <poll.h>

#include <thread>

namespace runai::llm::streamer::utils
{

TEST(Deque, Try_Pop)
{
    Deque<int> deque;
    int out = 0;

    // empty -> false, non-blocking
    EXPECT_FALSE(deque.try_pop(out));

    deque.push(42);
    EXPECT_TRUE(deque.try_pop(out));
    EXPECT_EQ(out, 42);
    EXPECT_FALSE(deque.try_pop(out));   // drained again

    deque.push(1);
    deque.push(2);
    deque.push(3);
    EXPECT_TRUE(deque.try_pop(out)); EXPECT_EQ(out, 1);   // FIFO
    EXPECT_TRUE(deque.try_pop(out)); EXPECT_EQ(out, 2);
    EXPECT_TRUE(deque.try_pop(out)); EXPECT_EQ(out, 3);
    EXPECT_FALSE(deque.try_pop(out));
}

TEST(Deque, Try_Pop_After_Stop_Returns_False)
{
    Deque<int> deque;
    deque.push(7);
    deque.stop(1);   // stopped: unresolved messages are dropped

    int out = 0;
    // stopped -> try_pop returns false (and does not consume the stop token needed by pop())
    EXPECT_FALSE(deque.try_pop(out));
    // a blocking pop() still observes the shutdown and returns false without blocking
    EXPECT_FALSE(deque.pop(out));
}

namespace
{

bool readable(const EventFd & event, int timeout_ms = 0)
{
    struct pollfd fds[1] = { { event.fd(), POLLIN, 0 } };
    return ::poll(fds, 1, timeout_ms) == 1;
}

} // namespace

TEST(Deque, An_Armed_Deque_Signals_Its_Next_Push_Only)
{
    Deque<int> deque;
    EventFd event;
    ASSERT_GE(event.fd(), 0);

    ASSERT_TRUE(deque.arm(event));
    EXPECT_FALSE(readable(event));

    deque.push(1);
    EXPECT_TRUE(readable(event));

    event.drain();
    deque.push(2);
    EXPECT_FALSE(readable(event)) << "a push after the armed one signalled again";
}

TEST(Deque, A_Queued_Message_Leaves_Nothing_To_Arm)
{
    Deque<int> deque;
    EventFd event;
    ASSERT_GE(event.fd(), 0);

    deque.push(1);
    EXPECT_FALSE(deque.arm(event));

    int out = 0;
    ASSERT_TRUE(deque.try_pop(out));
    EXPECT_TRUE(deque.arm(event));

    deque.stop(1);
    EXPECT_FALSE(deque.arm(event));
}

TEST(Deque, A_Push_From_Another_Thread_Wakes_An_Armed_Poll)
{
    Deque<int> deque;
    EventFd event;
    ASSERT_GE(event.fd(), 0);
    ASSERT_TRUE(deque.arm(event));

    std::thread pusher([&deque]() { deque.push(1); });
    EXPECT_TRUE(readable(event, 5000));
    pusher.join();

    int out = 0;
    EXPECT_TRUE(deque.try_pop(out));
    EXPECT_EQ(out, 1);
}

} // namespace runai::llm::streamer::utils
