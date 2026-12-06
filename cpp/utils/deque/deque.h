/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <deque>
#include <mutex>
#include <utility>

#include "utils/event_fd/event_fd.h"
#include "utils/logging/logging.h"
#include "utils/semaphore/semaphore.h"

namespace runai::llm::streamer::utils
{

template <typename Message>
struct Deque
{
    void push(Message && message)
    {
        {
            const auto lock = std::unique_lock<std::mutex>(_mutex);

            ASSERT(!_stopped) << "Pushing a message to an already stopped queue";

            _deque.push_back(std::move(message));

            if (_armed != nullptr)
            {
                _armed->signal();
                _armed = nullptr;
            }
        }

        _sem.post(); // notify about the new message
    }

    // For a consumer that polls other descriptors as well: true, and the next push() signals `event`;
    // false, arming nothing, when a message is already queued or the deque is stopped. Signalled under
    // the lock, so a pusher is done with `event` before the message can be popped.
    bool arm(EventFd & event)
    {
        const auto lock = std::unique_lock<std::mutex>(_mutex);

        if (_stopped || !_deque.empty())
        {
            return false;
        }

        _armed = &event;
        return true;
    }

    bool pop(/* out */ Message & message)
    {
        _sem.wait(); // wait for a message

        const auto lock = std::unique_lock<std::mutex>(_mutex);

        if (_stopped)
        {
            return false;
        }

        /* out */ message = std::move(_deque.front());
        _deque.pop_front();

        return true;
    }

    // Non-blocking pop: return false immediately when there is no message (or the deque is stopped),
    // otherwise pop the front message and return true. Lets a worker check for new work without parking.
    bool try_pop(/* out */ Message & message)
    {
        if (!_sem.try_wait())
        {
            return false; // no pending token -> empty and not woken by stop()
        }

        const auto lock = std::unique_lock<std::mutex>(_mutex);

        if (_stopped)
        {
            _sem.post(); // return the stop token so a blocking pop() still observes the shutdown
            return false;
        }

        /* out */ message = std::move(_deque.front());
        _deque.pop_front();

        return true;
    }

    // any unresolved messages in the deque will be dropped
    void stop(unsigned times) // `times` is the number of times to increment the semaphore
    {
        {
            const auto lock = std::unique_lock<std::mutex>(_mutex);

            if (_deque.size() != 0)
            {
                LOG(DEBUG) << "Stopping a `Deque` with unresolved messages";
            }
            _stopped = true;
        }

        for (unsigned i = 0; i < times; ++i)
        {
            _sem.post();
        }
    }

    unsigned size() const // get the current size of the deque
    {
        const auto lock = std::unique_lock<std::mutex>(_mutex);

        return _deque.size();
    }

 private:
    Semaphore _sem = 0; // no messages are available
    std::deque<Message> _deque;
    bool _stopped = false;
    EventFd * _armed = nullptr;
    mutable std::mutex _mutex; // guarding `_deque`, `_stopped` and `_armed`
};

} // namespace runai::llm::streamer::utils
