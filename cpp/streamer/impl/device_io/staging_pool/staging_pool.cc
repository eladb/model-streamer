/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "streamer/impl/device_io/staging_pool/staging_pool.h"

#include <algorithm>
#include <exception>
#include <utility>

#include "common/exception/exception.h"
#include "utils/logging/logging.h"

namespace runai::llm::streamer::impl
{

namespace
{

// Settled once, so every size and address in this class is already a multiple of the alignment and
// no caller has to remember. Buffer n starts n * buffer_bytesize into the slab, so the SIZE has to be
// a multiple too - aligning only the base would leave every later buffer out of step.
StagingPool::Params normalised(StagingPool::Params params)
{
    params.alignment = std::max<size_t>(params.alignment, 1);

    ASSERT((params.alignment & (params.alignment - 1)) == 0)
        << "a staging alignment of " << params.alignment << " is not a power of two, and the aligned"
           " start in add_slab would be wrong rather than refused";

    params.buffer_bytesize = ((params.buffer_bytesize + params.alignment - 1) / params.alignment)
                           * params.alignment;
    return params;
}

} // namespace

StagingPool::StagingPool(std::shared_ptr<device::Device> device, Params params) :
    _device(std::move(device)),
    _params(normalised(params))
{
}

// No copy to wait for: a buffer comes back only after its copy's event was synchronised, so every
// buffer being back - which is this class's precondition - already means no DMA is reading out of
// this memory. The slabs are freed by their owners.
StagingPool::~StagingPool()
{
    // Before anything is freed: the prefill thread finishing its pin still publishes into _slabs.
    if (_prefill_thread.joinable())
    {
        {
            const std::lock_guard<std::mutex> guard(_mutex);
            _stopped = true;
        }

        _prefill_thread.join();
    }

    // A slab a retired buffer came from is released from its owner rather than freed: an enqueued copy
    // or a plugin read may still be touching it, and nothing left can say when that stops. The memory
    // is lost for the life of the process - the alternative is freeing it under a live write.
    size_t leaked_slabs = 0;
    size_t leaked_bytes = 0;

    for (const auto index : _leaked_slabs)
    {
        if (index < _slabs.size())
        {
            LOG(DEBUG) << "[RunAI Streamer] leaking staging slab " << index << " of "
                       << _slabs[index].bytesize << " bytes";
            leaked_bytes += _slabs[index].bytesize;
            ++leaked_slabs;
            (void)_slabs[index].memory.release();
        }
    }

    // ONE line an operator can alert on, rather than one per slab saying the same thing. The per-slab
    // detail stays at DEBUG for whoever is diagnosing rather than watching.
    if (leaked_slabs > 0)
    {
        LOG(ERROR) << "[RunAI Streamer] leaked " << leaked_slabs << " staging slab(s), "
                   << utils::logging::human_readable_size(leaked_bytes) << " of pinned memory, for the"
                   << " life of this process: a retired buffer was cut from each and something may still"
                   << " be reading or writing it. Restart once the cause is cleared.";
    }
}

bool StagingPool::hand_out(StagingBuffer & out)
{
    if (_free.empty())
    {
        return false;
    }

    out = _buffers[_free.front()];
    _free.pop_front();
    return true;
}

unsigned StagingPool::plan_slab(size_t & bytesize, unsigned limit) const
{
    bytesize = 0;

    const unsigned room = _params.max_buffers - static_cast<unsigned>(_buffers.size()) - _reserved;
    if (room == 0 || limit == 0)
    {
        return 0;
    }

    // A pool of zero sized buffers would divide by zero below, which is SIGFPE rather than an error
    // the caller can see. Reported as no room, which both callers turn into barren().
    if (_params.buffer_bytesize == 0)
    {
        return 0;
    }

    // Rounded UP to whole buffers. The slab size says how much to register at ONCE, so dividing it
    // down lets a buffer a few kilobytes past a divisor halve the buffers per registration: 8 MiB
    // plus a block against a 16 MiB slab gives one instead of two, and the same pinned total then
    // costs twice as many pinnings. Pinning is the expensive part, so a slightly larger slab is the
    // cheaper way to be wrong.
    //
    // Divided first and carried in size_t. One caller takes slab_bytesize from the environment, where
    // it is bounded only by SIZE_MAX: adding buffer_bytesize - 1 to it wraps, and the division then
    // answers the opposite of what the rounding is for. The cast comes after the clamp for the same
    // reason.
    const size_t whole = _params.slab_bytesize / _params.buffer_bytesize
                       + (_params.slab_bytesize % _params.buffer_bytesize != 0 ? 1 : 0);

    unsigned per_slab = static_cast<unsigned>(std::min<size_t>(whole, std::min(room, limit)));

    // At least one, because a slab smaller than a buffer still has to hold one. Without this a pool
    // whose slab size was never set reports no room and goes barren instead of working.
    per_slab = std::max(per_slab, 1u);

    // Plus the slack the aligned start costs. The slab is allocated wherever the host allocator puts
    // it, so up to alignment - 1 bytes of the front are unusable and the buffers would not all fit
    // without this.
    bytesize = static_cast<size_t>(per_slab) * _params.buffer_bytesize + _params.alignment - 1;
    return per_slab;
}

common::ResponseCode StagingPool::add_slab(size_t bytesize, unsigned per_slab, StagingBuffer & out)
{
    void * base = nullptr;
    const auto code = _device->host_alloc(bytesize, &base);
    if (code != common::ResponseCode::Success)
    {
        return code;
    }

    // Owned from here, so every path out frees it - including the one below that decides this slab
    // is no longer wanted, and a throw.
    device::OwnedPinned slab(base, device::PinnedDeleter{_device});

    const std::lock_guard<std::mutex> guard(_mutex);

    // Another consumer may have registered a slab while this one was pinning. The window is a
    // promise about how much memory is pinned at once, so the late slab is freed rather than
    // published. Nothing in the streamer shares a pool between consumers, so this costs nothing.
    if (_buffers.size() + _reserved + per_slab <= _params.max_buffers)
    {
        publish(std::move(slab), bytesize, per_slab);
    }

    hand_out(out);
    return common::ResponseCode::Success;
}

void StagingPool::publish(device::OwnedPinned slab, size_t bytesize, unsigned per_slab)
{
    char * const base = static_cast<char *>(slab.get());

    _slabs.push_back(SlabRecord{ std::move(slab), bytesize });

    // Taken after the push, so it names the slab these buffers are cut from. Slabs are never
    // removed, so it stays this slab's index for the life of the pool.
    const auto slab_index = static_cast<unsigned>(_slabs.size() - 1);

    // The first aligned address in the slab. The registration below still names the whole slab,
    // so the bytes in front of this are registered and simply never read into.
    char * const first = base + ((-reinterpret_cast<uintptr_t>(base)) % _params.alignment);

    for (unsigned i = 0; i < per_slab; ++i)
    {
        StagingBuffer buffer;
        buffer.data = first + static_cast<size_t>(i) * _params.buffer_bytesize;
        buffer.bytesize = _params.buffer_bytesize;
        buffer.index = static_cast<unsigned>(_buffers.size());
        buffer.slab = slab_index;

        _buffers.push_back(buffer);
        _free.push_back(buffer.index);
    }

    wake();

    // Once per slab, so bounded by the ceiling and not by traffic. Pinned memory is never given
    // back, so this line is the record of what a run settled on - and the only way to see that a
    // pool grew past what its window needed.
    LOG(DEBUG) << "[RunAI Streamer] staging pool grew to " << _buffers.size() << " buffers ("
              << utils::logging::human_readable_size(_buffers.size() * _params.buffer_bytesize)
              << " pinned, " << _slabs.size() << " registrations)";
}

bool StagingPool::prefill_pending() const
{
    return _reserved > 0 || _prefill_left > 0;
}

void StagingPool::prefill(unsigned buffers, std::shared_ptr<void> until_pinned)
{
    const std::lock_guard<std::mutex> guard(_mutex);

    if (!_prefill_requested && !_stopped)
    {
        _prefill_requested = true;
        start_prefill(buffers);
    }

    if (until_pinned != nullptr && prefill_pending())
    {
        _until_pinned.push_back(std::move(until_pinned));
    }
}

void StagingPool::start_prefill(unsigned buffers)
{
    const unsigned target = std::min(buffers, _params.max_buffers);
    if (target <= _buffers.size() + _reserved)
    {
        return;
    }
    _prefill_left = target - static_cast<unsigned>(_buffers.size()) - _reserved;

    _prefill_start_time = std::chrono::steady_clock::now();
    LOG(DEBUG) << "[RunAI Streamer] prepin start: pinning " << _prefill_left << " staging buffers of "
               << utils::logging::human_readable_size(_params.buffer_bytesize) << " ("
               << utils::logging::human_readable_size(static_cast<size_t>(_prefill_left) * _params.buffer_bytesize)
               << "), pool at " << _buffers.size() << " of " << _params.max_buffers;

    try
    {
        _prefill_thread = std::thread([this]() { prefill_slabs(); });
    }
    catch (const std::exception & e)
    {
        LOG(WARNING) << "[RunAI Streamer] prepin cannot start its thread: " << e.what();
        _prefill_left = 0;
    }
}

void StagingPool::prefill_slabs()
{
    auto code = common::ResponseCode::Success;
    unsigned held = 0;   // reserved and not yet given back

    // An exception escaping a thread's body terminates the process, and the mock's driver calls throw.
    try
    {
        // A thread does not inherit a context, and pinning runs in one.
        code = _device->bind_thread();

        while (code == common::ResponseCode::Success)
        {
            size_t bytesize = 0;
            {
                const std::lock_guard<std::mutex> guard(_mutex);

                held = _stopped ? 0 : plan_slab(bytesize, _prefill_left);
                if (held == 0)
                {
                    break;
                }

                _prefill_left -= held;
                _reserved += held;
            }

            void * base = nullptr;
            code = _device->host_alloc(bytesize, &base);

            bool more = false;
            {
                const std::lock_guard<std::mutex> guard(_mutex);

                const unsigned per_slab = held;
                _reserved -= held;
                held = 0;

                if (code == common::ResponseCode::Success)
                {
                    publish(device::OwnedPinned(base, device::PinnedDeleter{_device}), bytesize, per_slab);
                    more = _prefill_left > 0 && !_stopped;
                }
            }

            _ready.notify_all();

            if (more)
            {
                std::this_thread::sleep_for(prefill_pause);
            }
        }
    }
    catch (...)
    {
        code = common::ResponseCode::UnknownError;

        const std::lock_guard<std::mutex> guard(_mutex);
        _reserved -= held;
    }

    std::vector<std::shared_ptr<void>> until_pinned;
    {
        const std::lock_guard<std::mutex> guard(_mutex);

        // From here consumers pin whatever is still missing on demand, and meet a failed pin where a
        // read can report it.
        _prefill_left = 0;
        until_pinned.swap(_until_pinned);
        wake();

        if (code != common::ResponseCode::Success)
        {
            LOG(WARNING) << "[RunAI Streamer] prepin stopped early (" << code << "); the rest of the"
                         << " staging pool is pinned on demand";
        }

        const auto elapsed = std::chrono::duration_cast<std::chrono::milliseconds>(
            std::chrono::steady_clock::now() - _prefill_start_time);
        LOG(DEBUG) << "[RunAI Streamer] prepin end: staging pool at " << _buffers.size() << " of "
                   << _params.max_buffers << " buffers ("
                   << utils::logging::human_readable_size(_buffers.size() * _params.buffer_bytesize)
                   << " pinned, " << _slabs.size() << " registrations) after " << elapsed.count()
                   << " ms";
    }

    _ready.notify_all();
    until_pinned.clear();
}

common::ResponseCode StagingPool::barren() const
{
    LOG(ERROR) << "[RunAI Streamer] a staging pool of " << _params.max_buffers
               << " buffers of " << _params.buffer_bytesize << " bytes can hold nothing";

    // UnknownError, because it is OUR bug and not a parameter any caller can set: the block size is
    // clamped by the config and the window is a constant. A caller cannot act on this, and should
    // trust nothing else it was told.
    return common::ResponseCode::UnknownError;
}

common::ResponseCode StagingPool::try_acquire(StagingBuffer & out)
{
    out = StagingBuffer{};

    size_t bytesize = 0;
    unsigned per_slab = 0;

    {
        const std::lock_guard<std::mutex> guard(_mutex);

        if (_stopped || hand_out(out))
        {
            return common::ResponseCode::Success;
        }

        // The next slab is a prefill thread's. Pinning one here as well is what would take the pool
        // past the memory it pins without a prefill.
        if (prefill_pending())
        {
            return common::ResponseCode::Success;
        }

        per_slab = plan_slab(bytesize);
        if (per_slab == 0)
        {
            if (_buffers.empty())
            {
                return barren();
            }

            if (_retired >= _buffers.size())
            {
                // No slab is coming and every buffer is retired, so nothing is ever coming back. An
                // invalid buffer would read as "try again later", and the caller would keep trying
                // for the rest of the load.
                return _retired_code;
            }

            // At the ceiling with everything in flight. out stays invalid, which is not an error.
            return common::ResponseCode::Success;
        }
    }

    return add_slab(bytesize, per_slab, out);
}

common::ResponseCode StagingPool::acquire(StagingBuffer & out)
{
    out = StagingBuffer{};

    while (true)
    {
        size_t bytesize = 0;
        unsigned per_slab = 0;

        {
            std::unique_lock<std::mutex> lock(_mutex);

            if (_stopped || hand_out(out))
            {
                return common::ResponseCode::Success;
            }

            if (prefill_pending())
            {
                _ready.wait(lock);
                continue;
            }

            per_slab = plan_slab(bytesize);
            if (per_slab == 0)
            {
                if (_buffers.empty())
                {
                    return barren();
                }

                if (_retired >= _buffers.size())
                {
                    // No slab is coming and every buffer is retired, so no release can ever come.
                    // Waiting here is what would leave a submission undrained.
                    return _retired_code;
                }

                // Everything is in flight and the pool is at its ceiling, so no slab is coming: the
                // only way forward is a buffer coming back. These threads have nothing else to do,
                // unlike an async engine's worker, so they wait rather than spin.
                _ready.wait(lock);
                continue;
            }
        }

        const auto code = add_slab(bytesize, per_slab, out);
        if (code != common::ResponseCode::Success)
        {
            return code;
        }

        if (out.valid())
        {
            return common::ResponseCode::Success;
        }

        // The slab was dropped because another consumer filled the window first. Go round: either
        // one of its buffers is free, or this thread waits for one.
    }
}

void StagingPool::retire(const StagingBuffer & buffer, common::ResponseCode code)
{
    {
        const std::lock_guard<std::mutex> guard(_mutex);

        ++_retired;
        if (_retired_code == common::ResponseCode::Success)
        {
            _retired_code = code;   // the first reason is the real one; later ones are consequences
        }

        // Its slab outlives this pool: freeing memory a copy may still be reading is undefined, and
        // the wait that would have proved otherwise is what failed.
        _leaked_slabs.insert(buffer.slab);

        // NOT "the device": a buffer is retired whenever something that may still be writing into it
        // cannot be waited for. That is a stalled device copy, and also an object read the backend
        // never reported. The code says which.
        LOG(ERROR) << "[RunAI Streamer] staging buffer " << buffer.index << " is retained because a"
                   << " reader or writer may still be using it (" << code << "). The pool is down to "
                   << (_buffers.size() - _retired) << " of " << _buffers.size() << " buffers."
                   << " Restart the streamer once the cause is cleared: a retained buffer is never"
                   << " recovered.";
    }

    // Wakes anyone parked in acquire(): if that was the last buffer, they must now be told rather
    // than keep waiting for it.
    _ready.notify_all();
}

void StagingPool::release(const StagingBuffer & buffer)
{
    {
        const std::lock_guard<std::mutex> guard(_mutex);

        if (_free.size() >= _buffers.size())
        {
            // Only reachable by returning a buffer twice, or one that was never taken. Dropping it
            // loses a buffer; handing it out twice would give two readers the same memory.
            LOG(ERROR) << "[RunAI Streamer] staging buffer " << buffer.index << " returned to a full pool";
            return;
        }

        _free.push_back(buffer.index);
        wake();
    }

    _ready.notify_one();
}

void StagingPool::stop()
{
    {
        const std::lock_guard<std::mutex> guard(_mutex);
        _stopped = true;
        wake();
    }

    _ready.notify_all();
}

bool StagingPool::arm_wake(int & fd)
{
    const std::lock_guard<std::mutex> guard(_mutex);

    if (_stopped || !_free.empty() || !prefill_pending())
    {
        return false;
    }

    if (_wake == nullptr)
    {
        _wake = std::make_unique<utils::EventFd>();
    }

    if (_wake->fd() < 0)
    {
        return false;
    }

    // A signal left by an earlier arming whose consumer woke for something else.
    _wake->drain();
    _wake_armed = true;
    fd = _wake->fd();
    return true;
}

void StagingPool::wake()
{
    if (_wake_armed)
    {
        _wake_armed = false;
        _wake->signal();
    }
}

size_t StagingPool::buffer_bytesize() const
{
    return _params.buffer_bytesize;
}

StagingPool::Slab StagingPool::slab_at(unsigned index) const
{
    const std::lock_guard<std::mutex> guard(_mutex);

    if (index >= _slabs.size())
    {
        return Slab{};
    }

    return Slab{ _slabs[index].memory.get(), _slabs[index].bytesize };
}

unsigned StagingPool::retired() const
{
    const std::lock_guard<std::mutex> guard(_mutex);
    return _retired;
}

unsigned StagingPool::created() const
{
    const std::lock_guard<std::mutex> guard(_mutex);
    return static_cast<unsigned>(_buffers.size());
}

unsigned StagingPool::slabs() const
{
    const std::lock_guard<std::mutex> guard(_mutex);
    return static_cast<unsigned>(_slabs.size());
}

bool StagingPool::prefilling() const
{
    const std::lock_guard<std::mutex> guard(_mutex);
    return prefill_pending();
}

} // namespace runai::llm::streamer::impl
