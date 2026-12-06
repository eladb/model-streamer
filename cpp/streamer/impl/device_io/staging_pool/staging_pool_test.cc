/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "streamer/impl/device_io/staging_pool/staging_pool.h"

#include <gtest/gtest.h>

#include <poll.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <deque>
#include <limits>
#include <memory>
#include <thread>
#include <vector>

#include "common/exception/exception.h"
#include "device/mock/mock_device.h"

namespace runai::llm::streamer::impl
{

namespace
{

constexpr size_t Buffer = 4096;
constexpr size_t Slab = 4 * Buffer;   // four buffers per slab

StagingPool::Params params(unsigned max_buffers, size_t slab = Slab)
{
    StagingPool::Params p;
    p.buffer_bytesize = Buffer;
    p.slab_bytesize = slab;
    p.max_buffers = max_buffers;
    return p;
}

class StagingPoolTest : public ::testing::Test
{
 protected:
    std::shared_ptr<device::MockDevice> _mock = std::make_shared<device::MockDevice>();
};

} // namespace

// --- alignment ---------------------------------------------------------------------------------

// Every buffer must be usable by a DIRECT read, which needs its address aligned to the mount's
// block. Neither the host allocator nor this pool would give that otherwise: pinned memory is page
// aligned, which is not enough for a mount whose block is larger than a page.
TEST_F(StagingPoolTest, Every_Buffer_Is_Aligned)
{
    constexpr size_t Alignment = 16384;   // larger than a page, so the allocator cannot supply it

    auto p = params(8);
    p.alignment = Alignment;

    StagingPool pool(_mock, p);

    std::vector<StagingBuffer> taken;
    for (unsigned i = 0; i < 8; ++i)
    {
        StagingBuffer buffer;
        ASSERT_EQ(pool.try_acquire(buffer), common::ResponseCode::Success);
        ASSERT_TRUE(buffer.valid()) << "buffer " << i;
        taken.push_back(buffer);
    }

    for (const auto & buffer : taken)
    {
        EXPECT_EQ(reinterpret_cast<uintptr_t>(buffer.data) % Alignment, 0u)
            << "a direct read into this buffer would be refused with EINVAL";
    }
}

// Buffer n starts n * buffer_bytesize into the slab, so the SIZE has to be a multiple of the
// alignment as well - aligning only the base would leave every later buffer out of step.
TEST_F(StagingPoolTest, A_Buffer_Is_Rounded_Up_To_The_Alignment)
{
    auto p = params(2);
    p.buffer_bytesize = 4097;   // one byte past a page
    p.alignment = 4096;

    StagingPool pool(_mock, p);

    StagingBuffer buffer;
    ASSERT_EQ(pool.try_acquire(buffer), common::ResponseCode::Success);

    EXPECT_EQ(buffer.bytesize, 8192u) << "a buffer that is not a multiple cannot tile the slab";
}

// A BUFFER A LITTLE OVER A DIVISOR MUST NOT HALVE THE BUFFERS PER REGISTRATION.
//
// The slab size says how much to register at once. Dividing it DOWN means a buffer a few kilobytes
// past a divisor packs one buffer per slab instead of two, and the same pinned total then costs
// twice as many pinnings - which is the expensive part. A slightly larger slab is the cheaper miss.
TEST_F(StagingPoolTest, A_Slab_Rounds_Up_To_Whole_Buffers)
{
    auto p = params(4, 4 * Buffer);
    p.buffer_bytesize = Buffer + 8;   // 4 of these do not fit in a slab of 4 plain ones

    StagingPool pool(_mock, p);

    StagingBuffer buffer;
    ASSERT_EQ(pool.try_acquire(buffer), common::ResponseCode::Success);

    EXPECT_EQ(pool.created(), 4u) << "rounding down would carve three, and pin a fourth slab later";
    EXPECT_EQ(_mock->host_allocs, 1u);
}

// THE ROUNDING MUST NOT WRAP. slab_bytesize is read from the environment and bounded only by
// SIZE_MAX, and rounding up by adding buffer_bytesize - 1 before dividing overflows there. The
// division then answers 0, and the pool carves ONE buffer per slab - a slab pinned per buffer, which
// is the opposite of what the rounding is for.
TEST_F(StagingPoolTest, A_Slab_Too_Large_To_Round_Up_Still_Fills_The_Pool)
{
    StagingPool pool(_mock, params(4, std::numeric_limits<size_t>::max()));

    StagingBuffer buffer;
    ASSERT_EQ(pool.try_acquire(buffer), common::ResponseCode::Success);

    EXPECT_EQ(pool.created(), 4u) << "the slab size wrapped, so one buffer was carved";
    EXPECT_EQ(_mock->host_allocs, 1u);
}

// A SLAB TOO SMALL FOR ONE BUFFER STILL HOLDS ONE.
//
// Params::slab_bytesize defaults to 0, so this is what a caller that sets the buffer size and forgets
// the slab gets. Rounding up answers 0 buffers there, and plan_slab would report no room - which both
// callers turn into barren(), a pool that refuses every acquire for the life of the streamer. The
// floor is the only thing between those two, and it is one line nothing else defends.
TEST_F(StagingPoolTest, A_Slab_Smaller_Than_A_Buffer_Still_Carves_One)
{
    StagingPool pool(_mock, params(4, 0 /* slab */));

    StagingBuffer buffer;
    ASSERT_EQ(pool.try_acquire(buffer), common::ResponseCode::Success) << "the pool went barren";
    EXPECT_TRUE(buffer.valid());

    EXPECT_EQ(pool.created(), 1u);
    EXPECT_EQ(_mock->host_allocs, 1u);
}

// Nothing is pinned until a buffer is asked for, so a load with no device destination costs
// nothing at all.
TEST_F(StagingPoolTest, Allocates_Nothing_Until_Asked)
{
    StagingPool pool(_mock, params(16));

    EXPECT_EQ(_mock->host_allocs, 0u);
    EXPECT_EQ(pool.created(), 0u);
}

// One registration covers a whole slab, not one per buffer - the fixed per-call cost is the reason
// slabs exist.
TEST_F(StagingPoolTest, One_Registration_Per_Slab)
{
    StagingPool pool(_mock, params(16));

    StagingBuffer first;
    ASSERT_EQ(pool.try_acquire(first), common::ResponseCode::Success);
    ASSERT_TRUE(first.valid());

    EXPECT_EQ(_mock->host_allocs, 1u);
    EXPECT_EQ(_mock->host_alloc_sizes.front(), Slab);
    EXPECT_EQ(pool.created(), 4u);        // the whole slab is carved at once
}

TEST_F(StagingPoolTest, Buffers_Are_Carved_From_The_Slab_In_Order)
{
    StagingPool pool(_mock, params(4));

    std::vector<StagingBuffer> taken;
    for (unsigned i = 0; i < 4; ++i)
    {
        StagingBuffer buffer;
        ASSERT_EQ(pool.try_acquire(buffer), common::ResponseCode::Success);
        ASSERT_TRUE(buffer.valid());
        taken.push_back(buffer);
    }

    EXPECT_EQ(_mock->host_allocs, 1u);
    for (unsigned i = 1; i < 4; ++i)
    {
        EXPECT_EQ(taken[i].data, taken[i - 1].data + Buffer);
    }
}

// A buffer names the slab it was cut from, and that slab's memory contains it.
//
// This is what lets a reader register a slab once with the kernel and then name it by index per read.
// An index that pointed at the wrong slab would read into memory the kernel never registered - which
// the kernel rejects, but only at run time and only on the hosts that use fixed reads.
TEST_F(StagingPoolTest, A_Buffer_Names_The_Slab_It_Came_From)
{
    StagingPool pool(_mock, params(8));   // two slabs of four

    std::vector<StagingBuffer> taken;
    for (unsigned i = 0; i < 8; ++i)
    {
        StagingBuffer buffer;
        ASSERT_EQ(pool.try_acquire(buffer), common::ResponseCode::Success);
        ASSERT_TRUE(buffer.valid());
        taken.push_back(buffer);
    }

    ASSERT_EQ(pool.slabs(), 2u) << "this test wants two slabs, or it proves nothing about the index";

    for (const auto & buffer : taken)
    {
        const auto slab = pool.slab_at(buffer.slab);
        ASSERT_TRUE(slab.valid()) << "buffer " << buffer.index << " names slab " << buffer.slab
                                  << ", which the pool does not have";

        const auto * const base = static_cast<const char *>(slab.base);
        EXPECT_GE(buffer.data, base);
        EXPECT_LE(buffer.data + buffer.bytesize, base + slab.bytesize)
            << "buffer " << buffer.index << " is not inside the slab it names";
    }

    // The two slabs are told apart, rather than every buffer claiming slab 0.
    EXPECT_EQ(taken.front().slab, 0u);
    EXPECT_EQ(taken.back().slab, 1u);
}

// Out of range rather than undefined: a caller that has not seen a slab grow asks for one that is not
// there, and must be told so instead of reading past the vector.
TEST_F(StagingPoolTest, An_Unknown_Slab_Is_Invalid)
{
    StagingPool pool(_mock, params(4));

    EXPECT_FALSE(pool.slab_at(0).valid()) << "nothing is allocated until a buffer is asked for";

    StagingBuffer buffer;
    ASSERT_EQ(pool.try_acquire(buffer), common::ResponseCode::Success);

    EXPECT_TRUE(pool.slab_at(0).valid());
    EXPECT_FALSE(pool.slab_at(1).valid());
    EXPECT_FALSE(pool.slab_at(4096).valid());
}

// The pool grows only when a buffer is actually needed, so a small load never reaches the ceiling.
TEST_F(StagingPoolTest, Grows_On_Demand_And_Stops_At_The_Ceiling)
{
    StagingPool pool(_mock, params(6));   // ceiling is not a multiple of the slab

    std::vector<StagingBuffer> taken;
    for (unsigned i = 0; i < 6; ++i)
    {
        StagingBuffer buffer;
        ASSERT_EQ(pool.try_acquire(buffer), common::ResponseCode::Success);
        ASSERT_TRUE(buffer.valid()) << "buffer " << i;
        taken.push_back(buffer);
    }

    EXPECT_EQ(pool.created(), 6u);
    EXPECT_EQ(pool.slabs(), 2u);
    // The second slab is cut to the room left, not to the full slab size.
    EXPECT_EQ(_mock->host_alloc_sizes[1], 2 * Buffer);

    StagingBuffer none;
    ASSERT_EQ(pool.try_acquire(none), common::ResponseCode::Success);
    EXPECT_FALSE(none.valid()) << "at the ceiling with everything in flight, acquire yields nothing";
    EXPECT_EQ(_mock->host_allocs, 2u) << "a refused acquire must not register another slab";
}

// Buffers of no bytes divide by zero when a slab is planned, which kills the process rather than
// telling the caller.
//
// And REPORTED, not answered with an empty hand: this pool holds nothing and never will, so
// acquire() would wait for a buffer to come back when none was ever handed out. That wait can only
// end when the process does.
TEST_F(StagingPoolTest, A_Pool_That_Can_Hold_Nothing_Is_Refused)
{
    StagingPool::Params zero;
    zero.max_buffers = 4;   // a ceiling, but no size to cut buffers to

    StagingPool pool(_mock, zero);

    StagingBuffer buffer;
    EXPECT_EQ(pool.try_acquire(buffer), common::ResponseCode::UnknownError);
    EXPECT_FALSE(buffer.valid());
    EXPECT_EQ(pool.acquire(buffer), common::ResponseCode::UnknownError) << "acquire waited";
    EXPECT_FALSE(buffer.valid());

    EXPECT_EQ(pool.created(), 0u);
    EXPECT_EQ(_mock->host_allocs, 0u) << "nothing was registered for buffers that hold nothing";
}

// The same for a window of no buffers at all, which is the other way to ask for a pool that cannot
// hand anything out.
TEST_F(StagingPoolTest, A_Window_Of_No_Buffers_Is_Refused)
{
    StagingPool::Params none;
    none.buffer_bytesize = Buffer;
    none.slab_bytesize = Buffer;

    StagingPool pool(_mock, none);

    StagingBuffer buffer;
    EXPECT_EQ(pool.try_acquire(buffer), common::ResponseCode::UnknownError);
    EXPECT_EQ(pool.acquire(buffer), common::ResponseCode::UnknownError) << "acquire waited";
}

// Buffers are interchangeable, so returning them in an order unrelated to how they were taken is
// not a case the pool has to handle - which is what makes out-of-order read completion free.
TEST_F(StagingPoolTest, Release_Order_Does_Not_Matter)
{
    StagingPool pool(_mock, params(4));

    std::vector<StagingBuffer> taken;
    for (unsigned i = 0; i < 4; ++i)
    {
        StagingBuffer buffer;
        ASSERT_EQ(pool.try_acquire(buffer), common::ResponseCode::Success);
        taken.push_back(buffer);
    }

    pool.release(taken[2]);
    pool.release(taken[0]);
    pool.release(taken[3]);
    pool.release(taken[1]);

    std::vector<char *> again;
    for (unsigned i = 0; i < 4; ++i)
    {
        StagingBuffer buffer;
        ASSERT_EQ(pool.try_acquire(buffer), common::ResponseCode::Success);
        ASSERT_TRUE(buffer.valid());
        again.push_back(buffer.data);
    }

    std::vector<char *> expected;
    for (const auto & buffer : taken)
    {
        expected.push_back(buffer.data);
    }
    std::sort(again.begin(), again.end());
    std::sort(expected.begin(), expected.end());
    EXPECT_EQ(again, expected) << "every buffer came back, whatever order they were returned in";
}

TEST_F(StagingPoolTest, A_Released_Buffer_Is_Handed_Out_Again)
{
    StagingPool pool(_mock, params(1, Buffer));

    StagingBuffer first;
    ASSERT_EQ(pool.try_acquire(first), common::ResponseCode::Success);
    ASSERT_TRUE(first.valid());

    StagingBuffer none;
    ASSERT_EQ(pool.try_acquire(none), common::ResponseCode::Success);
    ASSERT_FALSE(none.valid());

    pool.release(first);

    StagingBuffer again;
    ASSERT_EQ(pool.try_acquire(again), common::ResponseCode::Success);
    ASSERT_TRUE(again.valid());
    EXPECT_EQ(again.data, first.data);
    EXPECT_EQ(_mock->host_allocs, 1u) << "reuse, not another registration";
}

TEST_F(StagingPoolTest, A_Failed_Registration_Is_Reported)
{
    _mock->fail_host_alloc_at = 1;

    StagingPool pool(_mock, params(4));

    StagingBuffer buffer;
    EXPECT_EQ(pool.try_acquire(buffer), common::ResponseCode::DeviceOutOfMemory);
    EXPECT_FALSE(buffer.valid());
    EXPECT_EQ(pool.created(), 0u);
}

// Every slab is freed. The pool waits for nothing: a buffer comes back only after its copy's event
// was synchronised, so every buffer being back already means no DMA is reading out of this memory.
TEST_F(StagingPoolTest, Teardown_Frees_Every_Slab)
{
    {
        StagingPool pool(_mock, params(6));
        for (unsigned i = 0; i < 6; ++i)
        {
            StagingBuffer buffer;
            ASSERT_EQ(pool.try_acquire(buffer), common::ResponseCode::Success);
        }
        EXPECT_EQ(_mock->host_allocs, 2u);
        EXPECT_EQ(_mock->events_created, 0u) << "the pool owns no events";
    }

    EXPECT_EQ(_mock->host_frees, 2u);
    EXPECT_TRUE(_mock->live_host.empty()) << "no slab left pinned";
}

// The reaper returns buffers from its own thread while the worker takes them - the shape every user
// has. This is the test that would catch a free list left unprotected.
TEST_F(StagingPoolTest, Consumer_And_Producer_Run_On_Different_Threads)
{
    StagingPool pool(_mock, params(4));

    constexpr unsigned rounds = 20000;

    // A real handoff: the worker takes a buffer and passes it on, the reaper gives it back. Only
    // the worker touches the mock, which is not thread safe.
    std::mutex handoff_lock;
    std::deque<StagingBuffer> handoff;
    std::atomic<unsigned> returned{0};

    std::thread reaper([&]()
        {
            unsigned seen = 0;
            while (seen < rounds)
            {
                StagingBuffer buffer;
                {
                    const std::lock_guard<std::mutex> guard(handoff_lock);
                    if (handoff.empty())
                    {
                        continue;
                    }
                    buffer = handoff.front();
                    handoff.pop_front();
                }
                pool.release(buffer);
                ++seen;
                returned.fetch_add(1, std::memory_order_release);
            }
        });

    unsigned taken = 0;
    while (taken < rounds)
    {
        StagingBuffer buffer;
        ASSERT_EQ(pool.try_acquire(buffer), common::ResponseCode::Success);
        if (!buffer.valid())
        {
            continue;   // everything is in flight; the reaper will hand one back
        }
        ++taken;
        const std::lock_guard<std::mutex> guard(handoff_lock);
        handoff.push_back(buffer);
    }

    reaper.join();
    EXPECT_EQ(taken, rounds);
    EXPECT_EQ(returned.load(), rounds);
    EXPECT_EQ(_mock->host_allocs, 1u) << "recycled, never grown past the first slab";
    EXPECT_EQ(pool.created(), 4u);
}

// The synchronous threadpool's threads have nothing else to do, so they wait rather than spin.
TEST_F(StagingPoolTest, Acquire_Blocks_Until_A_Buffer_Comes_Back)
{
    StagingPool pool(_mock, params(1, Buffer));

    StagingBuffer held;
    ASSERT_EQ(pool.acquire(held), common::ResponseCode::Success);
    ASSERT_TRUE(held.valid());

    std::atomic<bool> got{false};
    std::thread waiter([&]()
        {
            StagingBuffer buffer;
            EXPECT_EQ(pool.acquire(buffer), common::ResponseCode::Success);
            EXPECT_TRUE(buffer.valid());
            got.store(true, std::memory_order_release);
        });

    // Still blocked: the only buffer is out.
    std::this_thread::sleep_for(std::chrono::milliseconds(50));
    EXPECT_FALSE(got.load(std::memory_order_acquire));

    pool.release(held);
    waiter.join();
    EXPECT_TRUE(got.load(std::memory_order_acquire));
}

// Pinning happens with the lock released. A driver call that THROWS must leave the pool exactly as
// it was, so the next consumer can register a slab itself - and must not leave the lock held, which
// would stop every thread that touches this pool.
TEST_F(StagingPoolTest, A_Throwing_Registration_Leaves_The_Pool_Usable)
{
    StagingPool pool(_mock, params(4));

    _mock->throw_host_alloc_at = 1;

    StagingBuffer buffer;
    EXPECT_THROW(pool.try_acquire(buffer), common::Exception);
    EXPECT_FALSE(buffer.valid());
    EXPECT_EQ(pool.created(), 0u);

    // The next consumer grows the pool itself, rather than being told one is already on its way.
    _mock->throw_host_alloc_at = 0;

    StagingBuffer again;
    ASSERT_EQ(pool.try_acquire(again), common::ResponseCode::Success);
    EXPECT_TRUE(again.valid()) << "the throw left the pool unable to grow";
    EXPECT_EQ(pool.created(), 4u);
}

// Without this, a waiter sleeps for a reaper that has already stopped.
TEST_F(StagingPoolTest, Stop_Wakes_A_Waiter)
{
    StagingPool pool(_mock, params(1, Buffer));

    StagingBuffer held;
    ASSERT_EQ(pool.acquire(held), common::ResponseCode::Success);

    std::thread waiter([&]()
        {
            StagingBuffer buffer;
            EXPECT_EQ(pool.acquire(buffer), common::ResponseCode::Success);
            EXPECT_FALSE(buffer.valid()) << "stopped, so nothing is handed out";
        });

    std::this_thread::sleep_for(std::chrono::milliseconds(20));
    pool.stop();
    waiter.join();

    pool.release(held);
}


// A retired buffer never comes back, so once every buffer has gone that way acquire() must REPORT
// rather than wait. Waiting is what would leave a submission undrained: the synchronous reader parks
// on _ready for a buffer that can never be released.
TEST(StagingPool, Acquire_Reports_When_Every_Buffer_Is_Retired)
{
    auto device = std::make_shared<device::MockDevice>();

    StagingPool::Params params;
    params.buffer_bytesize = Buffer;
    params.slab_bytesize = Buffer;
    params.max_buffers = 1;

    StagingPool pool(device, params);

    StagingBuffer buffer;
    ASSERT_EQ(pool.acquire(buffer), common::ResponseCode::Success);
    ASSERT_TRUE(buffer.valid());

    pool.retire(buffer, common::ResponseCode::DeviceDriverError);
    EXPECT_EQ(pool.retired(), 1u);

    // Would block for ever before the fix.
    StagingBuffer again;
    EXPECT_EQ(pool.acquire(again), common::ResponseCode::DeviceDriverError);
    EXPECT_FALSE(again.valid());

    // try_acquire must not answer "none right now", which reads as try again later.
    StagingBuffer polled;
    EXPECT_EQ(pool.try_acquire(polled), common::ResponseCode::DeviceDriverError);
}

// One retired buffer out of several is not fatal: the rest still circulate.
TEST(StagingPool, Retiring_One_Buffer_Leaves_The_Others_Usable)
{
    auto device = std::make_shared<device::MockDevice>();

    StagingPool::Params params;
    params.buffer_bytesize = Buffer;
    params.slab_bytesize = Buffer * 2;
    params.max_buffers = 2;

    StagingPool pool(device, params);

    StagingBuffer first;
    StagingBuffer second;
    ASSERT_EQ(pool.acquire(first), common::ResponseCode::Success);
    ASSERT_EQ(pool.acquire(second), common::ResponseCode::Success);

    pool.retire(first, common::ResponseCode::DeviceDriverError);
    pool.release(second);

    StagingBuffer again;
    EXPECT_EQ(pool.acquire(again), common::ResponseCode::Success)
        << "a single retired buffer stopped the pool serving the others";
    EXPECT_TRUE(again.valid());
}


// A retired buffer below the ceiling is replaceable: the pool can still grow a slab, so it must do
// that rather than report. Reporting here would fail a load the device can still serve.
TEST(StagingPool, A_Retired_Buffer_Below_The_Ceiling_Is_Replaced)
{
    auto device = std::make_shared<device::MockDevice>();

    StagingPool::Params params;
    params.buffer_bytesize = Buffer;
    params.slab_bytesize = Buffer;      // one buffer per slab
    params.max_buffers = 4;             // room to grow

    StagingPool pool(device, params);

    StagingBuffer first;
    ASSERT_EQ(pool.acquire(first), common::ResponseCode::Success);
    pool.retire(first, common::ResponseCode::DeviceDriverError);

    StagingBuffer again;
    EXPECT_EQ(pool.acquire(again), common::ResponseCode::Success)
        << "the pool reported a failure although it had room to grow a replacement";
    EXPECT_TRUE(again.valid());
}


// The slab a retired buffer came from must NOT be freed when the pool dies. Keeping the buffer out of
// a reader's hands is only half of it: an enqueued copy may still be reading that memory, and
// cuMemFreeHost under a live DMA is undefined. The pool cannot wait for it - waiting is what failed.
TEST(StagingPool, A_Slab_With_A_Retired_Buffer_Is_Leaked_Not_Freed)
{
    auto device = std::make_shared<device::MockDevice>();

    StagingPool::Params params;
    params.buffer_bytesize = Buffer;
    params.slab_bytesize = Buffer;
    params.max_buffers = 1;

    {
        StagingPool pool(device, params);

        StagingBuffer buffer;
        ASSERT_EQ(pool.acquire(buffer), common::ResponseCode::Success);
        ASSERT_EQ(device->host_allocs.load(), 1u);

        pool.retire(buffer, common::ResponseCode::DeviceDriverError);
    }

    EXPECT_EQ(device->host_frees.load(), 0u)
        << "the slab was freed although a copy may still have been reading from it";
}

// A pool with nothing retired still frees every slab - the leak is the exception, not the rule.
TEST(StagingPool, An_Untouched_Pool_Frees_Its_Slabs)
{
    auto device = std::make_shared<device::MockDevice>();

    StagingPool::Params params;
    params.buffer_bytesize = Buffer;
    params.slab_bytesize = Buffer;
    params.max_buffers = 1;

    {
        StagingPool pool(device, params);

        StagingBuffer buffer;
        ASSERT_EQ(pool.acquire(buffer), common::ResponseCode::Success);
        pool.release(buffer);
    }

    EXPECT_EQ(device->host_frees.load(), 1u) << "a healthy pool leaked its slab";
}

// --- prefill -----------------------------------------------------------------------------------

namespace
{

// Polls rather than sleeps a fixed time, so a slow machine is not a failure and a fast one waits for
// nothing.
template <typename Predicate>
bool eventually(Predicate predicate)
{
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(10);
    while (!predicate())
    {
        if (std::chrono::steady_clock::now() > deadline)
        {
            return false;
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    return true;
}

// Lets held pins go when a test leaves early, so a failed assertion cannot leave the pool's destructor
// waiting on them forever. Declared after the pool, so it runs first.
struct ReleaseAllocs
{
    std::shared_ptr<device::MockDevice> mock;
    ~ReleaseAllocs() { mock->release_host_allocs(); }
};

} // namespace

// The pins happen on the pool's thread, which is the point: the thread that submits reads never
// pays for them. That thread binds the device first, since a context is per thread.
TEST_F(StagingPoolTest, Prefill_Pins_On_A_Thread_Of_Its_Own)
{
    StagingPool pool(_mock, params(8));   // two slabs of four

    pool.prefill(8);
    ASSERT_TRUE(eventually([&]() { return !pool.prefilling(); }));

    EXPECT_EQ(pool.created(), 8u);
    EXPECT_EQ(_mock->host_allocs, 2u) << "one registration per slab, as on demand";
    EXPECT_EQ(_mock->bind_calls, 1u) << "the pinning thread binds the device once";

    ASSERT_EQ(_mock->host_alloc_threads.size(), 2u);
    EXPECT_EQ(_mock->host_alloc_threads[0], _mock->host_alloc_threads[1]) << "pinned on two threads";
    EXPECT_NE(_mock->host_alloc_threads[0], std::this_thread::get_id()) << "the consumer's thread pinned a slab";

    for (unsigned i = 0; i < 8; ++i)
    {
        StagingBuffer buffer;
        ASSERT_EQ(pool.try_acquire(buffer), common::ResponseCode::Success);
        EXPECT_TRUE(buffer.valid()) << "buffer " << i;
    }
    EXPECT_EQ(_mock->host_allocs, 2u) << "a prefilled buffer was pinned again on demand";
}

TEST_F(StagingPoolTest, Prefill_Pauses_Between_Pins)
{
    StagingPool pool(_mock, params(3, Buffer));   // one buffer per slab

    pool.prefill(3);
    ASSERT_TRUE(eventually([&]() { return !pool.prefilling(); }));

    ASSERT_EQ(_mock->host_alloc_times.size(), 3u);
    for (size_t i = 1; i < 3; ++i)
    {
        EXPECT_GE(_mock->host_alloc_times[i] - _mock->host_alloc_times[i - 1], StagingPool::prefill_pause)
            << "pin " << i << " followed the one before it at once";
    }
}

// A caller with less to read asks for fewer, and the pool pins only that. The rest of the window is
// still there to grow into on demand.
TEST_F(StagingPoolTest, Prefill_Stops_At_Its_Target)
{
    StagingPool pool(_mock, params(16));

    pool.prefill(5);
    ASSERT_TRUE(eventually([&]() { return !pool.prefilling(); }));

    EXPECT_EQ(pool.created(), 5u);
    EXPECT_EQ(_mock->live_host_bytes, 5 * Buffer) << "the last slab is cut to the target";

    std::vector<StagingBuffer> taken(6);
    for (auto & buffer : taken)
    {
        ASSERT_EQ(pool.try_acquire(buffer), common::ResponseCode::Success);
        ASSERT_TRUE(buffer.valid());
    }
    EXPECT_EQ(pool.created(), 9u) << "past the target, the pool grows a slab on demand";
}

TEST_F(StagingPoolTest, Prefill_Stops_At_The_Ceiling)
{
    StagingPool pool(_mock, params(6));

    pool.prefill(100);
    ASSERT_TRUE(eventually([&]() { return !pool.prefilling(); }));

    EXPECT_EQ(pool.created(), 6u);
    EXPECT_EQ(_mock->peak_host_bytes, 6 * Buffer);
}

// While the prefill is pinning, a consumer that finds no free buffer reports none instead of pinning
// a slab of its own - which is what keeps the memory pinned at once within the window. Only one pin
// is ever in flight.
TEST_F(StagingPoolTest, A_Consumer_Does_Not_Pin_While_A_Prefill_Is_Pinning)
{
    StagingPool pool(_mock, params(4, Buffer));   // one buffer per slab

    _mock->hold_host_allocs();
    const ReleaseAllocs release{_mock};
    pool.prefill(4);
    ASSERT_TRUE(eventually([&]() { return _mock->host_allocs_held == 1; }));

    StagingBuffer buffer;
    ASSERT_EQ(pool.try_acquire(buffer), common::ResponseCode::Success);
    EXPECT_FALSE(buffer.valid());
    std::this_thread::sleep_for(std::chrono::milliseconds(20));
    EXPECT_EQ(_mock->host_allocs_held, 1u) << "a second pin started beside the prefill's";

    _mock->release_host_allocs();
    ASSERT_TRUE(eventually([&]() { return !pool.prefilling(); }));

    EXPECT_EQ(_mock->host_allocs, 4u);
    EXPECT_EQ(_mock->peak_host_bytes, 4 * Buffer);

    ASSERT_EQ(pool.try_acquire(buffer), common::ResponseCode::Success);
    EXPECT_TRUE(buffer.valid());
}

// A consumer racing the prefill for the same pool still never pins more than the ceiling, at any
// moment, and takes every buffer the prefill pinned.
TEST_F(StagingPoolTest, A_Racing_Consumer_Never_Takes_The_Pool_Past_Its_Ceiling)
{
    constexpr unsigned Ceiling = 8;
    StagingPool pool(_mock, params(Ceiling, Buffer));

    pool.prefill(Ceiling);

    std::vector<StagingBuffer> held;
    ASSERT_TRUE(eventually([&]()
        {
            StagingBuffer buffer;
            EXPECT_EQ(pool.try_acquire(buffer), common::ResponseCode::Success);
            if (buffer.valid())
            {
                held.push_back(buffer);
            }
            return held.size() == Ceiling;
        }));

    ASSERT_TRUE(eventually([&]() { return !pool.prefilling(); }));

    StagingBuffer none;
    ASSERT_EQ(pool.try_acquire(none), common::ResponseCode::Success);
    EXPECT_FALSE(none.valid());

    EXPECT_EQ(_mock->host_allocs, Ceiling);
    EXPECT_LE(_mock->peak_host_bytes, Ceiling * Buffer);

    for (const auto & buffer : held)
    {
        pool.release(buffer);
    }
}

// acquire() has nothing else to do, so it waits for the next prefill slab rather than pinning one
// beside it.
TEST_F(StagingPoolTest, Acquire_Waits_For_A_Prefill_Slab)
{
    StagingPool pool(_mock, params(2, Buffer));

    _mock->hold_host_allocs();
    const ReleaseAllocs release{_mock};
    pool.prefill(2);
    ASSERT_TRUE(eventually([&]() { return _mock->host_allocs_held == 1; }));

    std::atomic<bool> got{false};
    std::thread waiter([&]()
        {
            StagingBuffer buffer;
            EXPECT_EQ(pool.acquire(buffer), common::ResponseCode::Success);
            EXPECT_TRUE(buffer.valid());
            got.store(true, std::memory_order_release);
        });

    std::this_thread::sleep_for(std::chrono::milliseconds(50));
    EXPECT_FALSE(got.load(std::memory_order_acquire));
    EXPECT_EQ(_mock->host_allocs_held, 1u) << "acquire started a pin of its own";

    _mock->release_host_allocs();
    waiter.join();

    ASSERT_TRUE(eventually([&]() { return !pool.prefilling(); }));
    EXPECT_EQ(_mock->host_allocs, 2u);
}

// A pin that fails ends the prefill, and what is still missing is pinned on demand - where a read
// can report the failure if it happens again.
TEST_F(StagingPoolTest, A_Failed_Prefill_Pin_Leaves_Pinning_On_Demand)
{
    _mock->fail_host_alloc_at = 1;

    StagingPool pool(_mock, params(4, Buffer));

    pool.prefill(4);
    ASSERT_TRUE(eventually([&]() { return !pool.prefilling(); }));
    EXPECT_EQ(pool.created(), 0u);

    StagingBuffer buffer;
    ASSERT_EQ(pool.try_acquire(buffer), common::ResponseCode::Success);
    EXPECT_TRUE(buffer.valid());
    EXPECT_EQ(_mock->host_allocs, 2u);
}

TEST_F(StagingPoolTest, A_Throwing_Prefill_Pin_Leaves_The_Pool_Usable)
{
    _mock->throw_host_alloc_at = 1;

    StagingPool pool(_mock, params(4, Buffer));

    pool.prefill(4);
    ASSERT_TRUE(eventually([&]() { return !pool.prefilling(); }));

    StagingBuffer buffer;
    ASSERT_EQ(pool.try_acquire(buffer), common::ResponseCode::Success);
    EXPECT_TRUE(buffer.valid()) << "the throw left a reservation behind, and the pool cannot grow";
}

// A thread that cannot bind pins nothing, and the consumer pins on demand instead.
TEST_F(StagingPoolTest, A_Prefill_Thread_That_Cannot_Bind_Pins_Nothing)
{
    _mock->fail_bind_thread = true;

    StagingPool pool(_mock, params(4, Buffer));

    pool.prefill(4);
    ASSERT_TRUE(eventually([&]() { return !pool.prefilling(); }));
    EXPECT_EQ(_mock->host_allocs, 0u);

    StagingBuffer buffer;
    ASSERT_EQ(pool.try_acquire(buffer), common::ResponseCode::Success);
    EXPECT_TRUE(buffer.valid());
}

TEST_F(StagingPoolTest, Only_The_First_Prefill_Runs)
{
    StagingPool pool(_mock, params(8, Buffer));

    pool.prefill(2);
    pool.prefill(8);
    ASSERT_TRUE(eventually([&]() { return !pool.prefilling(); }));

    EXPECT_EQ(pool.created(), 2u);
}

// stop() ends a prefill: the slab being pinned is published, and no other is started.
TEST_F(StagingPoolTest, Stop_Ends_A_Prefill)
{
    StagingPool pool(_mock, params(8, Buffer));

    _mock->hold_host_allocs();
    const ReleaseAllocs release{_mock};
    pool.prefill(8);
    ASSERT_TRUE(eventually([&]() { return _mock->host_allocs_held == 1; }));

    pool.stop();
    _mock->release_host_allocs();
    ASSERT_TRUE(eventually([&]() { return !pool.prefilling(); }));

    EXPECT_EQ(_mock->host_allocs, 1u);
    EXPECT_EQ(pool.created(), 1u) << "the slab being pinned was not published";
}

// The token is how a caller learns the pins are done without polling the pool: it is held while the
// prefill pins and dropped as it ends.
TEST_F(StagingPoolTest, A_Prefill_Holds_Its_Token_Until_Its_Pins_Are_Done)
{
    StagingPool pool(_mock, params(4, Buffer));

    _mock->hold_host_allocs();
    const ReleaseAllocs release{_mock};
    auto token = std::make_shared<int>(0);
    const std::weak_ptr<int> watch = token;
    pool.prefill(4, std::move(token));
    ASSERT_TRUE(eventually([&]() { return _mock->host_allocs_held == 1; }));

    std::this_thread::sleep_for(std::chrono::milliseconds(20));
    EXPECT_FALSE(watch.expired()) << "dropped while the prefill was still pinning";

    _mock->release_host_allocs();
    ASSERT_TRUE(eventually([&]() { return watch.expired(); }));
    EXPECT_FALSE(pool.prefilling());
    EXPECT_EQ(pool.created(), 4u) << "the token was dropped before the last pin";
}

// Nothing to wait for - the pool already holds the target - so the token goes back at once.
TEST_F(StagingPoolTest, A_Prefill_With_Nothing_To_Pin_Drops_Its_Token_At_Once)
{
    StagingPool pool(_mock, params(2, Buffer));
    StagingBuffer first;
    StagingBuffer second;
    ASSERT_EQ(pool.try_acquire(first), common::ResponseCode::Success);
    ASSERT_EQ(pool.try_acquire(second), common::ResponseCode::Success);

    auto token = std::make_shared<int>(0);
    const std::weak_ptr<int> watch = token;
    pool.prefill(2, std::move(token));
    EXPECT_TRUE(watch.expired());
    EXPECT_FALSE(pool.prefilling());

    pool.release(first);
    pool.release(second);
}

// A second caller pins nothing more, and is told when the prefill already running ends.
TEST_F(StagingPoolTest, A_Later_Prefill_Is_Told_When_The_Running_One_Ends)
{
    StagingPool pool(_mock, params(8, Buffer));

    _mock->hold_host_allocs();
    const ReleaseAllocs release{_mock};
    auto first = std::make_shared<int>(1);
    auto second = std::make_shared<int>(2);
    const std::weak_ptr<int> first_watch = first;
    const std::weak_ptr<int> second_watch = second;
    pool.prefill(3, std::move(first));
    ASSERT_TRUE(eventually([&]() { return _mock->host_allocs_held == 1; }));
    pool.prefill(8, std::move(second));
    EXPECT_FALSE(second_watch.expired()) << "dropped while the running prefill still pinned";

    _mock->release_host_allocs();
    ASSERT_TRUE(eventually([&]() { return first_watch.expired() && second_watch.expired(); }));
    EXPECT_EQ(pool.created(), 3u) << "the second call pinned past the first one's target";

    auto late = std::make_shared<int>(3);
    const std::weak_ptr<int> late_watch = late;
    pool.prefill(8, std::move(late));
    EXPECT_TRUE(late_watch.expired()) << "a call after the prefill ended waited for nothing";
}

TEST_F(StagingPoolTest, Stop_Drops_The_Tokens_Of_The_Prefill_It_Ends)
{
    StagingPool pool(_mock, params(8, Buffer));

    _mock->hold_host_allocs();
    const ReleaseAllocs release{_mock};
    auto token = std::make_shared<int>(0);
    const std::weak_ptr<int> watch = token;
    pool.prefill(8, std::move(token));
    ASSERT_TRUE(eventually([&]() { return _mock->host_allocs_held == 1; }));

    pool.stop();
    _mock->release_host_allocs();
    ASSERT_TRUE(eventually([&]() { return watch.expired(); }));

    auto after = std::make_shared<int>(0);
    const std::weak_ptr<int> after_watch = after;
    pool.prefill(8, std::move(after));
    EXPECT_TRUE(after_watch.expired()) << "a stopped pool held a token for a prefill that cannot run";
}

// The destructor waits for a pin in progress before it frees anything, and then frees that slab
// with the rest - the same teardown as a pool that grew on demand.
TEST_F(StagingPoolTest, Teardown_Waits_For_A_Prefill_In_Progress)
{
    auto pool = std::make_unique<StagingPool>(_mock, params(4, Buffer));

    _mock->hold_host_allocs();
    const ReleaseAllocs release{_mock};
    pool->prefill(4);
    ASSERT_TRUE(eventually([&]() { return _mock->host_allocs_held == 1; }));

    std::thread releaser([&]()
        {
            std::this_thread::sleep_for(std::chrono::milliseconds(20));
            _mock->release_host_allocs();
        });

    pool.reset();
    releaser.join();

    EXPECT_GE(_mock->host_allocs, 1u);
    EXPECT_EQ(_mock->host_frees.load(), _mock->host_allocs.load());
    EXPECT_TRUE(_mock->live_host.empty()) << "a slab pinned during teardown was never freed";
}

namespace
{

bool readable(int fd, int timeout_ms = 0)
{
    struct pollfd fds[1] = { { fd, POLLIN, 0 } };
    return ::poll(fds, 1, timeout_ms) == 1;
}

} // namespace

// A consumer that waits on other descriptors as well sleeps on arm_wake()'s until the prefill pins
// a buffer, instead of asking the pool again and again.
TEST_F(StagingPoolTest, An_Armed_Wake_Fires_Once_The_Prefill_Pins_A_Buffer)
{
    StagingPool pool(_mock, params(2, Buffer));

    _mock->hold_host_allocs();
    const ReleaseAllocs release{_mock};
    pool.prefill(2);
    ASSERT_TRUE(eventually([&]() { return _mock->host_allocs_held == 1; }));

    int fd = -1;
    ASSERT_TRUE(pool.arm_wake(fd));
    ASSERT_GE(fd, 0);
    EXPECT_FALSE(readable(fd, 20)) << "woke while the prefill was still pinning";

    _mock->release_host_allocs();
    EXPECT_TRUE(readable(fd, 5000)) << "the prefill pinned a buffer and the consumer slept on";

    StagingBuffer buffer;
    ASSERT_EQ(pool.try_acquire(buffer), common::ResponseCode::Success);
    EXPECT_TRUE(buffer.valid());
}

// A buffer coming back and a stop wake an armed consumer too. Nothing is armed while a buffer is
// free, without a prefill, or once the pool has stopped: try_acquire() already has its answer.
TEST_F(StagingPoolTest, A_Release_Or_A_Stop_Wakes_An_Armed_Consumer)
{
    StagingPool pool(_mock, params(4, Buffer));

    int fd = -1;
    StagingBuffer buffer;
    ASSERT_EQ(pool.try_acquire(buffer), common::ResponseCode::Success);
    ASSERT_TRUE(buffer.valid());
    EXPECT_FALSE(pool.arm_wake(fd)) << "armed with no prefill to wait for";

    _mock->hold_host_allocs();
    const ReleaseAllocs release{_mock};
    pool.prefill(4);
    ASSERT_TRUE(eventually([&]() { return _mock->host_allocs_held == 1; }));

    ASSERT_TRUE(pool.arm_wake(fd));
    pool.release(buffer);
    EXPECT_TRUE(readable(fd, 5000)) << "a buffer came back and the consumer slept on";
    EXPECT_FALSE(pool.arm_wake(fd)) << "armed with a buffer free";

    ASSERT_EQ(pool.try_acquire(buffer), common::ResponseCode::Success);
    ASSERT_TRUE(buffer.valid());
    ASSERT_TRUE(pool.arm_wake(fd));
    EXPECT_FALSE(readable(fd)) << "armed with the last wake still signalled";

    pool.stop();
    EXPECT_TRUE(readable(fd, 5000)) << "the pool stopped and the consumer slept on";
    EXPECT_FALSE(pool.arm_wake(fd)) << "armed on a stopped pool";

    pool.release(buffer);
}

// A prefill that ends without pinning anything leaves the consumer to pin on demand, so its end wakes
// the consumer as a buffer would.
TEST_F(StagingPoolTest, A_Prefill_That_Ends_Without_A_Buffer_Wakes_An_Armed_Consumer)
{
    _mock->fail_host_alloc_at = 1;
    StagingPool pool(_mock, params(4, Buffer));

    _mock->hold_host_allocs();
    const ReleaseAllocs release{_mock};
    pool.prefill(4);
    ASSERT_TRUE(eventually([&]() { return _mock->host_allocs_held == 1; }));

    int fd = -1;
    ASSERT_TRUE(pool.arm_wake(fd));
    _mock->release_host_allocs();
    EXPECT_TRUE(readable(fd, 5000)) << "the prefill ended and the consumer slept on";
    EXPECT_FALSE(pool.prefilling());
    EXPECT_EQ(pool.created(), 0u);
}

} // namespace runai::llm::streamer::impl
