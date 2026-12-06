/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <atomic>
#include <map>
#include <memory>
#include <mutex>
#include <unordered_map>

#include "device/device.h"
#include "device/cuda/cuda_lib.h"

namespace runai::llm::streamer::device::cuda
{

// How a pinned staging buffer is obtained. Selected by RUNAI_STREAMER_PINNED_MEMORY_MODE, which
// defaults to Prefault with RUNAI_STREAMER_PREPIN=1 and to Allocate otherwise.
//
// Allocate and Register both exist because which one is faster is unsettled: an allocation pins in
// one driver call, while a registration must fault in every page first but leaves the buffer on
// ordinary, cacheable memory. The answer is expected to differ by host, so it is measured, not argued.
//
// Prefault faults the pages in before the driver call, so the registration, which holds a lock
// other CUDA calls of the process wait on, only pins pages that are already there.
enum class PinnedMode
{
    Allocate,   // cuMemHostAlloc
    Register,   // aligned_alloc + cuMemHostRegister
    Prefault,   // huge-page aligned mapping, faulted in, + cuMemHostRegister; Allocate if that fails
};

PinnedMode pinned_mode();

// Prefault's fault-in of a range for writing, answering as madvise(MADV_POPULATE_WRITE) does; null
// is that call.
using Populate = int (*)(void * start, size_t length);

// One device and its retained primary context.
class CudaDevice : public Device
{
 public:
    CudaDevice(const CudaLib & lib, CUdevice device, CUcontext context, PinnedMode mode,
               Populate populate = nullptr);
    ~CudaDevice() override;

    common::ResponseCode bind_thread() override;
    common::ResponseCode get_attribute(Attribute attribute, int & value) const override;
    common::ResponseCode memory_info(size_t & free_bytes, size_t & total_bytes) const override;

    common::ResponseCode host_alloc(size_t bytesize, void ** ptr) override;
    common::ResponseCode host_free(void * ptr) override;
    common::ResponseCode device_alloc(size_t bytesize, void ** ptr) override;
    common::ResponseCode device_free(void * ptr) override;

    common::ResponseCode stream_create(StreamHandle & stream) override;
    common::ResponseCode stream_destroy(StreamHandle stream) override;
    common::ResponseCode stream_synchronize(StreamHandle stream) override;
    common::ResponseCode stream_query(StreamHandle stream, Status & status) override;
    common::ResponseCode stream_wait_event(StreamHandle stream, EventHandle event) override;

    common::ResponseCode event_create(EventHandle & event) override;
    common::ResponseCode event_destroy(EventHandle event) override;
    common::ResponseCode event_record(EventHandle event, StreamHandle stream) override;
    common::ResponseCode event_query(EventHandle event, Status & status) override;
    common::ResponseCode event_synchronize(EventHandle event) override;

    common::ResponseCode memcpy_h2d_async(void * dst, const void * src, size_t bytesize, StreamHandle stream) override;
    common::ResponseCode memcpy_d2d_async(void * dst, const void * src, size_t bytesize, StreamHandle stream) override;
    common::ResponseCode memset_async(void * dst, unsigned char value, size_t bytesize, StreamHandle stream) override;

 private:
    // Prefault: maps, faults in and registers `bytesize` bytes, recording the mapping in _mapped.
    common::ResponseCode map_and_register(size_t bytesize, void ** ptr);

    // One device is shared by all worker threads, so every member is const but the Prefault records
    // below, which their mutex and atomic guard.
    const CudaLib &  _lib;
    const CUdevice   _device;
    const CUcontext  _context;
    const PinnedMode _pinned_mode;
    const Populate   _populate;

    // Each registered mapping and its length, which unmapping it needs. A pointer not in here came
    // from cuMemHostAlloc.
    std::mutex _mapped_mutex;
    std::unordered_map<void *, size_t> _mapped;
    // Set once a registration fails; every allocation after it is a cuMemHostAlloc.
    std::atomic<bool> _register_failed{false};
};

// The loaded driver. Devices are opened once and shared: the primary context is retained for the
// streamer's lifetime, so pinned buffers allocated against it stay valid for that long.
//
// Reached through backend(), which returns one instance for the process. A second backend would
// keep a second device table and retain the same primary contexts again, which is what the
// "opened once" above is meant to prevent.
class CudaBackend : public Backend
{
 public:
    explicit CudaBackend(const CudaLib & lib);
    ~CudaBackend() override;

    Capabilities capabilities() const override;
    common::ResponseCode device_count(unsigned & count) const override;
    common::ResponseCode open_device(unsigned ordinal, std::shared_ptr<Device> & device) override;

 private:
    const CudaLib & _lib;

    mutable std::mutex _mutex;
    std::map<unsigned, std::shared_ptr<CudaDevice>> _devices;
};

// The CUDA backend, or nullptr where no driver could be loaded. Never throws.
std::shared_ptr<Backend> backend();

} // namespace runai::llm::streamer::device::cuda
