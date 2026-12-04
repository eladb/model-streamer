# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""A distribution source whose ring IS the send buffer.

Used where the C++ layer can write into the sending device. The library reads straight into the ring,
and the slot is broadcast as it lies - there is no copy between reading and sending.

This source packs nothing. The ring placed the ranges when it built the request, so all this does is
describe them: the offsets come from the ring, and the ids are converted to the caller's numbering.
"""

from __future__ import annotations
from collections import deque
from typing import Any, Deque, Dict, List, Optional, Tuple

from runai_model_streamer.distributed_streamer.distribution_source import (
    Filled,
    SlotRange,
)
from runai_model_streamer.file_streamer.file_streamer import HOLD


class DirectDistributionSource:
    """Hands over whole ring slots, in the order they were submitted.

    ONE SLOT AT A TIME. get_slots parks at a yield holding the slot, so there is never a second one
    to give out; next_slot() refuses rather than overwriting. The overlap still happens, in the ring
    behind it: releasing a slot lets the library refill it while the collective for the previous one
    is still running.

    UNLESS THE CALLER HOLDS THEM. next_slot(hold=True) keeps the slots already out and takes the
    next, up to hold_limit - the ring's depth - and release() then takes them back oldest first.
    Nothing is refilled while a slot is held, so holding every slot stops the reads.

    RELEASE DOES THE WORK. Resuming the generator is what hands the event to the ring, so release()
    resumes it there and then and keeps whatever comes back for the next next_slot(). Deferring that
    resume would strand the LAST slot's event: a loop that stops counting when the stream is done
    never calls next_slot() again, the streamer never learns the event, and its teardown falls back
    to waiting on a stream the collective was not recorded on - freeing the ring while a broadcast
    is still enqueued against it.
    """

    DEPTH = 1

    def __init__(
        self,
        file_streamer: Any,
        originals: Dict[int, Dict[int, Tuple[int, int, int]]],
    ) -> None:
        """originals converts this rank's numbering to the caller's, as rank_dicts_map does."""
        ring = file_streamer.requests_iterator
        if ring is None:
            raise ValueError("the streamer has no ring; stream_files has not run")

        # CHECKED, not assumed. A ring built any other way puts its ranges where a peer computing
        # the layout from sizes will not look, and the ring is what the constructor vouched for.
        if not ring.sent_from:
            raise ValueError(
                "this ring was not built to be sent from, so its ranges are not where a peer "
                "computing the layout would read them"
            )

        # HELD, not re-read. stream_files builds a new ring, and asking the streamer later would
        # subtract a new pool's address from this request's destinations - wrong offsets, no error.
        self._ring = ring
        self._file_streamer = file_streamer
        self._slots = file_streamer.get_slots()
        self._originals = originals
        self.hold_limit = ring.num_buffers

        self._ready: Optional[Tuple[Filled, Any]] = None
        # Handed out and not yet released, oldest first, each with its request.
        self._out: Deque[Tuple[Filled, Any]] = deque()
        # The newest slot while get_slots is parked on it. Every older one is held by the streamer.
        self._parked: Optional[Filled] = None
        self._ended = False

    def next_slot(self, hold: bool = False) -> Optional[Filled]:
        if self._out:
            if not hold:
                raise RuntimeError(
                    "next_slot() while a slot is out; this source holds one slot, so it must be "
                    "released first"
                )
            if len(self._out) >= self.hold_limit:
                raise RuntimeError(
                    f"next_slot(hold=True) with all {self.hold_limit} ring slot(s) out: none can be "
                    f"refilled until one is released"
                )
        if self._ended:
            return None

        if self._out:
            self._parked = None
            taken = self._resume(HOLD)
        elif self._ready is not None:
            taken, self._ready = self._ready, None
        else:
            # Only the first call gets here: every later one was served by a release.
            taken = self._resume(None)
        if taken is None:
            return None

        self._out.append(taken)
        self._parked = taken[0]
        return taken[0]

    def release(self, filled: Filled, done: Any = None) -> None:
        if not self._out:
            raise RuntimeError("release() with no slot out; a slot is released once")
        oldest, request = self._out[0]
        if filled is not oldest:
            # Letting it through would resume the ring for a slot the caller is not finished with,
            # and hand the event meant for an older slot to the one being refilled.
            raise RuntimeError("release() of a slot this source did not just hand out"
                               if len(self._out) == 1 else
                               "release() out of order: held slots are given back oldest first")

        self._out.popleft()
        if filled is self._parked:
            self._parked = None
            self._ready = self._resume(done)
        else:
            self._file_streamer.release_held(request, done)

    def close(self) -> None:
        """End the stream without resuming the ring: the generator's own cleanup drains it."""
        self._out.clear()
        self._parked = None
        self._ready = None
        self._ended = True
        self._slots.close()
        self._file_streamer.drop_held()

    def _resume(self, event: Any) -> Optional[Tuple[Filled, Any]]:
        """Give the generator the event and take whatever it offers next."""
        try:
            request, memory = self._slots.send(event)
        except StopIteration:
            self._ended = True
            return None

        return Filled(memory=memory, ranges=self._describe(request)), request

    def _describe(self, request: Any) -> List[SlotRange]:
        """The ranges in this slot, in the caller's numbering and in layout order."""
        offsets = self._ring.range_offsets_of(request)

        ranges = []
        for file_index, file_chunks in enumerate(request.files):
            for local_index, size in enumerate(file_chunks.sizes):
                flat = request.flat_index(file_index, local_index)
                mine = request.global_range_index(file_index, local_index)
                caller_file, caller_range, _ = self._originals[file_chunks.id][mine]
                ranges.append(SlotRange(caller_file, caller_range, offsets[flat], size))

        return ranges
