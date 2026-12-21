// Test support for `larp_gpu::texheap`'s tests, which run with no device: heaps built on the
// allocator's virtual blocks (the same metadata as a real heap's). Compiled only with the crate's
// `test-shim` feature, which the crate's own dev-dependency turns on for its tests; no build of
// the layer holds this file.

#include "D3D12MemAlloc.h"

#include <utility>
#include <vector>

// For the tests of `larp_gpu::texheap`, with no device: a virtual block (the allocator's same
// metadata as a heap's) cut into `pieces` pieces of `piece` bytes of which every other one is given
// back. Half of it is free, and no free range is larger than one piece: a heap as a long session
// leaves it.
extern "C" D3D12MA::VirtualBlock* larp_d3d12ma_test_heap(UINT32 pieces, UINT64 piece) {
    D3D12MA::VIRTUAL_BLOCK_DESC desc = {};
    desc.Size = pieces * piece;
    D3D12MA::VirtualBlock* heap = nullptr;
    if (FAILED(D3D12MA::CreateVirtualBlock(&desc, &heap))) return nullptr;
    D3D12MA::VIRTUAL_ALLOCATION_DESC one = {};
    one.Size = piece;
    one.Alignment = piece;
    std::vector<D3D12MA::VirtualAllocation> taken(pieces);
    for (UINT32 i = 0; i < pieces; ++i) heap->Allocate(&one, &taken[i], nullptr);
    for (UINT32 i = 0; i < pieces; i += 2) heap->FreeAllocation(taken[i]);
    return heap;
}

// Asks the test's heap `rounds` times for `bytes` on `align` and gives each piece back; how many
// of the requests it refused.
extern "C" UINT32 larp_d3d12ma_test_ask(D3D12MA::VirtualBlock* heap, UINT64 bytes, UINT64 align, UINT32 rounds) {
    D3D12MA::VIRTUAL_ALLOCATION_DESC one = {};
    one.Size = bytes;
    one.Alignment = align;
    UINT32 refused = 0;
    for (UINT32 i = 0; i < rounds; ++i) {
        D3D12MA::VirtualAllocation taken = {};
        if (FAILED(heap->Allocate(&one, &taken, nullptr))) ++refused;
        else heap->FreeAllocation(taken);
    }
    return refused;
}

// A virtual block filled end to end with `count` pieces of `sizes` bytes, in that order, of which
// those with their bit set in `holes` are given back: a heap with free ranges of chosen sizes at
// chosen offsets and no free end.
extern "C" D3D12MA::VirtualBlock* larp_d3d12ma_test_heap_of(const UINT64* sizes, UINT32 count, UINT32 holes) {
    D3D12MA::VIRTUAL_BLOCK_DESC desc = {};
    for (UINT32 i = 0; i < count; ++i) desc.Size += sizes[i];
    D3D12MA::VirtualBlock* heap = nullptr;
    if (FAILED(D3D12MA::CreateVirtualBlock(&desc, &heap))) return nullptr;
    std::vector<D3D12MA::VirtualAllocation> taken(count);
    for (UINT32 i = 0; i < count; ++i) {
        D3D12MA::VIRTUAL_ALLOCATION_DESC one = {};
        one.Size = sizes[i];
        one.Alignment = 1;
        heap->Allocate(&one, &taken[i], nullptr);
    }
    for (UINT32 i = 0; i < count; ++i) {
        if (holes >> i & 1) heap->FreeAllocation(taken[i]);
    }
    return heap;
}

// Asks the test's heap once for `bytes` on `align` with the allocator's strategy `flags` and gives
// the piece back: the offset it was placed at, or `UINT64_MAX` if the heap refused.
extern "C" UINT64 larp_d3d12ma_test_place(D3D12MA::VirtualBlock* heap, UINT64 bytes, UINT64 align, UINT32 flags) {
    D3D12MA::VIRTUAL_ALLOCATION_DESC one = {};
    one.Size = bytes;
    one.Alignment = align;
    one.Flags = (D3D12MA::VIRTUAL_ALLOCATION_FLAGS)flags;
    D3D12MA::VirtualAllocation taken = {};
    UINT64 offset = UINT64_MAX;
    if (FAILED(heap->Allocate(&one, &taken, &offset))) return UINT64_MAX;
    heap->FreeAllocation(taken);
    return offset;
}

extern "C" void larp_d3d12ma_test_heap_free(D3D12MA::VirtualBlock* heap) {
    heap->Clear();
    heap->Release();
}

// A pool's heaps under a stream of textures, with no device: virtual blocks of `block` bytes in the
// order `BlockVector` keeps them and under its rules (a piece goes to the first heap with room, a new
// heap only where none has; one empty heap stays, a second goes at once). `fullest` sorts the heaps
// by their free bytes at each release (`LarpFullestFirst`) in place of one step of a sort; `strategy`
// is the allocator's. `steps` releases and makings follow from `seed`: the bytes alive swing between
// `low` and `high`, what goes is mostly what came together. `heaps` is the heaps' count summed over
// the steps of the second half, `taken` the bytes alive summed the same way, `made` the heaps made.
extern "C" void larp_d3d12ma_test_stream(UINT64 block, UINT64 seed, UINT32 steps, UINT64 low, UINT64 high, BOOL fullest,
                                         UINT32 strategy, UINT64* heaps, UINT64* taken, UINT64* made) {
    struct Heap {
        D3D12MA::VirtualBlock* block;
        UINT64 held;
    };
    struct Texture {
        Heap* heap;
        D3D12MA::VirtualAllocation at;
        UINT64 bytes;
    };
    std::vector<Heap*> order;
    std::vector<Texture> alive;
    UINT64 bytes = 0, state = seed | 1;
    *heaps = *taken = *made = 0;
    auto random = [&]() {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        return state >> 11;
    };
    // A block-compressed texture's levels on 64 KiB, the small ones the most.
    static const UINT64 K = 1024;
    static const UINT64 SIZES[] = {128 * K, 192 * K, 384 * K, 704 * K, 1408 * K, 2816 * K, 5632 * K, 11264 * K};
    static const UINT32 SHARE[] = {10, 22, 46, 64, 82, 93, 98, 100};
    auto place = [&]() {
        const UINT64 pick = random() % 100;
        UINT32 size = 0;
        while (pick >= SHARE[size]) ++size;
        D3D12MA::VIRTUAL_ALLOCATION_DESC one = {};
        one.Size = SIZES[size];
        one.Alignment = 64 * K;
        one.Flags = (D3D12MA::VIRTUAL_ALLOCATION_FLAGS)strategy;
        Texture t = {};
        t.bytes = one.Size;
        for (Heap* heap : order) {
            if (SUCCEEDED(heap->block->Allocate(&one, &t.at, nullptr))) {
                t.heap = heap;
                break;
            }
        }
        if (!t.heap) {
            D3D12MA::VIRTUAL_BLOCK_DESC desc = {};
            desc.Size = block;
            Heap* heap = new Heap{nullptr, 0};
            D3D12MA::CreateVirtualBlock(&desc, &heap->block);
            heap->block->Allocate(&one, &t.at, nullptr);
            t.heap = heap;
            order.push_back(heap);
            ++*made;
        }
        t.heap->held += t.bytes;
        bytes += t.bytes;
        alive.push_back(t);
    };
    auto drop = [&](size_t i) {
        const Texture t = alive[i];
        alive.erase(alive.begin() + i);
        t.heap->block->FreeAllocation(t.at);
        t.heap->held -= t.bytes;
        bytes -= t.bytes;
        Heap* gone = nullptr;
        UINT32 empty = 0;
        for (Heap* heap : order) empty += heap->held == 0;
        if (t.heap->held == 0 && empty > 1) gone = t.heap;
        else if (t.heap->held != 0 && empty && order.back()->held == 0) gone = order.back();
        if (gone) {
            for (size_t b = 0; b < order.size(); ++b)
                if (order[b] == gone) {
                    order.erase(order.begin() + b);
                    break;
                }
            gone->block->Release();
            delete gone;
        }
        for (size_t b = 1; b < order.size(); ++b) {
            if (order[b - 1]->held >= order[b]->held) continue;
            if (!fullest) {
                std::swap(order[b - 1], order[b]);
                break;
            }
            for (size_t c = b; c > 0 && order[c - 1]->held < order[c]->held; --c) std::swap(order[c - 1], order[c]);
        }
    };
    bool up = true;
    for (UINT32 step = 0; step < steps; ++step) {
        if (bytes >= high) up = false;
        if (bytes <= low) up = true;
        // Some come and some go at any time; more of the one or the other.
        const UINT64 pick = random() % 10;
        if (alive.empty() || (up ? pick < 7 : pick < 3)) {
            place();
        } else {
            // Three of four from a run of neighbours in age (a place left behind), one anywhere.
            const size_t n = alive.size();
            drop(random() % 4 ? (size_t)((step / 64 * 2654435761ull) % n + random() % 48) % n : (size_t)(random() % n));
        }
        if (step >= steps / 2) {
            *heaps += order.size();
            *taken += bytes;
        }
    }
    for (Heap* heap : order) {
        heap->block->Clear();
        heap->block->Release();
        delete heap;
    }
}
