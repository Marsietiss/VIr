// The layer's use of D3D12 Memory Allocator (D3D12MemAlloc.h, D3D12MemAlloc.cpp: AMD's, v3.3.0, as
// released but for the changes marked `larp:`: one in `BlockMetadata_TLSF::CreateAllocationRequest`,
// of the pools' heaps their order, the release of the empty ones and their counts (`LarpFullestFirst`,
// `Pool::LarpReleaseIdle`, `LarpHeapCounts`), and the heaps made with their pool's lock let go and ahead
// of need, `LarpMakeAhead`; LICENSE.txt, NOTICES.txt), as C functions for `larp_gpu::texheap`.
//
// A texture is placed in a piece of a heap of one of three pools of the allocator's: by what the heap
// may hold (textures that are targets, and those that are not: as the lowest heap tier wants them),
// and the textures placed on 4 KiB apart from the others (below).
// The pools have a fixed heap size. That is what keeps the allocator's own budget rule out: in its
// default pools, and in a pool that sizes its heaps itself, an allocation made while the process is
// over the system's budget gets a heap of its own before the heaps there are looked at
// (`CalcAllocationParams`, `AllocateMemory`), so their free space is never taken again and every
// texture is a heap. A pool with a fixed heap size has no such path. Whether a pool may make a heap
// is the caller's word (`grow`).
//
// A small texture is placed on 4 KiB where the host allows it (`on_4k`): at the default alignment
// every texture takes a multiple of 64 KiB, and most streamed textures are smaller than that. The
// allocator asks for it only on its own `CreateResource` path, which would own the texture; here
// the caller's `AllocateMemory` is given the sizes the device answers. These textures have heaps of
// their own: tens of thousands of pieces of a few KiB, taken and given back among pieces of
// megabytes, leave free space in which no large texture fits, and a heap is then made for one with
// hundreds of megabytes free (a drive as a Series S: 12 heaps made so with 600 to 870 MB free).
//
// The piece is the texture's private data, so it goes back to the allocator when the host destroys
// the texture, whoever held it last. It is held through a `Piece` of this file's, which counts what
// each heap of the pools holds: a heap goes back to the system only once it is empty, so the layer
// moves the textures out of the heaps that hold little (`larp_d3d12ma_sparse`,
// `larp_d3d12ma_relocate`, `crate::mips` `compact`), and those heaps empty.
//
// No exception leaves this file: its functions are called from Rust, and an exception unwound
// across that boundary ends the process. The counts of the heaps grow a map and a vector, which may
// throw `std::bad_alloc` when the process is short of memory, as it is when the card is past its
// budget; each exported function catches what is thrown, gives back what it took (the allocator's
// allocation of a piece not yet held), and answers `E_OUTOFMEMORY` (`E_FAIL` for anything else),
// or for those that answer nothing, the empty answer.
#include "D3D12MemAlloc.h"

#include <algorithm>
#include <atomic>
#include <mutex>
#include <new>
#include <unordered_map>
#include <vector>

// For the tests (`texheap`): the next this many growths of the heaps' counts throw as an
// allocation that fails would. Zero otherwise.
static std::atomic<int> fail_growths{0};

extern "C" void larp_d3d12ma_fail_growths(int count) { fail_growths = count; }

// Before each growth of the heaps' counts: throws where the tests asked it to.
static void growth() {
    int left = fail_growths.load();
    while (left > 0) {
        if (fail_growths.compare_exchange_weak(left, left - 1)) throw std::bad_alloc();
    }
}

// What `body` answers, or what it threw, as an HRESULT.
template <class Body>
static HRESULT guarded(Body&& body) noexcept {
    try {
        return body();
    } catch (const std::bad_alloc&) {
        return E_OUTOFMEMORY;
    } catch (...) {
        return E_FAIL;
    }
}

// {5C2E8E1B-93F4-4B0C-A6D1-3E7F0B2A9C44}
static const GUID PIECE = { 0x5c2e8e1b, 0x93f4, 0x4b0c, { 0xa6, 0xd1, 0x3e, 0x7f, 0x0b, 0x2a, 0x9c, 0x44 } };

struct Heaps {
    D3D12MA::Allocator* allocator;
    // [0] textures that are no targets, [1] targets, [2] textures placed on 4 KiB (no targets).
    D3D12MA::Pool* pools[3];
    UINT64 block;
    // The bytes of pieces taken in each heap of the pools, by heap.
    std::mutex lock;
    struct Held {
        std::atomic<UINT64> taken{0};
        int pool;
    };
    std::unordered_map<ID3D12Heap*, Held> taken;
};

// A texture's piece, as its private data: the allocator's allocation, and for a piece of a pool's
// heap its count in `Heaps::taken`, given back with the piece.
struct Piece final : IUnknown {
    std::atomic<ULONG> refs{1};
    Heaps* heaps;
    D3D12MA::Allocation* allocation;
    ID3D12Heap* heap;
    UINT64 size;
    // The pool it is of; -1: a heap of its own.
    int pool;
    // Rehash preserves pointers to map elements. A live piece keeps its
    // count positive, so this entry cannot be erased before its decrement.
    Heaps::Held* counter = nullptr;

    Piece(Heaps* h, D3D12MA::Allocation* a, int p) : heaps(h), allocation(a), heap(a->GetHeap()), size(a->GetSize()), pool(p) {
        if (pool >= 0) {
            std::lock_guard<std::mutex> g(heaps->lock);
            growth();
            Heaps::Held& held = heaps->taken[heap];
            counter = &held;
            held.taken.fetch_add(size);
            held.pool = pool;
        }
    }
    HRESULT STDMETHODCALLTYPE QueryInterface(REFIID riid, void** out) noexcept override {
        if (IsEqualIID(riid, IID_IUnknown)) {
            *out = static_cast<IUnknown*>(this);
            AddRef();
            return S_OK;
        }
        *out = nullptr;
        return E_NOINTERFACE;
    }
    ULONG STDMETHODCALLTYPE AddRef() noexcept override { return ++refs; }
    ULONG STDMETHODCALLTYPE Release() noexcept override {
        const ULONG left = --refs;
        if (left == 0) {
            if (counter && counter->taken.fetch_sub(size) == size) {
                // Only pruning needs the lock. A new piece may already
                // have reused this heap. Never touch counter again.
                guarded([&]() -> HRESULT {
#ifdef LARP_D3D12MA_TEST_PRUNE
                    LARP_D3D12MA_TEST_PRUNE();
#endif
                    std::lock_guard<std::mutex> g(heaps->lock);
                    auto it = heaps->taken.find(heap);
                    if (it != heaps->taken.end() && it->second.taken.load() == 0) heaps->taken.erase(it);
                    return S_OK;
                });
            }
            allocation->Release();
            delete this;
        }
        return left;
    }
};

// `LARP_RAM_TEX_HEAP_PACK`: a piece is taken where it leaves the least free beside it (the allocator's
// strategy for that), in the fullest heap with room (`D3D12MA::LarpFullestFirst`).
static std::atomic<bool> packed{false};

extern "C" void larp_d3d12ma_pack(BOOL on) {
    packed.store(on != FALSE, std::memory_order_relaxed);
    D3D12MA::LarpFullestFirst(on);
}

static D3D12MA::ALLOCATION_FLAGS fit() {
    return packed.load(std::memory_order_relaxed) ? D3D12MA::ALLOCATION_FLAG_STRATEGY_MIN_MEMORY
                                                  : D3D12MA::ALLOCATION_FLAG_NONE;
}

// The piece holding `allocation`, of `pool`; none where it could not be made (its count in
// `Heaps::taken`, or the piece itself, wanted memory there was not), and the allocation is then
// given back, as nothing holds it. Throws nothing.
static Piece* piece_for(Heaps* heaps, D3D12MA::Allocation* allocation, int pool) noexcept {
    try {
        return new Piece(heaps, allocation, pool);
    } catch (...) {
        // A constructor that throws leaves no count behind: the map's growth is the last step.
        allocation->Release();
        return nullptr;
    }
}

// The piece `texture` holds, with a reference; none for a texture not placed here.
static Piece* piece_of(ID3D12Resource* texture) {
    IUnknown* held = nullptr;
    UINT size = sizeof(held);
    if (FAILED(texture->GetPrivateData(PIECE, &size, &held)) || size != sizeof(held) || !held) return nullptr;
    return static_cast<Piece*>(held);
}

static D3D12_HEAP_FLAGS holds(int target) {
    return target ? D3D12_HEAP_FLAG_ALLOW_ONLY_RT_DS_TEXTURES : D3D12_HEAP_FLAG_ALLOW_ONLY_NON_RT_DS_TEXTURES;
}

// The allocator and its pools of heaps of `block` bytes.
static HRESULT create(ID3D12Device* device, IDXGIAdapter* adapter, UINT64 block, Heaps** heaps) {
    D3D12MA::ALLOCATOR_DESC desc = {};
    desc.pDevice = device;
    desc.pAdapter = adapter;
    // A heap is not zeroed at its making: a piece holds what the texture before it held anyway.
    desc.Flags = D3D12MA::ALLOCATOR_FLAG_DEFAULT_POOLS_NOT_ZEROED;
    Heaps* made = new Heaps();
    made->allocator = nullptr;
    for (D3D12MA::Pool*& pool : made->pools) pool = nullptr;
    made->block = block;
    HRESULT hr = D3D12MA::CreateAllocator(&desc, &made->allocator);
    for (int i = 0; SUCCEEDED(hr) && i < 3; ++i) {
        D3D12MA::POOL_DESC pool = {};
        pool.HeapProperties.Type = D3D12_HEAP_TYPE_DEFAULT;
        pool.HeapFlags = holds(i == 1) | D3D12MA_RECOMMENDED_HEAP_FLAGS;
        pool.BlockSize = block;
        hr = made->allocator->CreatePool(&pool, &made->pools[i]);
    }
    if (FAILED(hr)) {
        for (D3D12MA::Pool* pool : made->pools)
            if (pool) pool->Release();
        if (made->allocator) made->allocator->Release();
        delete made;
        return hr;
    }
    *heaps = made;
    return S_OK;
}

extern "C" HRESULT larp_d3d12ma_create(ID3D12Device* device, IDXGIAdapter* adapter, UINT64 block, Heaps** heaps) {
    *heaps = nullptr;
    return guarded([&] { return create(device, adapter, block, heaps); });
}

// Whether the device is asked to place `desc` on 4 KiB (`LARP_SMALL_PRESCREEN`, texheap.rs; upstream
// #527): not 0 with the switch off.
extern "C" int larp_mip0_fits_small(const D3D12_RESOURCE_DESC* desc);

// The most a texture takes at the default alignment for the small alignment to be asked for it.
// The host allows 4 KiB for a texture whose most detailed level is 64 KiB at most, and such a
// texture with all its levels takes under 128 KiB; the device says whether one asked is allowed.
static const UINT64 SMALL_MOST = 128 << 10;

// DirectX-Headers exposes the COM return buffer explicitly on Windows GNU.
static D3D12_RESOURCE_ALLOCATION_INFO allocation_info(ID3D12Device* device, const D3D12_RESOURCE_DESC* desc) {
#if defined(_MSC_VER) || !defined(_WIN32)
    return device->GetResourceAllocationInfo(0, 1, desc);
#else
    D3D12_RESOURCE_ALLOCATION_INFO info;
    return *device->GetResourceAllocationInfo(&info, 0, 1, desc);
#endif
}

// What `desc` takes placed on 4 KiB, where that is allowed and is less than `whole` (what it takes
// at the default alignment): `desc` then names that alignment, as the placed texture's description
// must. Not for a target (the host allows those only the default) nor a texture of several samples.
// A host that cannot place on 4 KiB answers with the default alignment, with a size made larger so
// that it can align the texture itself (vkd3d-proton, where the driver wants more), or with no
// size: each leaves `desc` as it was.
static bool on_4k(ID3D12Device* device, D3D12_RESOURCE_DESC* desc, D3D12_RESOURCE_ALLOCATION_INFO* whole) {
    if (whole->SizeInBytes > SMALL_MOST || desc->Alignment != 0 || desc->SampleDesc.Count != 1 ||
        desc->Layout != D3D12_TEXTURE_LAYOUT_UNKNOWN || desc->Dimension == D3D12_RESOURCE_DIMENSION_BUFFER ||
        (desc->Flags & (D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET | D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL)) ||
        !larp_mip0_fits_small(desc))
        return false;
    desc->Alignment = D3D12_SMALL_RESOURCE_PLACEMENT_ALIGNMENT;
    const D3D12_RESOURCE_ALLOCATION_INFO on = allocation_info(device, desc);
    if (on.SizeInBytes != UINT64_MAX && on.Alignment == D3D12_SMALL_RESOURCE_PLACEMENT_ALIGNMENT &&
        on.SizeInBytes < whole->SizeInBytes) {
        *whole = on;
        return true;
    }
    desc->Alignment = 0;
    return false;
}

// A texture of `desc` in `state` placed at `piece`, which it holds from then on; the piece is given
// back where it cannot be made.
static HRESULT made_at(Heaps* heaps, ID3D12Device* device, Piece* piece, const D3D12_RESOURCE_DESC* desc,
                       D3D12_RESOURCE_STATES state, ID3D12Resource** texture) {
    (void)heaps;
    *texture = nullptr;
    HRESULT hr = device->CreatePlacedResource(piece->heap, piece->allocation->GetOffset(), desc, state, nullptr,
                                              IID_PPV_ARGS(texture));
    if (SUCCEEDED(hr)) hr = (*texture)->SetPrivateDataInterface(PIECE, piece);
    // The texture holds the piece now; where it does not, this gives the piece back.
    piece->Release();
    if (FAILED(hr) && *texture) {
        (*texture)->Release();
        *texture = nullptr;
    }
    return hr;
}

// A texture of `desc` in `state`, placed in a piece of `info`'s size and alignment (what the device
// answered for `desc`) of a heap, of the pool of the textures on 4 KiB with `on_small`; `how` as
// `larp_d3d12ma_texture`'s, without the 4.
static HRESULT place(Heaps* heaps, ID3D12Device* device, const D3D12_RESOURCE_DESC* desc,
                     const D3D12_RESOURCE_ALLOCATION_INFO* info, bool on_small, D3D12_RESOURCE_STATES state, BOOL grow,
                     ID3D12Resource** texture, UINT32* how) {
    *texture = nullptr;
    *how = 0;
    const int target = (desc->Flags & (D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET | D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL)) != 0;
    D3D12MA::Allocation* allocation = nullptr;
    HRESULT hr;
    int pool = -1;
    if (info->SizeInBytes > heaps->block) {
        D3D12MA::ALLOCATION_DESC own = {};
        own.HeapType = D3D12_HEAP_TYPE_DEFAULT;
        own.ExtraHeapFlags = holds(target);
        own.Flags = D3D12MA::ALLOCATION_FLAG_COMMITTED;
        hr = heaps->allocator->AllocateMemory(&own, info, &allocation);
        *how = 2;
    } else {
        pool = on_small ? 2 : target;
        D3D12MA::ALLOCATION_DESC in = {};
        in.CustomPool = heaps->pools[pool];
        in.Flags = fit() | (grow ? D3D12MA::ALLOCATION_FLAG_NONE : D3D12MA::ALLOCATION_FLAG_NEVER_ALLOCATE);
        hr = heaps->allocator->AllocateMemory(&in, info, &allocation);
        if (FAILED(hr) && !grow) {
            in.Flags = fit();
            hr = heaps->allocator->AllocateMemory(&in, info, &allocation);
            *how = 1;
        }
    }
    if (FAILED(hr)) return hr;
    Piece* piece = piece_for(heaps, allocation, pool);
    if (!piece) return E_OUTOFMEMORY;
    return made_at(heaps, device, piece, desc, state, texture);
}

// A texture of `asked` in `state`, placed in a piece of a heap; `bytes` is the piece's size. With
// `grow` its pool may make a heap for it; without, it is placed in the heaps there are, and only
// where none has room is a heap made all the same (`how` 1: the texture is needed). A texture
// larger than a heap gets a heap of its own (`how` 2). `how` has 4 added for a texture placed on
// 4 KiB, and `saved` is what that took less than the default alignment would have. A texture the
// device said it places on 4 KiB and then does not is placed at the default alignment.
static HRESULT texture_placed(Heaps* heaps, ID3D12Device* device, const D3D12_RESOURCE_DESC* asked,
                              D3D12_RESOURCE_STATES state, BOOL grow, ID3D12Resource** texture, UINT64* bytes,
                              UINT32* how, UINT64* saved) {
    D3D12_RESOURCE_DESC desc = *asked;
    const D3D12_RESOURCE_ALLOCATION_INFO whole = allocation_info(device, &desc);
    if (whole.SizeInBytes == UINT64_MAX) return E_INVALIDARG;
    D3D12_RESOURCE_ALLOCATION_INFO info = whole;
    if (on_4k(device, &desc, &info)) {
        *bytes = info.SizeInBytes;
        if (SUCCEEDED(place(heaps, device, &desc, &info, true, state, grow, texture, how))) {
            *how += 4;
            *saved = whole.SizeInBytes - info.SizeInBytes;
            return S_OK;
        }
        desc.Alignment = 0;
    }
    *bytes = whole.SizeInBytes;
    return place(heaps, device, &desc, &whole, false, state, grow, texture, how);
}

extern "C" HRESULT larp_d3d12ma_texture(Heaps* heaps, ID3D12Device* device, const D3D12_RESOURCE_DESC* asked,
                                           D3D12_RESOURCE_STATES state, BOOL grow, ID3D12Resource** texture,
                                           UINT64* bytes, UINT32* how, UINT64* saved) {
    *texture = nullptr;
    *how = 0;
    *saved = 0;
    *bytes = 0;
    return guarded([&] { return texture_placed(heaps, device, asked, state, grow, texture, bytes, how, saved); });
}

// `LARP_TEX_MAKE_AHEAD`: heaps made with their pool's lock let go, and spare ones taken.
extern "C" void larp_d3d12ma_make_ahead(BOOL on) { D3D12MA::LarpMakeAhead(on); }

// What the calling thread's textures did to the pools since it asked last: the heaps made for them in
// place, the microseconds that took, and the spare heaps taken.
extern "C" void larp_d3d12ma_heaps_made(UINT32* made, UINT64* microseconds, UINT32* spares) {
    D3D12MA::LarpHeapsMade(made, microseconds, spares);
}

// Pool `pool`'s spare heap: made with `keep` if the pool grew and has none (S_OK; S_FALSE where none is
// wanted), given back without.
extern "C" HRESULT larp_d3d12ma_spare(Heaps* heaps, UINT32 pool, BOOL keep) {
    if (pool >= 3) return E_INVALIDARG;
    return guarded([&] { return heaps->pools[pool]->LarpSpare(keep); });
}

// The bytes of the pools' spare heaps, which `larp_d3d12ma_bytes` counts and `larp_d3d12ma_blocks`
// does not.
extern "C" UINT64 larp_d3d12ma_spare_bytes(Heaps* heaps) {
    UINT64 bytes = 0;
    for (const D3D12MA::Pool* pool : heaps->pools) bytes += pool->LarpSpareBytes();
    return bytes;
}

// The bytes of the allocator's heaps of the card's own memory, and those of them in pieces taken (the
// allocator's own counts; no pass over its heaps).
extern "C" void larp_d3d12ma_bytes(Heaps* heaps, UINT64* all, UINT64* taken) {
    D3D12MA::Budget own = {};
    heaps->allocator->GetBudget(&own, nullptr);
    *all = own.Stats.BlockBytes;
    *taken = own.Stats.AllocationBytes;
}

// Where `texture`'s piece lies: its heap (as a number; 0 for a texture with a heap of its own or not
// placed here), the bytes taken in that heap, and the heap's size.
extern "C" void larp_d3d12ma_where(Heaps* heaps, ID3D12Resource* texture, UINT64* heap, UINT64* taken, UINT64* size) {
    *heap = 0;
    *taken = 0;
    *size = 0;
    Piece* piece = piece_of(texture);
    if (!piece) return;
    // A lock that cannot be taken answers as for a texture not placed here.
    guarded([&]() -> HRESULT {
        if (piece->pool >= 0) {
            std::lock_guard<std::mutex> g(heaps->lock);
            auto it = heaps->taken.find(piece->heap);
            *heap = reinterpret_cast<UINT64>(piece->heap);
            *taken = it == heaps->taken.end() ? 0 : it->second.taken.load();
            *size = heaps->block;
        }
        return S_OK;
    });
    piece->Release();
}

// The heaps of the pools for textures that are no targets ([0] and [2]) that hold no more than
// `most` thousandths of their size, those that hold least first, at most `cap` of them into
// `sparse` (as numbers, as `larp_d3d12ma_where` gives them); `count` is how many. `free` is the free
// bytes of the other heaps of those pools: what moving the textures out of the sparse ones can take.
// Where the list could not be grown (memory there was not), no heap is found and nothing is free:
// nothing is moved this time, and the next look tries again.
extern "C" void larp_d3d12ma_sparse(Heaps* heaps, UINT64 most, UINT64* sparse, UINT64 cap, UINT64* count, UINT64* free) {
    *count = 0;
    *free = 0;
    guarded([&]() -> HRESULT {
        std::vector<std::pair<UINT64, ID3D12Heap*>> found;
        UINT64 elsewhere = 0;
        {
            std::lock_guard<std::mutex> g(heaps->lock);
            for (auto it = heaps->taken.begin(); it != heaps->taken.end();) {
                const auto& [heap, held] = *it;
                const UINT64 taken = held.taken.load();
                // Retry a missed prune before reporting any sparse heaps.
                if (!taken) {
                    it = heaps->taken.erase(it);
                    continue;
                }
                ++it;
                // A target's heap is in the map too; its pieces are never moved.
                if (held.pool == 1) continue;
                if (taken * 1000 <= heaps->block * most) {
                    growth();
                    found.emplace_back(taken, heap);
                } else {
                    elsewhere += heaps->block - (std::min)(taken, heaps->block);
                }
            }
        }
        std::sort(found.begin(), found.end());
        // Written only once the list is whole: a failure above leaves the empty answer.
        for (const auto& [taken, heap] : found) {
            if (*count == cap) break;
            sparse[(*count)++] = reinterpret_cast<UINT64>(heap);
        }
        *free = elsewhere;
        return S_OK;
    });
}

// The heaps of those pools that hold something: each one's number (as `larp_d3d12ma_where` gives it),
// its pool and the bytes taken in it, in no order; `count` is how many. None where there are more
// than `cap`.
extern "C" void larp_d3d12ma_held(Heaps* heaps, UINT64* heap, UINT32* pool, UINT64* taken, UINT64 cap, UINT64* count) {
    *count = 0;
    guarded([&]() -> HRESULT {
        UINT64 found = 0;
        std::lock_guard<std::mutex> g(heaps->lock);
        for (const auto& [at, held] : heaps->taken) {
            const UINT64 bytes = held.taken.load();
            if (!bytes || held.pool == 1) continue;
            if (found == cap) return S_OK;
            heap[found] = reinterpret_cast<UINT64>(at);
            pool[found] = (UINT32)held.pool;
            taken[found++] = bytes;
        }
        *count = found;
        return S_OK;
    });
}

// A texture like `old` (its description and pool) in `state`, placed in the free space of a heap
// there is that holds more than `old`'s heap holds: no heap is made for it. `old`'s heap counts as
// holding `holds` bytes at most: what was moved out of it is counted there until the card is done with
// it, and what has a place elsewhere until it is moved. `old` is left as it is;
// the caller copies it into the new texture and lets it go. Fails (E_FAIL) where there is no such
// place, or `old` was not placed in a pool's heap.
static HRESULT relocate(Heaps* heaps, ID3D12Device* device, ID3D12Resource* old, UINT64 holds, D3D12_RESOURCE_STATES state,
                       ID3D12Resource** texture, UINT64* bytes) {
    Piece* from = piece_of(old);
    if (!from) return E_FAIL;
    const int pool = from->pool;
    ID3D12Heap* const old_heap = from->heap;
    from->Release();
    if (pool < 0 || pool == 1) return E_FAIL;
#if defined(_MSC_VER) || !defined(_WIN32)
    const D3D12_RESOURCE_DESC desc = old->GetDesc();
#else
    D3D12_RESOURCE_DESC desc;
    old->GetDesc(&desc);
#endif
    const D3D12_RESOURCE_ALLOCATION_INFO info = allocation_info(device, &desc);
    if (info.SizeInBytes == UINT64_MAX || info.SizeInBytes == 0) return E_FAIL;
    D3D12MA::ALLOCATION_DESC in = {};
    in.CustomPool = heaps->pools[pool];
    in.Flags = fit() | D3D12MA::ALLOCATION_FLAG_NEVER_ALLOCATE;
    D3D12MA::Allocation* allocation = nullptr;
    HRESULT hr = heaps->allocator->AllocateMemory(&in, &info, &allocation);
    if (FAILED(hr)) return hr;
    // Only into a heap that holds more than the one it leaves, or the move frees nothing.
    bool denser = false;
    try {
        if (allocation->GetHeap() != old_heap) {
            std::lock_guard<std::mutex> g(heaps->lock);
            auto at = heaps->taken.find(allocation->GetHeap());
            auto was = heaps->taken.find(old_heap);
            const UINT64 there = at == heaps->taken.end() ? 0 : at->second.taken.load();
            const UINT64 here = was == heaps->taken.end() ? 0 : was->second.taken.load();
            denser = there >= (std::min)(here, holds);
        }
    } catch (...) {
        // Nothing holds the allocation yet.
        allocation->Release();
        throw;
    }
    if (!denser) {
        allocation->Release();
        return E_FAIL;
    }
    *bytes = allocation->GetSize();
    Piece* piece = piece_for(heaps, allocation, pool);
    if (!piece) {
        *bytes = 0;
        return E_OUTOFMEMORY;
    }
    return made_at(heaps, device, piece, &desc, state, texture);
}

extern "C" HRESULT larp_d3d12ma_relocate(Heaps* heaps, ID3D12Device* device, ID3D12Resource* old, UINT64 holds,
                                         D3D12_RESOURCE_STATES state, ID3D12Resource** texture, UINT64* bytes) {
    *texture = nullptr;
    *bytes = 0;
    HRESULT hr = guarded([&] { return relocate(heaps, device, old, holds, state, texture, bytes); });
    if (FAILED(hr)) *bytes = 0;
    return hr;
}

// The pools' heaps: their count and bytes (a pass over them, for a line said now and then). What
// `larp_d3d12ma_bytes` counts beyond these bytes is in heaps of one texture.
extern "C" void larp_d3d12ma_blocks(Heaps* heaps, UINT64* count, UINT64* bytes) {
    *count = 0;
    *bytes = 0;
    for (D3D12MA::Pool* pool : heaps->pools) {
        D3D12MA::Statistics s = {};
        pool->GetStatistics(&s);
        *count += s.BlockCount;
        *bytes += s.BlockBytes;
    }
}

// `LARP_RAM_TEX_HEAP_IDLE`: gives back the pools' heaps that have held nothing for `idle_ms`, of a pool
// that made none in that time (`D3D12MA::Pool::LarpReleaseIdle`); their bytes. Releases them on the
// calling thread.
extern "C" UINT64 larp_d3d12ma_release_idle(Heaps* heaps, UINT64 idle_ms) {
    UINT64 bytes = 0;
    for (D3D12MA::Pool* pool : heaps->pools) bytes += pool->LarpReleaseIdle(idle_ms);
    return bytes;
}

// Of the pools' heaps since the start: made, the microseconds that took, the slowest one; given back,
// the microseconds that took, the slowest one.
extern "C" void larp_d3d12ma_heap_counts(UINT64* counts) { D3D12MA::LarpHeapCounts(counts); }

// How full the pools' heaps are (a pass over them, for a line): for pool `pool` the heaps holding
// nothing, up to 10 %, 25 %, 50 %, 75 %, 90 % and more of their size into `count`, and the bytes taken
// in each of those groups into `taken` (7 each). Zeros where the count could not be taken.
extern "C" void larp_d3d12ma_fill(Heaps* heaps, UINT32 pool, UINT64* count, UINT64* taken) {
    for (int i = 0; i < 7; ++i) count[i] = taken[i] = 0;
    if (pool >= 3) return;
    guarded([&]() -> HRESULT {
        static const UINT64 MOST[] = {100, 250, 500, 750, 900};
        UINT64 holding = 0;
        {
            std::lock_guard<std::mutex> g(heaps->lock);
            for (const auto& [heap, held] : heaps->taken) {
                const UINT64 bytes = held.taken.load();
                if (!bytes || held.pool != (int)pool) continue;
                int at = 0;
                while (at < 5 && bytes * 1000 > heaps->block * MOST[at]) ++at;
                ++count[at + 1];
                taken[at + 1] += bytes;
                ++holding;
            }
        }
        // (The map has the heaps a piece was taken in: the pool's others are empty.)
        D3D12MA::Statistics s = {};
        heaps->pools[pool]->GetStatistics(&s);
        count[0] = s.BlockCount > holding ? s.BlockCount - holding : 0;
        return S_OK;
    });
}
