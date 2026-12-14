// Standalone Windows regression. Build with D3D12MemAlloc.cpp, C++17 and /EHsc.
#include <cstdio>
#include <cstdlib>
#include <system_error>
#include <dxgi1_6.h>
#include <wrl/client.h>

static int failures;
static void before_prune() {
    if (failures) {
        --failures;
        throw std::system_error(std::make_error_code(std::errc::resource_unavailable_try_again));
    }
}
#define LARP_D3D12MA_TEST_PRUNE before_prune
#include "../d3d12ma/shim.cpp"

#define CHECK(x) do { if (!(x)) { std::fprintf(stderr, "failed line %d: %s\n", __LINE__, #x); std::abort(); } } while (0)

int main() {
    using Microsoft::WRL::ComPtr;
    ComPtr<IDXGIFactory4> factory;
    ComPtr<IDXGIAdapter> adapter;
    ComPtr<ID3D12Device> device;
    CHECK(SUCCEEDED(CreateDXGIFactory1(IID_PPV_ARGS(&factory))));
    CHECK(SUCCEEDED(factory->EnumWarpAdapter(IID_PPV_ARGS(&adapter))));
    CHECK(SUCCEEDED(D3D12CreateDevice(adapter.Get(), D3D_FEATURE_LEVEL_11_0, IID_PPV_ARGS(&device))));
    Heaps* h = nullptr;
    CHECK(SUCCEEDED(larp_d3d12ma_create(device.Get(), adapter.Get(), 32ull << 20, &h)));
    const D3D12_RESOURCE_ALLOCATION_INFO info = {65536, 65536};
    auto make = [&] {
        D3D12MA::ALLOCATION_DESC desc = {};
        desc.CustomPool = h->pools[0];
        D3D12MA::Allocation* a = nullptr;
        CHECK(SUCCEEDED(h->allocator->AllocateMemory(&desc, &info, &a)));
        Piece* piece = piece_for(h, a, 0);
        CHECK(piece);
        return piece;
    };
    auto bytes = [&] {
        UINT64 all, taken;
        larp_d3d12ma_bytes(h, &all, &taken);
        return taken;
    };
    Piece* first = make();
    Piece* last = make();
    CHECK(first->heap == last->heap && bytes() == 131072);
    CHECK(first->Release() == 0 && bytes() == 65536);
    CHECK(h->taken.at(last->heap).taken == 65536);
    CHECK(last->AddRef() == 2);
    failures = 1;
    CHECK(last->Release() == 1 && failures == 1);
    // Keep an observer reference to prove the last Piece dropped exactly one.
    auto* a = last->allocation;
    CHECK(a->AddRef() == 2);
    try {
        CHECK(last->Release() == 0);
    } catch (const std::system_error&) {
        std::printf("escaped final release, remaining refs %lu\n", a->Release());
        return 2;
    }
    CHECK(failures == 0 && a->Release() == 0 && bytes() == 0);
    UINT64 sparse[2], count, free;
    larp_d3d12ma_sparse(h, 1000, sparse, 2, &count, &free);
    CHECK(count == 0 && free == 0 && h->taken.empty());
    Piece* next = make();
    CHECK(h->taken.at(next->heap).taken == 65536);
    CHECK(next->Release() == 0 && h->taken.empty() && bytes() == 0);
    for (auto* pool : h->pools) pool->Release();
    h->allocator->Release();
    delete h;
    std::puts("PASS final release, sparse cleanup and reuse");
}
