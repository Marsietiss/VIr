// RT-WAVE (crate::rr::finite): counts the texels of an image that hold no finite number, that are
// negative and that are zero, by the bits (no float test a compiler could fold away). With GUARD it
// also stores the image's colour with those first two kinds put to 0.
#if GUARD
#define RS "RootConstants(num32BitConstants=4, b0), DescriptorTable(SRV(t0), UAV(u1)), UAV(u0)"
RWTexture2D<float4> safe_out : register(u1);
#else
#define RS "RootConstants(num32BitConstants=4, b0), DescriptorTable(SRV(t0)), UAV(u0)"
#endif
cbuffer Constants : register(b0) {
    uint3 size;
    // The first depth of a volume (an array's first slice is in its view).
    uint first;
};
#if VOLUME
Texture3D<float4> image : register(t0);
#else
Texture2DArray<float4> image : register(t0);
#endif
// Texels looked at; not finite; of those with a NaN; of those in the fourth channel alone; negative; zero.
RWByteAddressBuffer counts : register(u0);
#define KINDS 5
groupshared uint found[KINDS];

bool4 endless(float4 c) {
    return (asuint(c) & 0x7f800000u) == 0x7f800000u;
}

[RootSignature(RS)]
[numthreads(8, 8, 1)]
void main(uint3 id : SV_DispatchThreadID, uint lane : SV_GroupIndex) {
    if (lane < KINDS) {
        found[lane] = 0;
    }
    GroupMemoryBarrierWithGroupSync();
    if (all(id < size)) {
        float4 c = image[uint3(id.xy, id.z + first)];
        bool4 bad = endless(c);
#if GUARD
        bool3 below = c.rgb < 0.0;
        bool lost = any(bad.rgb);
        float3 safe = max(c.rgb, 0.0);
        safe_out[id.xy] = float4(lost ? float3(0.0, 0.0, 0.0) : safe, bad.a ? 0.0 : c.a);
        bad.a = false;
        bool minus = any(below);
#else
        bool minus = any(c < 0.0);
#endif
        if (any(bad)) {
            InterlockedAdd(found[0], 1);
            if (any((asuint(c) & 0x7fffffffu) > 0x7f800000u)) {
                InterlockedAdd(found[1], 1);
            }
            if (!any(bad.rgb)) {
                InterlockedAdd(found[2], 1);
            }
        } else if (minus) {
            InterlockedAdd(found[3], 1);
        } else if (!any(c.rgb)) {
            InterlockedAdd(found[4], 1);
        }
    }
    GroupMemoryBarrierWithGroupSync();
    // One add a group and kind, and none where there is nothing: the buffer is in the CPU's memory.
    if (lane < KINDS && found[lane] != 0) {
        counts.InterlockedAdd(4 + lane * 4, found[lane]);
    }
    if (all(id == 0)) {
        counts.InterlockedAdd(0, size.x * size.y * size.z);
    }
}
