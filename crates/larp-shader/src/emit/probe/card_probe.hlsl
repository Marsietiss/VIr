// RT-SHIMMER-2 card probe (emit/card_probe_tests.rs): what this card and driver do with the forms a
// replacement shader and a translation differ in. One group of 64 threads; thread i takes entry i of
// `In` (four dwords: a, b, c, d) and texel (i & 7, i >> 3) of each texture, and writes 64 dwords at
// 256 * i of `Out`. Compiled twice by the test: as a replacement is (-O3) and strict (-O3 -Gis).
//
// Out dwords of a thread:
//  0 marked multiply-add (precise mad)            1 unmarked multiply-add (mad, not precise)
//  2 strict multiply then add (a * b + c)         3 d * b + c, not precise (fast flags)
//  4 compares of a and b, not precise: bit 0 a < b, 1 a >= b, 2 !(a < b), 3 a == b, 4 a != b,
//    5 a > b, 6 a <= b, 7 !(a >= b)
//  5 the distant shadow upsample's choice (17829ac71aab4e8d line 1272): bit 0 d(c) < d(d),
//    bit 1 min(d(c), d(d)) < 0.035, with d(z) = |mad(-|a|, 1 / |z|, 1)|
//  6 unmarked multiply-add of (-|a|, 1 / |c|, 1), 7 its absolute value
//  8..11  Load().x through a float handle, as bits: R16_UINT, R32_UINT, R8_UINT, R32_FLOAT
//  12..14 Load().x through an integer handle: R16_UINT, R32_UINT, R8_UINT
//  16..19 GatherRed through a float handle, R16_UINT   20..23 R32_UINT   24..27 R8_UINT
//  28..31 GatherRed, R32_FLOAT (bits)
//  32..35 GatherRed through an integer handle, R16_UINT   36..39 R32_UINT   40..43 R8_UINT
//  44 WaveActiveBitOr of dword 9 (float handle)    45 WaveActiveBitOr of dword 13 (integer handle)
//  46 WaveGetLaneCount                             47 WaveGetLaneIndex
//  48 the float-handle R32_UINT Load moved through a select and a float variable, as bits
//  49 dword 9 compared as a float with itself (1 = equal): a NaN pattern gives 0, anything else 1
//  50 (odd threads have returned by now) WaveReadLaneAt of the neighbour's (i ^ 1) dword 9
//  51 WaveReadLaneAt of the neighbour's thread number + 1 (0 = nothing came back)
//  52 thread number + 1 (positive control that the thread ran to the end)
//  53 the stencil plane's (32-bit depth) Load().y through a float handle, 54 through an integer handle
//  57, 58 the same for the stencil plane of a 24-bit depth texture
//  59 R16_FLOAT Load through a float handle, 60..63 its GatherRed (the texel is the pattern's low 16 bits)
//  55 R8G8_UINT's Load().y through a float handle, 56 through an integer handle
ByteAddressBuffer In : register(t0, space1);
RWByteAddressBuffer Out : register(u0, space1);
SamplerState point_clamp : register(s0, space0);

Texture2D<float4> ftex(uint i) { Texture2D<float4> t = ResourceDescriptorHeap[i]; return t; }
Texture2D<uint4> utex(uint i) { Texture2D<uint4> t = ResourceDescriptorHeap[i]; return t; }
RWTexture2D<float4> fout(uint i) { RWTexture2D<float4> t = ResourceDescriptorHeap[i]; return t; }

float dist(float a, float z)
{
    precise float inv = 1.0f / abs(z);
    precise float neg = (-0.0f) - abs(a);
    return abs(mad(neg, inv, 1.0f));
}

[numthreads(64, 1, 1)]
void main(uint3 tid : SV_DispatchThreadID)
{
    uint i = tid.x;
    uint o = i * 256u;
    uint4 w = In.Load4(i * 16u);
    float a = asfloat(w.x), b = asfloat(w.y), c = asfloat(w.z), d = asfloat(w.w);

    precise float marked = mad(a, b, c);
    Out.Store(o + 0u, asuint(marked));
    float unmarked = mad(b, a, c);
    Out.Store(o + 4u, asuint(unmarked));
    precise float product = a * b;
    precise float sum = product + c;
    Out.Store(o + 8u, asuint(sum));
    float loose = d * b + c;
    Out.Store(o + 12u, asuint(loose));

    uint cmp = 0u;
    if (a < b) cmp |= 1u;
    if (a >= b) cmp |= 2u;
    if (!(a < b)) cmp |= 4u;
    if (a == b) cmp |= 8u;
    if (a != b) cmp |= 16u;
    if (a > b) cmp |= 32u;
    if (a <= b) cmp |= 64u;
    if (!(a >= b)) cmp |= 128u;
    Out.Store(o + 16u, cmp);

    float dc = dist(a, c);
    float dd = dist(a, d);
    uint both = asuint(dc) | asuint(dd);
    float least = ((both & 0x7fffffffu) == 0u) ? asfloat(both) : min(dc, dd);
    uint pick = 0u;
    if (dc < dd) pick |= 1u;
    if (least < 0.035f) pick |= 2u;
    Out.Store(o + 20u, pick);
    precise float inv_c = 1.0f / abs(c);
    precise float neg_a = (-0.0f) - abs(a);
    float m = mad(neg_a, inv_c, 1.0f);
    Out.Store(o + 24u, asuint(m));
    Out.Store(o + 28u, asuint(abs(m)));

    int3 at = int3(int(i & 7u), int(i >> 3u), 0);
    float2 uv = float2((float(at.x) + 1.0f) / 8.0f, (float(at.y) + 1.0f) / 8.0f);
    uint f16 = asuint(ftex(0u).Load(at).x);
    uint f32 = asuint(ftex(1u).Load(at).x);
    uint f8 = asuint(ftex(2u).Load(at).x);
    uint ff = asuint(ftex(3u).Load(at).x);
    Out.Store4(o + 32u, uint4(f16, f32, f8, ff));
    uint u32v = utex(1u).Load(at).x;
    // The history word's way out: bits stored through a float-typed handle (slots 8 R16_UINT,
    // 9 R32_UINT, 10 R32_FLOAT, 11 R8_UINT, 12 R16_FLOAT); the test reads the textures back.
    fout(8u)[at.xy] = asfloat(u32v).xxxx;
    fout(9u)[at.xy] = asfloat(u32v).xxxx;
    fout(10u)[at.xy] = asfloat(u32v).xxxx;
    fout(11u)[at.xy] = asfloat(u32v).xxxx;
    fout(12u)[at.xy] = asfloat(u32v).xxxx;
    // An R16_FLOAT texture (slot 7) holding the texels' low 16 bits: what Load and GatherRed give.
    Out.Store(o + 236u, asuint(ftex(7u).Load(at).x));
    Out.Store4(o + 240u, asuint(ftex(7u).GatherRed(point_clamp, uv)));
    Out.Store3(o + 48u, uint3(utex(0u).Load(at).x, u32v, utex(2u).Load(at).x));
    Out.Store4(o + 64u, asuint(ftex(0u).GatherRed(point_clamp, uv)));
    Out.Store4(o + 80u, asuint(ftex(1u).GatherRed(point_clamp, uv)));
    Out.Store4(o + 96u, asuint(ftex(2u).GatherRed(point_clamp, uv)));
    Out.Store4(o + 112u, asuint(ftex(3u).GatherRed(point_clamp, uv)));
    Out.Store4(o + 128u, utex(0u).GatherRed(point_clamp, uv));
    Out.Store4(o + 144u, utex(1u).GatherRed(point_clamp, uv));
    Out.Store4(o + 160u, utex(2u).GatherRed(point_clamp, uv));
    Out.Store(o + 176u, WaveActiveBitOr(f32));
    Out.Store(o + 180u, WaveActiveBitOr(u32v));
    Out.Store(o + 184u, WaveGetLaneCount());
    Out.Store(o + 188u, WaveGetLaneIndex());
    float carried = ftex(1u).Load(at).x;
    float moved = ((w.x & 1u) != 0u) ? carried : ftex(1u).Load(int3(at.x, at.y, 0)).x;
    Out.Store(o + 192u, asuint(moved));
    Out.Store(o + 196u, (carried == carried) ? 1u : 0u);

    Out.Store2(o + 212u, uint2(asuint(ftex(5u).Load(at).y), utex(5u).Load(at).y));
    Out.Store2(o + 220u, uint2(asuint(ftex(4u).Load(at).y), utex(4u).Load(at).y));
    Out.Store2(o + 228u, uint2(asuint(ftex(6u).Load(at).y), utex(6u).Load(at).y));

    uint mine = i + 1u;
    if ((i & 1u) != 0u)
    {
        Out.Store(o + 208u, mine);
        return;
    }
    uint lane = WaveGetLaneIndex() ^ 1u;
    Out.Store(o + 200u, WaveReadLaneAt(f32, lane));
    Out.Store(o + 204u, WaveReadLaneAt(mine, lane));
    Out.Store(o + 208u, mine);
}
