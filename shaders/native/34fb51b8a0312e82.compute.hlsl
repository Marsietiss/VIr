// 34fb51b8a0312e82, compute: CS_ScreenProbes_TemporalResolve_ReflectiveCaustics - the temporal GI
// reprojection and accumulation of the screen probes (diffuse, specular, translucent, half-res
// 6-5-5). A NATIVE implementation (crates/larp-gpu/src/native.rs, LARP_NATIVE_34FB51B8), not a
// replacement: it runs only where the layer proved the program's contract at the dispatch, and the
// translation runs everywhere else.
//
// Ported from VODKA's hand-written replacement (ref/vodka, GPL-3.0-or-later; credit skuza /
// Antigravity and the sprint authors), judged against our differential, not trusted: their file is
// compiled -O3 without -Gis and is NOT known exact. The algorithm-level collapse is theirs (27-branch
// material switch -> bitmask selects, 4 bilateral taps vectorized branchless, batched table Load3/4,
// redundant constant reloads removed, history/AO gathers skipped when disoccluded); the check mode,
// the planted faults, the heap-layout include and the no-early-return structure are this task's.
//
// What the console program does (its disassembly; the translation's interface, iface.log):
//   user-data dwords 4/5 = the two descriptor tables (root params 0/1); t252 the slot lists, t253
//   the raw byte shifts; s0 point-clamp, s1 linear-clamp (immediate). 8x4 console groups, one host
//   wave; group (gx,gy) owns pixels (gx*8+tx, gy*4+ty). Table 0: depth +2752, tile mask +1792,
//   cbTile +3936, gbufMat +1856, mv +2080, exp +736, prevExp +1216, expLut +2560, cbTonemap +3840.
//   Table 1: cam +0, prevDepth +32, gbufNorm +64, curTrans +96, prevMeta +128, prevSpec +160,
//   gbufRough +192, halfDepthAo +224, giFlags +256, prevDiff +288, prevHalf +320, curSpec +352,
//   curHalf +384, prevTrans +416, prevNorm +448, curDiff +480, outZ +512, outMeta +544, outNorm +576,
//   outSpec2P +608, outSpecP +640, outSpecU +672, outDiffU +704, outDiffP +736, outSpecA +768,
//   outSpec2U +800, outHalf +832, cbPrevVP +864, cbMain +896.
//   History behaviour (SHADOW-GHOST-1 S1, kept): at disocclusion (class mismatch, depth step, normal
//   flip) the reprojection weights go to 0, wSum <= 0, and the pixel gets its FRESH value with no
//   history blend; the metadata's history count restarts at 1. The ghost mechanism passes through
//   this reset, so the native code must not soften it.
//
// Variants (defines; build.rs):
//   (default)       the algorithm above.
//   NATIVE_EXACT    the same code (with NATIVE_CHECK: no tolerance).
//   NATIVE_CHECK    the check variant: the translation ran first; every store reads the title's
//                   texel, stores the native value, reads it back through the view's format,
//                   restores the title's, and counts the difference (native_check.hlsli).
//   NATIVE_HISTORY  RT-CYCLE, a diagnostic: stores nothing, counts the frames of history each pixel keeps
//                   and the term that cut them (native_history.hlsli).
//   NATIVE_PLANTED  device test only, never built into the layer: 1 halves the diffuse result;
//                   2 scales it 1.5x. Both MUST fail the differential.
//
// EXACT: every float operation is the console's, in its order, fused where it is fused and rounded
// where it is rounded (the comments name the listing's addresses), with its product rule (0 times
// anything is +0: mulz below; a plain product only where no operand can be infinite or NaN, or where
// the sign of a zero is lost in the next step). `all-gis` compiles it as strict as a
// translation is; the driver still fuses each `mad`. What is ours is only what changes no bit: the four
// taps side by side, the loads together, no gather where every weight is 0.
//
// native: texel-check
// native: history
// native: all-gis
// native: root-views

#include "../replace/view_heap_layout.hlsli"

cbuffer UserData : register(b0, space0) { uint4 ud[2]; };

ByteAddressBuffer t_tables : register(t252, space1);
ByteAddressBuffer t_shifts : register(t253, space1);

SamplerState s0 : register(s0, space0);
SamplerState s1 : register(s1, space0);

static const uint NULL_VIEW_SLOT = NULL_SLOT;
static const uint SHIFT_MAX_SLOT = 2097151u;
static const uint RAW_MAX_OFFSET = 2147483584u;

#ifndef NATIVE_PLANTED
#define NATIVE_PLANTED 0
#endif

// The check word lives in user-data dword 6 (ud[1].z), which the translation does not read.
#define NATIVE_CHECK_DWORD 6
#ifdef NATIVE_HISTORY
#include "native_history.hlsli"
#else
#include "native_check.hlsli"
#endif

#include "native_root.hlsli"
ROOT_VIEW(cbMain, b128)
ROOT_VIEW(cbTile, b133)
ROOT_VIEW(camBuf, b130)
ROOT_VIEW(cbPrevVP, b134)
ROOT_VIEW(prevExpBuf, b131)
ROOT_VIEW(cbTonemap, b129)
ROOT_VIEW(expBuf, b132)

uint table_word_at(uint table_dw_base, uint entry_byte_off)
{
    return t_tables.Load(table_dw_base + (entry_byte_off >> 3u));
}

ByteAddressBuffer open_cbv_word(uint w, out uint base_off)
{
    bool hi = (w >> 31u) != 0u;
    base_off = select(hi, w << 4u, 0u);
    uint slot = min(select(hi, HEAP_VIEW_SLOT, w), NULL_VIEW_SLOT);
    ByteAddressBuffer buf = ResourceDescriptorHeap[slot];
    return buf;
}

ByteAddressBuffer open_raw_word(uint w, out uint base_off)
{
    bool hi = (w >> 31u) != 0u;
    uint sh = t_shifts.Load(min(w, SHIFT_MAX_SLOT) << 2u);
    base_off = select(hi, w << 4u, sh);
    uint slot = min(select(hi, HEAP_VIEW_SLOT, w), NULL_VIEW_SLOT);
    ByteAddressBuffer buf = ResourceDescriptorHeap[slot];
    return buf;
}

uint raw_off(uint base_off, uint off)
{
    uint sum = base_off + off;
    return min(select(sum < base_off, off, sum), RAW_MAX_OFFSET);
}

// The console's legacy product (v_mul_legacy_f32): +0 where either operand is 0, whatever the other.
// PROGRAMS-1 (NATIVE_FAST_MUL): the product as a translation under LARP_LEGACY_MUL_FAST=3 makes it: guarded only where a
// factor is itself a quotient, root, logarithm or exponential (mulz; a NaN factor then gives +0), else plain (mulp).
#ifdef NATIVE_FAST_MUL
float  mulz(float a, float b)   { precise float  p = a * b; return select((p < 0.0f) | (p > 0.0f), p, 0.0f); }
float3 mulz(float3 a, float3 b) { precise float3 p = a * b; return select(or(p < 0.0f, p > 0.0f), p, 0.0f); }
float4 mulz(float4 a, float4 b) { precise float4 p = a * b; return select(or(p < 0.0f, p > 0.0f), p, 0.0f); }
float3 mulz(float a, float3 b)  { return mulz(a.xxx, b); }
float3 mulz(float3 a, float b)  { return mulz(a, b.xxx); }
float  mulp(float a, float b)   { precise float  p = a * b; return p; }
float3 mulp(float3 a, float3 b) { precise float3 p = a * b; return p; }
float4 mulp(float4 a, float4 b) { precise float4 p = a * b; return p; }
float3 mulp(float a, float3 b)  { precise float3 p = a * b; return p; }
float3 mulp(float3 a, float b)  { precise float3 p = a * b; return p; }
#else
float  mulz(float a, float b)   { return select((a == 0.0f) | (b == 0.0f), 0.0f, a * b); }
float3 mulz(float a, float3 b)  { return select(or(a == 0.0f, b == 0.0f), 0.0f, a * b); }
float3 mulz(float3 a, float b)  { return mulz(b, a); }
float4 mulz(float4 a, float4 b) { return select(or(a == 0.0f, b == 0.0f), 0.0f, a * b); }
#define mulp(a, b) mulz(a, b)
#endif

// v_fract_f32 of a finite value: below 1.
float2 fract_below_1(float2 v) { return min(frac(v), 0.99999994f); }

// 0x354-0x42c: x, y on the 12-bit grid of [-1, 1], so nothing here is infinite or NaN.
float3 decode_oct(float2 e)
{
    float nz = (1.0f - abs(e.x)) - abs(e.y);
    float t  = saturate(-nz);
    float2 xy = select(e >= 0.0f, -t, t) + e;
    float r = rsqrt(mad(nz, nz, mad(xy.x, xy.x, xy.y * xy.y)));
    return float3(xy, nz) * r;
}

// 0x12d8-0x1430.
float2 encode_oct_unorm(float3 n)
{
    float invL1 = 1.0f / ((abs(n.y) + abs(n.x)) + abs(n.z));
    float negZ = saturate(n.z * -invL1);
    float2 oct = mad(n.xy, invL1, select(n.xy * invL1 >= 0.0f, negZ, -negZ));
    return mad(oct, 0.5f, 0.5f);
}

uint pack_rgb9e5(float3 rgb)
{
    float3 c = min(max(rgb, 0.0f), 65408.0f);
    float maxC = max(1.52587891e-05f, max(c.x, max(c.y, c.z)));
    uint e = (asuint(maxC) + 125845504u) & 2139095040u;
    float bias = asfloat(e);
    uint r = asuint(bias + c.x) & 511u;
    uint g = asuint(bias + c.y);
    uint b = asuint(bias + c.z);
    return ((e << 4u) + 268435456u) | (b << 18u) | (g << 9u) | r;
}

// 0x14a8-0x14b8: green, then red, then blue.
float luma(float3 c)
{
    return mad(0.0720999986f, c.z, mad(0.212500006f, c.x, 0.715399981f * c.y));
}
float tonemap_rcp(float3 c, float s)  { return 1.0f / mad(s, luma(c), 1.0f); }
float3 tonemap_inv(float3 c, float s) { return mulz(1.0f / mad(-luma(c), s, 1.0f), c); }

// 0xe40-0xf64: the taps in the console's order, (1,0), (0,0), (1,1), (0,1); one without weight reads as 0.
float weighted(bool4 pos, float4 w, float4 g)
{
    g = select(pos, g, 0.0f);
    return mad(g.x, w.x, mad(g.y, w.y, mad(g.w, w.w, g.z * w.z)));
}
float3 weighted_gather_rgb(float4 w, float4 gR, float4 gG, float4 gB)
{
    bool4 pos = (w > 0.0f);
    return float3(weighted(pos, w, gR), weighted(pos, w, gG), weighted(pos, w, gB));
}

// The words `g` a gather of red at `at` gave, as a translation under LARP_GATHER_BITS=1 has them (`lower.rs`
// `gathered_bits`): a gather through a float view turns a word below 0x00800000 into 0 and every NaN into one; such
// a word is the texel's own, by a load. The translation always loads all four; here nothing is loaded where the
// gather gave neither a 0 nor a NaN, which changes no bit (an integer view keeps its words).
uint4 gathered_words(Texture2D<float4> tex, float2 at, uint4 g)
{
#ifdef NATIVE_FAST_MUL
    const uint4 a = g & 0x7FFFFFFFu;
    [branch]
    if (any(or(a == 0u, a > 0x7F800000u)))
    {
        uint w, h, levels;
        tex.GetDimensions(0u, w, h, levels);
        const float2 n = float2((float)w, (float)h);
        precise float2 t = at * n - 0.498046875f;
        const float2 first = floor(t);
        const int2 lo = int2(min(max(first, 0.0f), n - 1.0f));
        const int2 hi = int2(min(max(first + 1.0f, 0.0f), n - 1.0f));
        const uint4 l = asuint(float4(
            tex.Load(int3(lo.x, hi.y, 0)).x,
            tex.Load(int3(hi.x, hi.y, 0)).x,
            tex.Load(int3(hi.x, lo.y, 0)).x,
            tex.Load(int3(lo.x, lo.y, 0)).x));
        const uint4 b = l & 0x7FFFFFFFu;
        const bool4 flushed = and(a == 0u, b < 0x00800000u);
        const bool4 quieted = and(a > 0x7F800000u, b > 0x7F800000u);
        g = select(or(flushed, quieted), l, g);
    }
#endif
    return g;
}

// 1 / a as today's translation makes it where a rounding to a whole number reads it (`lower.rs` `rcp_rounded`): the
// card's quotient moved to the reciprocal rounded to nearest. Only the history count's 1 / wSum is one here.
float rcp_count(float a)
{
#ifdef NATIVE_FAST_MUL
    const uint ab = asuint(a);
    precise float q = 1.0f / a;
    const uint r0 = asuint(q);
    const uint ma = (ab & 0x7FFFFFu) | 0x800000u;
    const bool normal = (((ab >> 23u) & 255u) - 1u) <= 250u;
    int d = (int)(ma * ((r0 & 0x7FFFFFu) | 0x800000u));
    precise float inv = (asfloat(r0 & 0x7FFFFFFFu) * asfloat(ab & 0x7F800000u)) * asfloat(0x34000000u);
    precise float off = (float)d * inv;
    const uint rb = r0 - (uint)(int)round(off);
    d = (int)(ma * ((rb & 0x7FFFFFu) | 0x800000u)) << 1u;
    const uint r1 = rb - select(d > (int)ma, 1u, 0u) + select(d < -(int)ma, 1u, 0u);
    return asfloat(select(normal, r1, r0));
#else
    return 1.0f / a;
#endif
}

[WaveSize(32)]
[numthreads(8, 4, 1)]
void main(uint3 dtid : SV_DispatchThreadID, uint gi : SV_GroupIndex)
{
    const uint2 pix = dtid.xy;
    const float2 pixF = float2(pix);
    const uint t0Base = (ud[1].x >> 5u) << 2u;
    const uint t1Base = (ud[1].y >> 5u) << 2u;

    // 1. Load main CBV and screen-bounds early-out (no return: every thread reaches NFINISH, so
    //    the check's group count is the dispatch's even when a whole group is out of bounds).
    uint cbMainBase;
    OPEN_CBV(cbMain, table_word_at(t1Base, 896u), cbMainBase);
    float4 screenParams = asfloat(cbMain.Load4(min(cbMainBase + 16u, RAW_MAX_OFFSET)));
    float2 maxCoord = screenParams.xy - 1.0f;
    if (!((maxCoord.x < pixF.x) | (maxCoord.y < pixF.y)))
    {
        uint4 cbMain32 = cbMain.Load4(min(cbMainBase + 32u, RAW_MAX_OFFSET));
        const uint enableReproj = cbMain32.x;
        const uint packFlag     = cbMain32.w;

        uint camBase;
        OPEN_RAW(camBuf, table_word_at(t1Base, 0u), camBase);

        // 2. Depth == 0 or optional 16x16 tile skip mask -> unified early clear.
        Texture2D<float4> depthTex = ResourceDescriptorHeap[min(table_word_at(t0Base, 2752u), NULL_VIEW_SLOT)];
        float depth = depthTex.Load(int3(pix, 0)).x;
        bool doClear = (depth == 0.0f);
        if (!doClear)
        {
            uint cbTileBase;
            OPEN_CBV(cbTile, table_word_at(t0Base, 3936u), cbTileBase);
            uint2 tileEnable = cbTile.Load2(min(cbTileBase + 2520u, RAW_MAX_OFFSET)); // +2512 .zw
            if ((tileEnable.x != 0u) & (tileEnable.y != 0u))
            {
                Texture2D<float4> tileMaskTex = ResourceDescriptorHeap[min(table_word_at(t0Base, 1792u), NULL_VIEW_SLOT)];
                doClear = (asuint(tileMaskTex.Load(int3(pix >> 4u, 0)).x) != 0u);
            }
        }

        if (doClear)
        {
            uint4 uavPack = t_tables.Load4(t1Base + 80u); // tab1 + 640, 672, 704, 736
            if (packFlag != 0u)
            {
                RWTexture2D<float4> outDiffP = ResourceDescriptorHeap[min(uavPack.w, NULL_VIEW_SLOT)];
                RWTexture2D<float4> outSpecP = ResourceDescriptorHeap[min(uavPack.x, NULL_VIEW_SLOT)];
                NSTORE(outDiffP, pix, 0.0f);
                NSTORE(outSpecP, pix, 0.0f);
            }
            else
            {
                RWTexture2D<float4> outDiffU = ResourceDescriptorHeap[min(uavPack.z, NULL_VIEW_SLOT)];
                RWTexture2D<float4> outSpecU = ResourceDescriptorHeap[min(uavPack.y, NULL_VIEW_SLOT)];
                NSTORE(outDiffU, pix, 0.0f);
                NSTORE(outSpecU, pix, 0.0f);
            }

            float clearDepth = asfloat(camBuf.Load(raw_off(camBase, 56u)));
            uint3 uavGbuf = t_tables.Load3(t1Base + 64u); // tab1 + 512, 544, 576
            RWTexture2D<float4> outLinearDepth = ResourceDescriptorHeap[min(uavGbuf.x, NULL_VIEW_SLOT)];
            RWTexture2D<float4> outNormalOct   = ResourceDescriptorHeap[min(uavGbuf.z, NULL_VIEW_SLOT)];
            NSTORE(outLinearDepth, pix, clearDepth.xxxx);
            NSTORE(outNormalOct, pix, 0.0f);
        }
        else
        {
            // 3. Batch-load tab1 descriptor slots (6 Load4 + 1 Load3 replaces 27 scalar table loads).
            uint3 tab1_032 = t_tables.Load3(t1Base + 4u);  // +32 prevDepth, +64 gbufNorm, +96 curTrans
            uint4 tab1_128 = t_tables.Load4(t1Base + 16u); // +128 prevMeta, +160 prevSpec, +192 gbufRough, +224 halfDepthAo
            uint4 tab1_256 = t_tables.Load4(t1Base + 32u); // +256 giFlags,  +288 prevDiff, +320 prevHalf,  +352 curSpec
            uint4 tab1_384 = t_tables.Load4(t1Base + 48u); // +384 curHalf,  +416 prevTrans,+448 prevNorm,  +480 curDiff
            uint4 tab1_512 = t_tables.Load4(t1Base + 64u); // +512 outZ,     +544 outMeta,  +576 outNorm,   +608 outSpec2P
            uint4 tab1_640 = t_tables.Load4(t1Base + 80u); // +640 outSpecP, +672 outSpecU, +704 outDiffU,  +736 outDiffP
            uint4 tab1_768 = t_tables.Load4(t1Base + 96u); // +768 outSpecA, +800 outSpec2U,+832 outHalf,   +864 cbPrevVP

            const float2 uv = saturate((pixF + 0.5f) * screenParams.zw);
#ifdef NATIVE_HISTORY
            his_surface = true;
            his_uv = uv;
#endif

            // 4. Load current G-buffer, exposure, camera basis, and motion vector.
            Texture2D<float4> gbufNormTex  = ResourceDescriptorHeap[min(tab1_032.y, NULL_VIEW_SLOT)];
            Texture2D<float4> gbufRoughTex = ResourceDescriptorHeap[min(tab1_128.z, NULL_VIEW_SLOT)];
            Texture2D<float4> curDiffTex   = ResourceDescriptorHeap[min(tab1_384.w, NULL_VIEW_SLOT)];
            Texture2D<float4> gbufMatTex   = ResourceDescriptorHeap[min(table_word_at(t0Base, 1856u), NULL_VIEW_SLOT)];
            Texture2D<float4> mvTex        = ResourceDescriptorHeap[min(table_word_at(t0Base, 2080u), NULL_VIEW_SLOT)];

            uint expBase;
            OPEN_RAW(expBuf, table_word_at(t0Base, 736u), expBase);
            float2 expCur = asfloat(expBuf.Load2(raw_off(expBase, 0u)));

            float3 normRGB   = gbufNormTex.Load(int3(pix, 0)).xyz;
            uint   roughWord = asuint(gbufRoughTex.Load(int3(pix, 0)).x);
            uint   matFlags  = asuint(gbufMatTex.Load(int3(pix, 0)).y);
            float3 curDiff   = curDiffTex.Load(int3(pix, 0)).xyz;
            curDiff = mulp(expCur.x, curDiff);
            float2 mv        = mvTex.SampleLevel(s0, uv, 0.0f).xy;

            float4 cam8    = asfloat(camBuf.Load4(raw_off(camBase, 8u)));
            float4 cam24   = asfloat(camBuf.Load4(raw_off(camBase, 24u)));
            float3 cam40   = asfloat(camBuf.Load3(raw_off(camBase, 40u)));
            float2 mvScale = asfloat(camBuf.Load2(raw_off(camBase, 76u)));

            // Decode 24-bit packed 12+12 octahedral normal.
            uint3 n8 = uint3(255.0f * normRGB);
            uint n24 = n8.x | (n8.y << 8u) | (n8.z << 16u);
            float2 octRaw = mad(0.000488400517f, float2(n24 & 4095u, (n24 >> 12u) & 4095u), -1.0f);
            float3 N = decode_oct(octRaw);

            // Decode roughness and material surface class (branchless).
            uint roughBits3 = (roughWord >> 4u) & 7u;
            uint roughBits4 = roughWord & 15u;
            bool roughBit7  = ((roughWord >> 7u) & 1u) != 0u;
            float rough3 = (float)roughBits3 * 0.142857149f;
            float rough4 = (float)roughBits4 * 0.0666666701f;

            uint matId3 = matFlags & 7u;
            uint matId2 = matFlags & 3u;
            bool isMat1 = (matId2 == 1u);
            bool isMat2 = (matId3 == 2u);
            bool isMat1Or2 = isMat1 | isMat2;
            uint surfaceClass = select(isMat1, 1u,
                select(isMat2, 2u,
                select((matId3 == 3u) | ((matFlags & 64u) != 0u), 3u, 0u)));

            // Reconstruct linear depth and view/world-relative position.
            float2 ndc = float2(mad(uv.x, 2.0f, -1.0f), mad(uv.y, -2.0f, 1.0f));
            float linearZ = mulp(cam8.x, 1.0f / ((cam8.y + 1.0f) - depth));
            float3 rayDir = float3(
                mad(cam8.z,  ndc.x, mad(cam8.w,  ndc.y, cam24.x)),
                mad(cam24.y, ndc.x, mad(cam24.z, ndc.y, cam24.w)),
                mad(cam40.x, ndc.x, mad(cam40.y, ndc.y, cam40.z)));
            float3 pos = mulp(rayDir, linearZ);

            // Reprojected UV and gather coordinates.
            float2 prevUV = mad(mvScale, mv, uv);
            float2 prevPixF = mad(screenParams.xy, prevUV, -0.5f);
            float2 gatherUV = (floor(prevPixF) + 1.0f) * screenParams.zw;

            // 5. Temporal reprojection and diffuse GI accumulation.
            float4 reprojW = 0.0f;
            float3 diffOut = curDiff;
            float  blendFactor = 0.0f;
            float  specHistFactor = 1.0f;
            int    effHistCount = 1;
            float  negMaxPrevDepth = asfloat(0x80000000u);
            float  prevExp = 0.0f;
#if NATIVE_PLANTED == 9
            float3 dbgProbe = 0.0f;
#endif

            bool reprojInBounds = (enableReproj != 0u) &
                (abs(mad(prevUV.x, 2.0f, -1.0f)) < 1.0f) &
                (abs(mad(prevUV.y, -2.0f, 1.0f)) < 1.0f);

            if (reprojInBounds)
            {
                Texture2D<float4> prevDepthTex = ResourceDescriptorHeap[min(tab1_032.x, NULL_VIEW_SLOT)];
                Texture2D<float4> prevNormTex  = ResourceDescriptorHeap[min(tab1_384.z, NULL_VIEW_SLOT)];
                Texture2D<float4> prevMetaTex  = ResourceDescriptorHeap[min(tab1_128.x, NULL_VIEW_SLOT)];

                float4 gPrevDepth = abs(prevDepthTex.GatherRed(s0, gatherUV));
                float4 gPrevNormX = prevNormTex.GatherRed(s0, gatherUV);
                float4 gPrevNormY = prevNormTex.GatherGreen(s0, gatherUV);
                uint4  gPrevMeta  = gathered_words(prevMetaTex, gatherUV, asuint(prevMetaTex.GatherRed(s0, gatherUV)));

                // Reproject current position through previous view-projection to gauge parallax speed.
                uint cbPrevVPBase;
                OPEN_CBV(cbPrevVP, tab1_768.w, cbPrevVPBase);
                float4 r0 = asfloat(cbPrevVP.Load4(min(cbPrevVPBase + 416u, RAW_MAX_OFFSET)));
                float4 r1 = asfloat(cbPrevVP.Load4(min(cbPrevVPBase + 432u, RAW_MAX_OFFSET)));
                float4 r2 = asfloat(cbPrevVP.Load4(min(cbPrevVPBase + 448u, RAW_MAX_OFFSET)));
                float4 r3 = asfloat(cbPrevVP.Load4(min(cbPrevVPBase + 464u, RAW_MAX_OFFSET)));

                // 0x5b8-0x648.
                float3 clipXYW = r3.xyw + mad(r2.xyw, pos.z, mad(r1.xyw, pos.y, mulp(r0.xyw, pos.x)));
                float2 clipNdc = mulz(float3(clipXYW.xy, 0.0f), 1.0f / clipXYW.z).xy;
                float du = mad(-0.5f, clipNdc.x, prevUV.x - 0.5f);
                float dv = prevUV.y - mad(clipNdc.y, -0.5f, 0.5f);
                float uvDiff = sqrt(mad(dv, dv, du * du));
                float motionFactor = saturate(999.999939f * uvDiff);
                float normalMotionTerm = saturate(250.0f * uvDiff);

                float maxPrevDepth = max(max(gPrevDepth.w, gPrevDepth.z), max(gPrevDepth.x, gPrevDepth.y));
                negMaxPrevDepth = 0.0f - maxPrevDepth;

                float2 cbMain256 = asfloat(cbMain.Load2(min(cbMainBase + 264u, RAW_MAX_OFFSET))); // +256 .zw
                float  depthRejSlow = asfloat(cbMain.Load(min(cbMainBase + 124u, RAW_MAX_OFFSET))); // +112 .w
                float  depthRejScale = select(motionFactor > 0.5f, cbMain256.x, depthRejSlow);
                float  depthBias = cbMain256.y;

                uint3 cbMain128 = cbMain.Load3(min(cbMainBase + 132u, RAW_MAX_OFFSET)); // +128 .yzw
                int   maxHistA = asint(cbMain128.x);
                int   maxHistB = asint(cbMain128.y);
                float normalRejParam = asfloat(cbMain128.z);

                // Vectorized 4-tap bilateral reprojection weights (Gather order: .w=(0,0), .z=(1,0), .x=(0,1), .y=(1,1)).
                int2 basePos = int2(prevPixF);
                int2 maxCoordI = int2(maxCoord);
                bool x0Ok = (basePos.x >= 0) & (basePos.x < maxCoordI.x);
                bool x1Ok = ((basePos.x + 1) >= 0) & ((basePos.x + 1) < maxCoordI.x);
                bool y0Ok = (basePos.y >= 0) & (basePos.y < maxCoordI.y);
                bool y1Ok = ((basePos.y + 1) >= 0) & ((basePos.y + 1) < maxCoordI.y);
                bool4 tapValid = and(bool4(x0Ok & y1Ok, x1Ok & y1Ok, x1Ok & y0Ok, x0Ok & y0Ok), (gPrevDepth != 0.0f));

                float invSafeZ = 1.0f / max(9.99999975e-06f, linearZ);
                float4 dz = gPrevDepth - linearZ;
                float4 relDz = mulz(min(abs(dz), abs(dz + depthBias)), invSafeZ.xxxx);
                uint4  tapClass = gPrevMeta >> 6u;
                float4 tapRough2 = (float4)((gPrevMeta >> 4u) & 3u) * 0.333333343f;
                float4 tapHist = (float4)(gPrevMeta & 15u);

                float4 disocc = select(tapClass == surfaceClass, saturate(mulp(relDz, depthRejScale.xxxx)), 1.0f);
                float accNormalConf = 0.0f;

                if (!(normalRejParam <= 0.0f))
                {
                    float4 ex = mad(gPrevNormX, 2.0f, -1.0f);
                    float4 ey = mad(gPrevNormY, 2.0f, -1.0f);
                    float4 nz = (1.0f - abs(ex)) - abs(ey);
                    float4 t  = saturate(-nz);
                    float4 ox = select(ex >= 0.0f, -t, t) + ex;
                    float4 oy = select(ey >= 0.0f, -t, t) + ey;
                    float4 invL = rsqrt(mad(nz, nz, mad(ox, ox, oy * oy)));
                    float4 ndot = mad(mulz(invL, nz), N.z, mad(mulz(ox, invL), N.x, mulp(mulz(oy, invL), N.yyyy)));
                    disocc = select(ndot < 0.75f, 1.0f, disocc);

                    float normalMotionScale = mulp(normalRejParam, normalMotionTerm);
                    float4 nConf = select(tapValid, saturate(100.0f * ((0.00999999978f - normalMotionScale) + ndot)), 0.0f);
                    float maxNConf = max(max(nConf.x, nConf.y), max(nConf.z, nConf.w));
                    accNormalConf = select((surfaceClass - 1u) < 2u, maxNConf, select(any(tapValid), 1.0f, 0.0f));
                }

                // 0x6c4-0xd84: each tap in the console's order ((0,0), (1,0), (0,1), (1,1): .w, .z, .x, .y); one that
                // is not valid adds nothing. The sum takes the product fused, the others take it rounded.
                float2 f = fract_below_1(prevPixF);
                float2 omf = 1.0f - f;
                float4 bilinW = float4(omf.x * f.y, f.x * f.y, omf.y * f.x, omf.y * omf.x);
                float4 trust = select(tapValid, 1.0f - disocc, 0.0f);
                reprojW = bilinW * trust;
                float wSum = mad(bilinW.y, trust.y, mad(bilinW.x, trust.x, mad(bilinW.z, trust.z, reprojW.w)));

                // 0x10a0-0x10ec.
                float3 cbMain480 = asfloat(cbMain.Load3(min(cbMainBase + 480u, RAW_MAX_OFFSET)));
                float  specHistScale = cbMain480.z;
                float2 cbMain400 = asfloat(cbMain.Load2(min(cbMainBase + 400u, RAW_MAX_OFFSET)));
                float roughMod4 = select(isMat1Or2 & (cbMain400.x > 0.0f), mad(cbMain400.y, 1.0f - rough4, rough4), rough4);
                specHistFactor = mulp(specHistScale, roughMod4);

                float3 prevDiff = 0.0f;
                if (wSum > 0.0f)
                {
                    float invWSum = rcp_count(wSum);
                    float histSum = mad(reprojW.y, tapHist.y, mad(reprojW.x, tapHist.x, mad(reprojW.z, tapHist.z, reprojW.w * tapHist.w)));
                    float4 depthPen = mad(-0.5f * saturate(64.0f * relDz), motionFactor, 1.0f);
#if NATIVE_PLANTED == 1
                    // Planted: zero reprojection confidence -> history count 1 -> no temporal blend.
                    depthPen = 0.0f;
#endif
                    float penSum = mad(depthPen.y, reprojW.y, mad(depthPen.x, reprojW.x, mad(depthPen.z, reprojW.z, depthPen.w * reprojW.w)));
                    int histCount = (int)mad(histSum, invWSum, 0.5f) + 1;
                    reprojW *= invWSum;
                    float reprojConf = (penSum * invWSum) * accNormalConf;

                    // Load previous exposure, previous diffuse history, and half-res bilateral AO.
                    uint prevExpBase;
                    OPEN_RAW(prevExpBuf, table_word_at(t0Base, 1216u), prevExpBase);
                    prevExp = asfloat(prevExpBuf.Load(raw_off(prevExpBase, 0u)));

                    Texture2D<float4> prevDiffTex = ResourceDescriptorHeap[min(tab1_256.y, NULL_VIEW_SLOT)];
                    float4 gDiffR = prevDiffTex.GatherRed(s1, gatherUV);
                    float4 gDiffG = prevDiffTex.GatherGreen(s1, gatherUV);
                    float4 gDiffB = prevDiffTex.GatherBlue(s1, gatherUV);
                    prevDiff = mulp(prevExp, weighted_gather_rgb(reprojW, gDiffR, gDiffG, gDiffB));

                    float  useRoughDisocc = asfloat(cbMain.Load(min(cbMainBase + 220u, RAW_MAX_OFFSET))); // +208 .w

                    float conf = reprojConf;
                    if (((matFlags & 23u) != 3u) & (useRoughDisocc > 0.0f) & !roughBit7 & (matId3 != 5u))
                    {
                        float3 cbMain512 = asfloat(cbMain.Load3(min(cbMainBase + 512u, RAW_MAX_OFFSET)));
                        Texture2D<float4> halfDepthAoTex = ResourceDescriptorHeap[min(tab1_128.w, NULL_VIEW_SLOT)];
                        float4 gHalfZ = halfDepthAoTex.GatherGreen(s1, uv);
                        float2 halfF = fract_below_1(mad(cbMain512.xy, uv, -0.5f));
                        float2 halfOmf = 1.0f - halfF;
                        float invSafeZ2 = 1.0f / max(0.00100000005f, linearZ);

                        float4 halfPass = select(mulz(abs(gHalfZ - linearZ), invSafeZ2.xxxx) < 0.0500000007f, 1.0f, 0.0f);
                        float4 hw = halfPass * float4(
                            halfF.y * halfOmf.x,
                            halfF.x * halfF.y,
                            halfF.x * halfOmf.y,
                            halfOmf.x * halfOmf.y);

                        float halfAo = 1.0f;
                        if (any(hw > 0.0f))
                        {
                            float4 gHalfAo = halfDepthAoTex.GatherRed(s1, uv);
                            float aoSum = mad(gHalfAo.z, hw.z, mad(gHalfAo.w, hw.w, mad(gHalfAo.x, hw.x, mulp(gHalfAo.y, hw.y))));
                            halfAo = mulz(aoSum, 1.0f / ((hw.x + hw.y) + (hw.z + hw.w)));
                        }

                        // 0xfd0-0x109c.
                        float ao1 = saturate(halfAo);
                        float ao2 = ao1 * ao1;
                        float ao4 = ao2 * ao2;
                        float prevRough2 = mad(tapRough2.x, reprojW.x, mad(tapRough2.y, reprojW.y, mad(tapRough2.w, reprojW.w, tapRough2.z * reprojW.z)));
                        float2 cbMain176 = asfloat(cbMain.Load2(min(cbMainBase + 184u, RAW_MAX_OFFSET))); // +176 .zw
                        float invDenom = 1.0f / (cbMain176.x - cbMain176.y);
                        invDenom = select(isinf(invDenom), abs(invDenom), invDenom);
                        float roughRamp = saturate(mulp(invDenom, abs(rough3 - prevRough2) - cbMain176.y));
                        float roughMod = mad(cbMain512.z, rough3 - 1.0f, 1.0f);
                        conf = ((ao4 * reprojConf) * roughRamp) * roughMod;
#ifdef NATIVE_HISTORY
                        his_weighed = true;
                        his_tile = ao1;
                        his_pixel = roughRamp;
                        his_slope = roughMod;
#endif
                    }

#if NATIVE_PLANTED == 9
                    dbgProbe = float3(wSum, (float)histCount, 16.0f * conf * specHistFactor);
#endif
                    // 0x10f4-0x110c.
                    effHistCount = min((int)max(1.0f, specHistScale * ((16.0f * conf) * roughMod4)), histCount);
#ifdef NATIVE_HISTORY
                    his_found = true;
                    his_fresh = specHistFactor;
                    his_reproj = reprojConf;
                    his_before = (uint)histCount;
                    his_kept = (uint)effHistCount;
#endif
                }

                // 0x1114-0x11b0, with or without a history: perceptually compressed HDR temporal blend for
                // diffuse GI (a bright pixel without one still goes through the root and its square).
                int clampedHist = min(select(isMat1Or2, maxHistB, maxHistA), effHistCount);
                blendFactor = 1.0f - (1.0f / (float)clampedHist);
#if NATIVE_PLANTED == 2
                // Planted: drop the temporal blend (history lost) - must fail the differential.
                blendFactor = 0.0f;
#endif
                float3 prevComp = select(prevDiff > 1.0f, sqrt(prevDiff), prevDiff);
                float3 curComp  = select(curDiff  > 1.0f, sqrt(curDiff),  curDiff);
                float3 blended  = mad(prevComp - curComp, blendFactor, curComp);
                diffOut = select(blended > 1.0f, blended * blended, blended);
            }

            // 6. Store diffuse GI, signed linear depth, octahedral normal, and packed history metadata.
            float3 diffFinal = mulp(expCur.y, diffOut);
#if NATIVE_PLANTED == 9
            // Test-only probe (RT-WAVE-1 harness): why the history blend does or does not run.
            diffFinal = dbgProbe;
#endif
#if NATIVE_PLANTED == 1
            // Planted: a wrong diffuse result (halved) - must fail the differential.
            diffFinal *= 0.5f;
#elif NATIVE_PLANTED == 2
            // Planted: a wrong diffuse result (1.5x) - must fail the differential.
            diffFinal *= 1.5f;
#elif NATIVE_PLANTED == 3
            // RT-WAVE-1 planted: a drift of 0.4 % a frame, INSIDE the single-dispatch tolerance
            // (2^-7 = 0.78 %), that the history feeds back into every later frame: the one-dispatch
            // differential passes it; the history-feedback differential must fail it.
            diffFinal *= 1.004f;
#endif
            Texture2D<float4> giFlagsTex = ResourceDescriptorHeap[min(tab1_256.x, NULL_VIEW_SLOT)];
            uint giFlags = asuint(giFlagsTex.Load(int3(pix, 0)).y);
            bool hasSpec  = ((giFlags >> 2u) & 1u) != 0u;
            bool hasTrans = (giFlags & 8u) != 0u;

            if (packFlag != 0u)
            {
                RWTexture2D<float4> outDiffP = ResourceDescriptorHeap[min(tab1_640.w, NULL_VIEW_SLOT)];
                NSTORE(outDiffP, pix, asfloat(pack_rgb9e5(diffFinal)).xxxx);
            }
            else
            {
                RWTexture2D<float4> outDiffU = ResourceDescriptorHeap[min(tab1_640.z, NULL_VIEW_SLOT)];
                NSTORE(outDiffU, pix, float4(diffFinal, 0.0f));
            }

            RWTexture2D<float4> outLinearDepth = ResourceDescriptorHeap[min(tab1_512.x, NULL_VIEW_SLOT)];
            RWTexture2D<float4> outMeta        = ResourceDescriptorHeap[min(tab1_512.y, NULL_VIEW_SLOT)];
            RWTexture2D<float4> outNormalOct   = ResourceDescriptorHeap[min(tab1_512.z, NULL_VIEW_SLOT)];

            // (an integer select, as the translation has it: from a float one the driver makes a sign flip,
            // and a NaN depth then keeps another sign)
            NSTORE(outLinearDepth, pix, mulp(asfloat(select(hasSpec, 0xBF800000u, 0x3F800000u)), linearZ).xxxx);
            NSTORE(outNormalOct, pix, float4(encode_oct_unorm(N), 0.0f, 0.0f));

            uint rough2Packed = (uint)(0.428571463f * (float)roughBits3);
            uint metaWord = (surfaceClass << 6u) | (rough2Packed << 4u) | (uint)min(15, effHistCount);
            NSTORE(outMeta, pix, asfloat(metaWord).xxxx);

            // Lazily compute shared tonemap parameters and view-ray alignment only when needed.
            uint cbTonemapBase;
            OPEN_CBV(cbTonemap, table_word_at(t0Base, 3840u), cbTonemapBase);
            uint packSpecFlag = cbTonemap.Load(min(cbTonemapBase + 672u, RAW_MAX_OFFSET));

            float tonemapScale = 0.0f;
            float viewAlign = 0.0f;
            if (hasSpec | (hasTrans & (blendFactor > 0.0f)))
            {
                Texture2D<float4> expLutTex = ResourceDescriptorHeap[min(table_word_at(t0Base, 2560u), NULL_VIEW_SLOT)];
                tonemapScale = mulp(asfloat(cbTonemap.Load(min(cbTonemapBase + 144u, RAW_MAX_OFFSET))), expLutTex.Load(int3(0, 0, 0)).x);

                if (blendFactor > 0.0f)
                {
                    float3 pr0 = asfloat(cbMain.Load3(min(cbMainBase + 336u, RAW_MAX_OFFSET)));
                    float3 pr1 = asfloat(cbMain.Load3(min(cbMainBase + 352u, RAW_MAX_OFFSET)));
                    float3 pr2 = asfloat(cbMain.Load3(min(cbMainBase + 368u, RAW_MAX_OFFSET)));
                    float2 prevNdc = float2(mad(prevUV.x, 2.0f, -1.0f), mad(prevUV.y, -2.0f, 1.0f));
                    float3 prevRay = float3(
                        mad(pr0.x, prevNdc.x, mad(pr0.y, prevNdc.y, pr0.z)),
                        mad(pr1.x, prevNdc.x, mad(pr1.y, prevNdc.y, pr1.z)),
                        mad(pr2.x, prevNdc.x, mad(pr2.y, prevNdc.y, pr2.z)));
                    // 0x12d4-0x1418.
                    prevRay = mulp(negMaxPrevDepth, prevRay);
                    float3 prevDir = mulp(rsqrt(mad(prevRay.z, prevRay.z, mad(prevRay.x, prevRay.x, prevRay.y * prevRay.y))), prevRay);
                    float3 curDir = mulp(rsqrt(mad(pos.z, pos.z, mad(pos.y, pos.y, pos.x * pos.x))), float3(-pos.x, pos.y, pos.z));
                    float align = mad(-curDir.z, prevDir.z, mad(curDir.x, prevDir.x, -mulp(curDir.y, prevDir.y)));
                    viewAlign = saturate((align - 0.995000005f) * 200.000198f);
                }
            }

            // 7. Specular GI temporal accumulation.
            if (hasSpec)
            {
                Texture2D<float4> curSpecTex = ResourceDescriptorHeap[min(tab1_256.w, NULL_VIEW_SLOT)];
                float3 curSpec = mulp(expCur.x, curSpecTex.Load(int3(pix, 0)).xyz);
                float3 tmSpec  = mulz(tonemap_rcp(curSpec, tonemapScale), curSpec);

                if (blendFactor > 0.0f)
                {
                    Texture2D<float4> prevSpecTex = ResourceDescriptorHeap[min(tab1_128.y, NULL_VIEW_SLOT)];
                    float4 gSpecR = prevSpecTex.GatherRed(s1, gatherUV);
                    float4 gSpecG = prevSpecTex.GatherGreen(s1, gatherUV);
                    float4 gSpecB = prevSpecTex.GatherBlue(s1, gatherUV);
                    float3 prevSpec = mulp(prevExp, weighted_gather_rgb(reprojW, gSpecR, gSpecG, gSpecB));
                    float prevRcp = tonemap_rcp(prevSpec, tonemapScale);
                    tmSpec = mad(mad(prevSpec, prevRcp, -tmSpec), mulp(mulp(blendFactor, specHistFactor), viewAlign), tmSpec);
                }

                float3 specFinal = mulp(expCur.y, tonemap_inv(tmSpec, tonemapScale));

                if (packSpecFlag != 0u)
                {
                    RWTexture2D<float4> outSpec2P = ResourceDescriptorHeap[min(tab1_512.w, NULL_VIEW_SLOT)];
                    NSTORE(outSpec2P, pix, asfloat(pack_rgb9e5(specFinal)).xxxx);
                }
                else
                {
                    RWTexture2D<float4> outSpec2U = ResourceDescriptorHeap[min(tab1_768.y, NULL_VIEW_SLOT)];
                    NSTORE(outSpec2U, pix, float4(specFinal, 0.0f));
                }

                RWTexture2D<float4> outSpecAlways = ResourceDescriptorHeap[min(tab1_768.x, NULL_VIEW_SLOT)];
                NSTORE(outSpecAlways, pix, float4(specFinal, 0.0f));
            }

            // 8. Secondary specular / translucent GI temporal accumulation.
            float3 transFinal = 0.0f;
            if (hasTrans)
            {
                Texture2D<float4> curTransTex = ResourceDescriptorHeap[min(tab1_032.z, NULL_VIEW_SLOT)];
                float3 transVal = mulp(expCur.x, curTransTex.Load(int3(pix, 0)).xyz);

                if (blendFactor > 0.0f)
                {
                    Texture2D<float4> prevTransTex = ResourceDescriptorHeap[min(tab1_384.y, NULL_VIEW_SLOT)];
                    float4 gTR = prevTransTex.GatherRed(s1, gatherUV);
                    float4 gTG = prevTransTex.GatherGreen(s1, gatherUV);
                    float4 gTB = prevTransTex.GatherBlue(s1, gatherUV);
                    // 0x18a4-0x1a9c: the fresh value goes through the curve and back whether a history blends in or not.
                    float4 tw = select((gTG + gTR) + gTB > 0.0f, reprojW, 0.0f);
                    float3 prevTransRaw = mulz(weighted_gather_rgb(tw, gTR, gTG, gTB), 1.0f / ((tw.z + tw.w) + (tw.y + tw.x)));
                    float3 tmTrans = mulz(tonemap_rcp(transVal, tonemapScale), transVal);
                    if (any(prevTransRaw > 0.0f))
                    {
                        float3 prevTrans = mulp(prevExp, prevTransRaw);
                        float prevRcp = tonemap_rcp(prevTrans, tonemapScale);
                        tmTrans = mad(mad(prevTrans, prevRcp, -tmTrans), mulp(mulp(blendFactor, specHistFactor), viewAlign), tmTrans);
                    }
                    transVal = tonemap_inv(tmTrans, tonemapScale);
                }

                transFinal = mulp(expCur.y, transVal);
            }

            if (packSpecFlag != 0u)
            {
                RWTexture2D<float4> outSpecP = ResourceDescriptorHeap[min(tab1_640.x, NULL_VIEW_SLOT)];
                NSTORE(outSpecP, pix, select(hasTrans, asfloat(pack_rgb9e5(transFinal)).xxxx, 0.0f));
            }
            else
            {
                RWTexture2D<float4> outSpecU = ResourceDescriptorHeap[min(tab1_640.y, NULL_VIEW_SLOT)];
                NSTORE(outSpecU, pix, float4(transFinal, 0.0f));
            }

            // 9. Half-resolution 6-5-5 temporal accumulation (even pixels only).
            if (((pix.x | pix.y) & 1u) == 0u)
            {
                uint2 halfPix = pix >> 1u;
                Texture2D<float4> curHalfTex = ResourceDescriptorHeap[min(tab1_384.x, NULL_VIEW_SLOT)];
                uint cur16 = asuint(curHalfTex.Load(int3(halfPix, 0)).x);
                float3 c = float3(
                    saturate((float)(cur16 & 63u) * 0.0158730168f),
                    saturate((float)((cur16 >> 6u) & 31u) * 0.0322580636f),
                    saturate((float)((cur16 >> 11u) & 31u) * 0.0322580636f));

                if ((saturate(prevUV.x) == prevUV.x) & (saturate(prevUV.y) == prevUV.y))
                {
                    uint2 prevHalfPix = uint2(round(prevPixF * 0.5f));
                    Texture2D<float4> prevHalfTex = ResourceDescriptorHeap[min(tab1_256.z, NULL_VIEW_SLOT)];
                    uint prev16 = asuint(prevHalfTex.Load(int3(prevHalfPix, 0)).x);
                    float3 p = float3(
                        saturate((float)(prev16 & 63u) * 0.0158730168f),
                        saturate((float)((prev16 >> 6u) & 31u) * 0.0322580636f),
                        saturate((float)((prev16 >> 11u) & 31u) * 0.0322580636f));
                    c = mad(p - c, blendFactor, c);
                }

                uint p0 = (uint)(63.0f * saturate(c.x));
                uint p1 = (uint)(31.0f * saturate(c.y));
                uint p2 = (uint)(31.0f * saturate(c.z));
                uint packed16 = p0 | (p1 << 6u) | (p2 << 11u);

                RWTexture2D<float4> outHalfTex = ResourceDescriptorHeap[min(tab1_768.z, NULL_VIEW_SLOT)];
                NSTORE(outHalfTex, halfPix, asfloat(packed16).xxxx);
            }
        }
    }
    NFINISH(gi);
}