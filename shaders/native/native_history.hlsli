// RT-CYCLE: the `history` variant of the probe resolve's port (crates/larp-gpu/src/native.rs, value
// `history`; NATIVE_HISTORY). In place of native_check.hlsli. The layer runs the TRANSLATION first and the
// title keeps its result; this variant then computes the same pixels again, stores no texel, and counts how
// many frames of history each pixel keeps and which term took the rest.
//
// The scratch (user-data dword NATIVE_CHECK_DWORD: heap slot in bits 0-20, number in bits 21-31):
// the 64-byte record of native_check.hlsli has [0] number + 1 and [1] groups; at HISTORY_AT, 1024 bytes a
// number, 64 dwords for each of the regions below (native.rs `HistoryRegion` reads them):
//   [0] pixels with a surface   [1] of these, with a history   [2] of these, weighed by the three terms
//   sums of 256ths over [2]: [3] tile confidence  [4] its fourth power  [5] pixel term  [6] slope
//   sums of 256ths over [1]: [7] responsiveness (and scale)  [8] reprojection
//   sums of frames: [9] the count before, over [1]  [17] kept, over [0]  [18] kept were the three terms 1
//        and the count full, over [1]
//   [10..16] pixels of [1] by what cut them most: tile, pixel term, slope, responsiveness, reprojection,
//        the count (a history still growing), nothing (15 of 16 frames or more)
//   [24..31] tile confidence of [2], in eighths   [32..47] frames kept of [0], 1 to 16   [48..63] those of [18]

#define HISTORY_AT 65536u
#define HISTORY_REGIONS 4u

// The whole picture, and three places of the test scene (fractions of it: left, top, right, bottom).
static const float4 HISTORY_BOX[HISTORY_REGIONS] = {
    float4(0.0f, 0.0f, 1.0f, 1.0f),
    float4(0.43f, 0.0f, 0.555f, 0.17f),
    float4(0.515f, 0.145f, 0.545f, 0.19f),
    float4(0.62f, 0.26f, 0.70f, 0.36f)
};

static bool   his_surface = false;
static bool   his_found = false;
static bool   his_weighed = false;
static float2 his_uv = 0.0f;
static float  his_tile = 1.0f;
static float  his_pixel = 1.0f;
static float  his_slope = 1.0f;
static float  his_fresh = 1.0f;
static float  his_reproj = 1.0f;
static uint   his_before = 0u;
static uint   his_kept = 1u;

void his_add(RWByteAddressBuffer r, uint at, uint v)
{
    uint s = WaveActiveSum(v), o;
    if (s != 0u && WaveIsFirstLane())
        r.InterlockedAdd(at, s, o);
}

uint his_256ths(bool counts, float v) { return select(counts, (uint)(256.0f * saturate(v) + 0.5f), 0u); }

void history_finish(uint group_index)
{
    uint w = ud[uint(NATIVE_CHECK_DWORD) >> 2u][uint(NATIVE_CHECK_DWORD) & 3u];
    RWByteAddressBuffer r = ResourceDescriptorHeap[min(w & 0x1fffffu, NULL_SLOT)];
    uint number = w >> 21u;
    uint record = (number & 1023u) * 64u;
    uint o;
    if (WaveIsFirstLane())
        r.Store(record, number + 1u);
    if (group_index == 0u)
        r.InterlockedAdd(record + 4u, 1u, o);

    float tile2 = his_tile * his_tile;
    float tile4 = tile2 * tile2;
    float rest = his_fresh * his_reproj;
    uint without = (uint)clamp(16.0f * rest, 1.0f, 16.0f);
    // What cut the history most: the smallest term, the count where it is what the title's min() took.
    float term[5] = { tile4, his_pixel, his_slope, his_fresh, his_reproj };
    uint cut = 0u;
    [unroll] for (uint t = 1u; t < 5u; t++) cut = select(term[t] < term[cut], t, cut);
    float product = tile4 * his_pixel * his_slope * rest;
    if ((float)his_before < 16.0f * product) cut = 5u;
    if (his_kept >= 15u) cut = 6u;

    [unroll] for (uint k = 0u; k < HISTORY_REGIONS; k++)
    {
        bool here = his_surface && all(his_uv >= HISTORY_BOX[k].xy) && all(his_uv < HISTORY_BOX[k].zw);
        if (!WaveActiveAnyTrue(here))
            continue;
        uint at = HISTORY_AT + (number & 1023u) * 1024u + k * 256u;
        bool found = here && his_found;
        bool weighed = found && his_weighed;
        his_add(r, at, here ? 1u : 0u);
        his_add(r, at + 4u, found ? 1u : 0u);
        his_add(r, at + 8u, weighed ? 1u : 0u);
        his_add(r, at + 12u, his_256ths(weighed, his_tile));
        his_add(r, at + 16u, his_256ths(weighed, tile4));
        his_add(r, at + 20u, his_256ths(weighed, his_pixel));
        his_add(r, at + 24u, his_256ths(weighed, his_slope));
        his_add(r, at + 28u, his_256ths(found, his_fresh));
        his_add(r, at + 32u, his_256ths(found, his_reproj));
        his_add(r, at + 36u, found ? his_before : 0u);
        his_add(r, at + 68u, here ? his_kept : 0u);
        his_add(r, at + 72u, found ? without : 0u);
        [unroll] for (uint c = 0u; c < 7u; c++)
            his_add(r, at + 40u + 4u * c, (found && cut == c) ? 1u : 0u);
        uint eighth = min((uint)(8.0f * his_tile), 7u);
        [unroll] for (uint e = 0u; e < 8u; e++)
            his_add(r, at + 96u + 4u * e, (weighed && eighth == e) ? 1u : 0u);
        [unroll] for (uint f = 0u; f < 16u; f++)
        {
            his_add(r, at + 128u + 4u * f, (here && clamp(his_kept, 1u, 16u) == f + 1u) ? 1u : 0u);
            his_add(r, at + 192u + 4u * f, (found && without == f + 1u) ? 1u : 0u);
        }
    }
}

#define NSTORE(T, P, V)
#define NFINISH(GI) history_finish(GI)
