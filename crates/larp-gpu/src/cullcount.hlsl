// LARP_MESH_PREPASS_CULL=count: how many triangles of a prepassed mesh draw could never reach a
// sample (`cullcount.rs`). One thread group for each mesh group, over the record its compute form
// wrote. Counts only: nothing here changes what is drawn. In doubt a triangle survives.
//
// Defines: TABLE_AT, GROUPS, RECORDS_AT, PAGE (bytes) of the prepass buffer; LIVE_AT, TRIS_AT
// (bytes, a dword a draw slot) of the counts; FINISH (the pass after a draw's groups); tests:
// EACH_AT (bytes: each triangle's class as well), PLANT (the facing test turned round).

ByteAddressBuffer records : register(t0);
RWByteAddressBuffer counts : register(u0);

cbuffer Params : register(b0) {
    uint slot;          // the draw's table in the prepass buffer, and its dwords at LIVE_AT, TRIS_AT
    uint vertex_dwords;
    uint position_at;   // dword of SV_Position in a vertex
    uint clip_at;       // dword of SV_ClipDistance's one value in a vertex, ~0: none
    uint prim_base;
    uint prim_dwords;
    uint max_vertices;
    uint max_primitives;
    uint cell;          // byte of the program's counters
    uint flags;         // CULL_FRONT, CULL_BACK, FRONT_CCW, DEPTH_CLIP, EXAMINED
    uint samples;       // 1, 2, 4 or 8, at the standard places
    uint unused;
    float4 view;        // viewport: left, top, width, height
    int4 scissor;       // left, top, right, bottom
};

static const uint CULL_FRONT = 1, CULL_BACK = 2, FRONT_CCW = 4, DEPTH_CLIP = 8, EXAMINED = 16;

// The classes (a triangle is in the first that fits) and the other counters of a cell, in dwords.
static const uint WRITTEN = 0, DROPPED = 1, HOLE = 2, BACKFACE = 3, OFFSCREEN = 4, ZERO_AREA = 5, NO_SAMPLE = 6,
    SURVIVES = 7, BEHIND = 8, UNEXAMINED = 9, GROUPS_RUN = 10, GROUPS_EMPTY = 11, GROUPS_DEAD = 12, DRAWS = 13,
    DRAWS_EMPTY = 14, DRAWS_DEAD = 15, TWO_SIDED_BACK = 16, GROUPS_PAST = 17;

#ifdef FINISH

[numthreads(1, 1, 1)]
void main() {
    uint tris, live;
    counts.InterlockedExchange(TRIS_AT + slot * 4, 0, tris);
    counts.InterlockedExchange(LIVE_AT + slot * 4, 0, live);
    uint was;
    counts.InterlockedAdd(cell + DRAWS * 4, 1, was);
    if (tris == 0) counts.InterlockedAdd(cell + DRAWS_EMPTY * 4, 1, was);
    else if (live == 0) counts.InterlockedAdd(cell + DRAWS_DEAD * 4, 1, was);
}

#else

groupshared uint tally[18];

// D3D's standard places, in 1/16 pixel from a pixel's centre.
static const int2 PLACES[15] = {
    int2(0, 0),
    int2(4, 4), int2(-4, -4),
    int2(-2, -6), int2(6, -2), int2(-6, 2), int2(2, 6),
    int2(1, -3), int2(-1, 3), int2(5, 1), int2(-3, -5), int2(-5, 5), int2(-7, -1), int2(3, 7), int2(7, -7)
};

bool not_finite(uint4 v) { return any((v & 0x7F800000) == 0x7F800000); }

int edge(int2 from, int2 to, int2 at) { return (to.x - from.x) * (at.y - from.y) - (to.y - from.y) * (at.x - from.x); }

// How far an edge function can move when every corner moves one step (1/256 pixel) each way: the
// card's own rounding to its grid may differ from ours by less than that.
int slack(int2 from, int2 to, int2 at) {
    int2 d = abs(to - from), p = abs(at - from);
    return d.x + d.y + 2 * (p.x + p.y) + 4;
}

uint classify(uint start, uint index, uint vertices) {
    uint packed = records.Load(start + (prim_base + index * prim_dwords) * 4);
    uint3 i = uint3(packed & 255, packed >> 8 & 255, packed >> 16 & 255);
    // A primitive the program culled is written with three equal corners.
    if (i.x == i.y || i.y == i.z || i.x == i.z || any(i >= vertices)) return DROPPED;
    uint3 at = start + (4 + i * vertex_dwords) * 4;
    if (clip_at != ~0u) {
        float3 d = float3(asfloat(records.Load(at.x + clip_at * 4)), asfloat(records.Load(at.y + clip_at * 4)), asfloat(records.Load(at.z + clip_at * 4)));
        if (all(d < 0)) return HOLE;
    }
    uint4 ab = records.Load4(at.x + position_at * 4), bb = records.Load4(at.y + position_at * 4), cb = records.Load4(at.z + position_at * 4);
    if (not_finite(ab) || not_finite(bb) || not_finite(cb)) return BEHIND;
    precise float4 a = asfloat(ab), b = asfloat(bb), c = asfloat(cb);
    if (!(a.w > 0 && b.w > 0 && c.w > 0)) return BEHIND;
    if (!(flags & EXAMINED)) return UNEXAMINED;

    // In 1/256 pixel, y down.
    precise float2 p = (view.xy + float2(a.x / a.w * 0.5 + 0.5, 0.5 - a.y / a.w * 0.5) * view.zw) * 256;
    precise float2 q = (view.xy + float2(b.x / b.w * 0.5 + 0.5, 0.5 - b.y / b.w * 0.5) * view.zw) * 256;
    precise float2 r = (view.xy + float2(c.x / c.w * 0.5 + 0.5, 0.5 - c.y / c.w * 0.5) * view.zw) * 256;
    float2 top = max(abs(p), max(abs(q), abs(r)));
    float far = max(top.x, top.y);
    if (!(far < 1e12)) return BEHIND;

    // Facing: the area's sign, where it stands whatever the card's rounding of the corners.
    precise float2 u = q - p, v = r - p;
    precise float area = u.x * v.y - u.y * v.x;
    precise float one = 1 + far * 2e-6;
    precise float doubt = 2 * one * (abs(u.x) + abs(u.y) + abs(v.x) + abs(v.y)) + 4 * one * one + 1e-6 * (abs(u.x * v.y) + abs(u.y * v.x));
    if (abs(area) > doubt) {
        bool front = (area > 0) != ((flags & FRONT_CCW) != 0);
#ifdef PLANT
        front = !front;
#endif
        if (flags & (front ? CULL_FRONT : CULL_BACK)) return BACKFACE;
        if (!front && !(flags & (CULL_FRONT | CULL_BACK))) {
            uint was;
            InterlockedAdd(tally[TWO_SIDED_BACK], 1, was);
        }
    }

    // Past one plane of the view with all three corners, or beside the scissor by a pixel.
    float3 w = float3(a.w, b.w, c.w), x = float3(a.x, b.x, c.x), y = float3(a.y, b.y, c.y), z = float3(a.z, b.z, c.z);
    if (all(x < -w) || all(x > w) || all(y < -w) || all(y > w)) return OFFSCREEN;
    if ((flags & DEPTH_CLIP) && (all(z < 0) || all(z > w))) return OFFSCREEN;
    float2 least = min(p, min(q, r)), most = max(p, max(q, r));
    if (any(most < (float2(scissor.xy) - 1) * 256) || any(least > (float2(scissor.zw) + 1) * 256)) return OFFSCREEN;

    if (all(ab == bb) || all(bb == cb) || all(ab == cb)) return ZERO_AREA;

    // Samples: every one a triangle moved by the card's rounding could hold is looked at, up to
    // 256 pixels.
    if (far > 8192.0 * 256) return UNEXAMINED;
    int2 ip = int2(round(p)), iq = int2(round(q)), ir = int2(round(r));
    int2 low = (min(ip, min(iq, ir)) - 2) >> 8, high = (max(ip, max(iq, ir)) + 2) >> 8;
    int2 size = high - low + 1;
    if (size.x > 256 || size.y > 256 || size.x * size.y > 256) return UNEXAMINED;
    int whole = edge(ip, iq, ir);
    int turn = slack(ip, iq, ir);
    // (which way round it may be)
    bool right = whole > -turn, left = whole < turn;
    uint first = samples - 1; // 1: 0, 2: 1, 4: 3, 8: 7
    for (int py = low.y; py <= high.y; py++) {
        for (int px = low.x; px <= high.x; px++) {
            for (uint s = 0; s < samples; s++) {
                int2 at256 = int2(px, py) * 256 + 128 + PLACES[first + s] * 16;
                int3 e = int3(edge(ip, iq, at256), edge(iq, ir, at256), edge(ir, ip, at256));
                int3 t = int3(slack(ip, iq, at256), slack(iq, ir, at256), slack(ir, ip, at256));
                if ((right && all(e >= -t)) || (left && all(e <= t))) return SURVIVES;
            }
        }
    }
    return whole == 0 ? ZERO_AREA : NO_SAMPLE;
}

[numthreads(128, 1, 1)]
void main(uint3 id : SV_GroupID, uint lane : SV_GroupIndex) {
    uint was;
    if (lane < 18) tally[lane] = 0;
    GroupMemoryBarrierWithGroupSync();
    uint vertices = 0, primitives = 0, start = 0;
    if (id.x < GROUPS) {
        uint record = records.Load(TABLE_AT + (slot * GROUPS + id.x) * 4);
        start = RECORDS_AT + record * PAGE;
        vertices = min(records.Load(start), max_vertices);
        primitives = min(records.Load(start + 4), max_primitives);
    }
    for (uint k = lane; k < primitives; k += 128) {
        uint c = classify(start, k, vertices);
        InterlockedAdd(tally[c], 1, was);
        if (c != DROPPED) InterlockedAdd(tally[WRITTEN], 1, was);
#ifdef EACH_AT
        counts.Store(EACH_AT + (id.x * 128 + k) * 4, c);
#endif
    }
    GroupMemoryBarrierWithGroupSync();
    if (lane == 0) {
        uint live = tally[SURVIVES] + tally[BEHIND] + tally[UNEXAMINED];
        tally[GROUPS_RUN] = 1;
        tally[GROUPS_PAST] = id.x < GROUPS ? 0 : 1;
        tally[GROUPS_EMPTY] = id.x < GROUPS && tally[WRITTEN] == 0 ? 1 : 0;
        tally[GROUPS_DEAD] = tally[WRITTEN] != 0 && live == 0 ? 1 : 0;
        for (uint n = 0; n < 18; n++) {
            if (tally[n] != 0) counts.InterlockedAdd(cell + n * 4, tally[n], was);
        }
        if (tally[WRITTEN] != 0) counts.InterlockedAdd(TRIS_AT + slot * 4, tally[WRITTEN], was);
        // (a group past the table was not looked at: its draw is not called dead)
        if (live != 0 || id.x >= GROUPS) counts.InterlockedAdd(LIVE_AT + slot * 4, max(live, 1), was);
    }
}

#endif
