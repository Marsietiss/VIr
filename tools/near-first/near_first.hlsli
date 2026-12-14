// The title's reject budget, spent in the order of the distance (tools/near-first/build.py puts the calls in).
//
// The title's candidate bodies test a cut-out triangle's alpha only while the ray has budget: a reject spends 1 (a
// class-3 record all of it), and with the budget spent the next candidate is a hit without a test. The console's walk
// meets candidates roughly nearest first; the host's query in any order, so a far reject can make a near leaf solid.
// Here a candidate is a hit without a test only beyond the reject that spends the budget when the rejects are taken
// by their distance. That is the order-free form nearest to the title's, not its walk's own order: the console enters
// the nearer box first but takes a node's triangles before its boxes, and its tree is not the host's.
//
// Kept for a ray: its NF_KEPT nearest rejects in order (key: distance, instance, geometry, triangle; a triangle the host
// hands out twice counts once), the key that spends the budget, and the nearest reject beyond it or fallen off a full
// list. Where that one is nearer than the committed hit, the ray is cast again, its known rejects passed over:
//   - the spending key is known: every candidate beyond it is a hit;
//   - the list ran over: counting goes on behind its last reject. No reject is lost, whatever the budget.
// The body itself is the title's: its count goes in as 0 (budget left) or the budget (spent), and what it has added
// after it is the reject.

#ifndef NF_KEPT
#define NF_KEPT 8
#endif

static const uint4 NF_NONE = uint4(0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu);
static uint4 nf_kept[NF_KEPT];
static uint nf_n;       // rejects kept
static uint nf_left;    // rejects that spend what is left of the budget (0: spent as the ray starts)
static uint4 nf_spends; // the reject that spends it
static uint4 nf_beyond; // the nearest reject beyond nf_spends or fallen off the list
static uint4 nf_behind; // rejects up to this one are counted already (cast again)
static uint nf_cast;    // casts before this one
static bool nf_capped;  // the title's stop ended the query

#ifdef NF_COUNTS
// The test's: candidates tested and kept, rejected, taken untested; casts after the first.
RWByteAddressBuffer nf_counts : register(u252, space1);
void nf_count(uint at) { uint was; nf_counts.InterlockedAdd(4u * at, 1u, was); }
#else
#define nf_count(at)
#endif

bool nf_before(uint4 a, uint4 b)
{
    if (a.x != b.x) return a.x < b.x;
    if (a.y != b.y) return a.y < b.y;
    if (a.z != b.z) return a.z < b.z;
    return a.w < b.w;
}

uint4 nf_nearer(uint4 a, uint4 b)
{
    return nf_before(b, a) ? b : a;
}

// A candidate's key. (t is at least 0, so its bits are in its order; -0 is 0.)
uint4 nf_key(float t, uint instance, uint geometry, uint primitive)
{
    return uint4(asuint(t) & 0x7FFFFFFFu, instance, geometry, primitive);
}

void nf_begin(uint count, uint budget)
{
    nf_n = 0u;
    nf_left = budget - min(count, budget);
    nf_spends = NF_NONE;
    nf_beyond = NF_NONE;
    nf_behind = uint4(0u, 0u, 0u, 0u);
    nf_cast = 0u;
    nf_capped = false;
}

// Counted in an earlier cast.
bool nf_known(uint4 key)
{
    return nf_cast != 0u && !nf_before(nf_behind, key);
}

// The title's count for the body: the whole budget beyond the reject that spends it.
uint nf_spent(uint4 key, uint budget)
{
    return (nf_left == 0u || nf_before(nf_spends, key)) ? budget : 0u;
}

// `key` spends the budget: what was thought to, and the rejects kept behind it, are beyond it.
void nf_spend(uint4 key)
{
    nf_beyond = nf_nearer(nf_beyond, nf_spends);
    nf_spends = key;
    while (nf_n != 0u && !nf_before(nf_kept[nf_n - 1u], key))
    {
        nf_n -= 1u;
        nf_beyond = nf_nearer(nf_beyond, nf_kept[nf_n]);
    }
}

void nf_reject(uint4 key, uint spends, uint budget)
{
    nf_count(1u);
    if (all(key == nf_spends)) return;
    for (uint k = 0u; k < nf_n; k++)
    {
        if (all(key == nf_kept[k])) return;
    }
    if (spends >= budget)
    {
        nf_spend(key);
        return;
    }
    uint room = min((uint)NF_KEPT, nf_left);
    uint4 last = key;
    for (uint i = 0u; i < nf_n; i++)
    {
        if (nf_before(last, nf_kept[i]))
        {
            uint4 was = nf_kept[i];
            nf_kept[i] = last;
            last = was;
        }
    }
    if (nf_n < room)
    {
        nf_kept[nf_n] = last;
        nf_n += 1u;
    }
    else
    {
        nf_beyond = nf_nearer(nf_beyond, last);
    }
    if (nf_n == nf_left && nf_before(nf_kept[nf_n - 1u], nf_spends))
    {
        nf_beyond = nf_nearer(nf_beyond, nf_spends);
        nf_spends = nf_kept[nf_n - 1u];
    }
}

// After a cast: whether a reject lies before the hit that the budget may not have reached, and the next cast's start.
bool nf_again(uint status, float t)
{
    if (nf_capped || all(nf_beyond == NF_NONE)) return false;
    if (status == COMMITTED_TRIANGLE_HIT && nf_beyond.x >= asuint(t)) return false;
    if (nf_before(nf_spends, nf_beyond))
    {
        nf_behind = nf_spends;
    }
    else
    {
        nf_behind = nf_kept[nf_n - 1u];
        nf_left -= nf_n;
    }
    nf_n = 0u;
    nf_beyond = NF_NONE;
    nf_cast += 1u;
    nf_count(3u);
    return true;
}

// What the title's count holds after the query: a query that follows a miss goes on with it.
uint nf_used(uint budget)
{
    return any(nf_spends != NF_NONE) ? budget : budget - nf_left + nf_n;
}
