// Same six constants/root descriptors as indirect::record_passes.
// The indirect record and its optional count are read only. Route ALL work to
// exactly one of two commands; never clamp a mesh dispatch.
// Admission on ACTUAL pages: a dispatch takes `x * group_pages` pages of the batch's
// counter `budget[batch_word & 0xffff]`, never more than `page_budget` in all (the
// arena's ring: no record is ever overwritten while the batch reads it). No group cap
// beyond the prepass table's own 4096 groups a draw.
// The batch's dispatches are admitted one after another (a UAV barrier between them):
// the first that does not fit closes the batch, so the refused ones are always the
// batch's last dispatches; the host runs them as the next batch (round 1, bit 16 of
// batch_word), in order. Only a round-1 refusal is drawn by the original program.
cbuffer Record : register(b0) {
    uint group_pages;
    uint page_budget;
    uint batch_word;
    uint args_offset;
    uint has_count;
    uint count_offset;
};
StructuredBuffer<uint> src_args : register(t0);
StructuredBuffer<uint> count_buf : register(t1);
RWStructuredBuffer<uint> dst_args : register(u0);
RWStructuredBuffer<uint> budget : register(u1);
// The prepass table's groups a draw (larp_shader::emit::PREPASS_GROUPS).
static const uint TABLE_GROUPS = 4096u;
[numthreads(64,1,1)]
void main(uint3 id : SV_DispatchThreadID) {
    if (id.x != 0) return;
    uint word = batch_word & 0xffffu;
    bool rescue = (batch_word >> 16) != 0u;
    uint3 original = uint3(0,0,0);
    bool active = true;
    if ((has_count & 1u) != 0) active = count_buf[count_offset / 4u] != 0;
    if (active) {
        uint at = args_offset / 4u;
        original = uint3(src_args[at], src_args[at+1], src_args[at+2]);
    }
    bool nonzero = all(original != 0);
    bool eligible = nonzero && original.y == 1u && original.z == 1u
        && original.x <= TABLE_GROUPS
        && group_pages > 0u && group_pages <= 64u
        && word >= 14u && word < 64u;
    bool fits = false;
    if (eligible && original.x * group_pages <= page_budget) {
        uint need = original.x * group_pages;
        uint cur;
        InterlockedAdd(budget[word], 0u, cur);
        if (cur <= page_budget - need) {
            InterlockedAdd(budget[word], need, cur);
            fits = true;
        }
    }
    if (nonzero && !fits && word >= 14u && word < 64u) {
        // Closed: no later dispatch of this batch is admitted.
        uint was;
        InterlockedMax(budget[word], 0xffffffffu, was);
    }
    uint3 fast = fits ? original : uint3(0,0,0);
    uint3 slow = fits ? uint3(0,0,0) : original;
    dst_args[0]=fast.x; dst_args[1]=fast.y; dst_args[2]=fast.z;
    dst_args[3]=slow.x; dst_args[4]=slow.y; dst_args[5]=slow.z;
    // Counters share the already-fenced list budget readback: admitted (both rounds),
    // fallback to the original program (round-1 refusals only), empty (round 0 only).
    uint was;
    if (nonzero) {
        if (fits) {
            InterlockedAdd(budget[10], 1, was);
        } else if (rescue) {
            InterlockedAdd(budget[11], 1, was);
        }
        InterlockedMax(budget[13], original.x, was);
    } else if (!rescue) {
        InterlockedAdd(budget[12], 1, was);
    }
}
