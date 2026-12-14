// The entries of `by_hash::GLASS`: data only, read by the code there (which says what
// an entry means, and what the switch `LARP_GLASS_HISTORY` is for).
//
// The title resolves the reflections on glass over time in one of two programs, both a
// thread for a pixel of the picture, both fed by one ray a pixel of half the picture's size
// and by the light the last frame's resolve left. Either blends this frame's one sample,
// as it came, into the history. All its colours here are luma and two chromas, already
// weighed down by their luma.
//
// 34992f2b65a789a5 (registers at 0x2220): v[10:12] this frame's light (luma in v10), a lone
// sample where s[2:3] has the lane, else the mean; v9, v7, v8 the mean of the 3 x 3 samples
// about the pixel and v13, v14, v15 their deviations; v20, v19, v18 the history; v5, v4
// where the pixel is and v17, v16 where its history was. It weighs the history 1 - 1/N, by
// the test of its luma's deviation from the mean, and never less than 0.25: a history more
// than two deviations off, which nine noisy samples often make of a good one, is cut, and
// up to three quarters of the pixel become one raw sample.
//
// 1069ceb574bc92ca (registers at 0x1550): v8, v0, v7 this frame's sample, where VCC has the
// lane; v17, v16, v11 the mean and v12, v13, v14 the deviations; v22, v21, v15 the history;
// v28 its way in hundredths of the picture. It clamps the history to the range about the
// mean and blends with a constant weight, s58.
//
// The replacements, in both programs: this frame's sample is held within the range about
// the mean the title holds the history in (its own width, the float at +0x88 of its
// constants; two deviations where the title does not clamp), so no lone bright sample
// enters whole. In the first, a still surface's history keeps a weight of at least 0.75
// (`careful`) or 0.96 (`strong`, a little under what the title gives 31 frames) where the test would cut it; what the test cuts is, as in
// the title, clamped to that range first, so a light that changed is not dragged along. The
// least weight falls to the title's 0.25 as the history's way grows to a fiftieth of the
// picture a frame. In the second, `careful` leaves the title's weight and `strong` takes its
// root. Nothing else differs; the same registers are read, and those written are written
// again before the code behind either stretch reads them (s[2:3], s[4:5], VCC stay).
{
const MERGED_CAREFUL: &[u32] = &[
    0xF420_01DE, // 2220 s_buffer_load_dword s7, s[60:63], 0x80 (N, the frames of a whole history)
    0xFA00_0080, // 2224
    0xF420_019E, // 2228 s_buffer_load_dword s6, s[60:63], 0xa0 (whether the title clamps)
    0xFA00_00A0, // 222c
    0xF420_025E, // 2230 s_buffer_load_dword s9, s[60:63], 0x88 (the width of its clamp, in deviations)
    0xFA00_0088, // 2234
    0x062A_1B0D, // 2238 v_add_f32 v21, v13, v13
    0x080C_1314, // 223c v_sub_f32 v6, v20, v9 (the history less the mean, luma)
    0x7E2A_5515, // 2240 v_rcp_f32 v21, v21
    0xD540_8115, // 2244 v_mad_legacy_f32 v21, -abs(v6), v21, 2.0 clamp (the deviation test as the title has it: 1 to two deviations, 0 from four)
    0x23D2_2B06, // 2248
    0xBF8C_C07F, // 224c s_waitcnt lgkmcnt(0)
    0x8307_9F07, // 2250 s_min_i32 s7, s7, 31
    0x8108_C107, // 2254 s_add_i32 s8, s7, -1
    0x8708_9F08, // 2258 s_and_b32 s8, s8, 31
    0x8F08_0881, // 225c s_lshl_b32 s8, 1, s8
    0x8307_0807, // 2260 s_min_i32 s7, s7, s8
    0xBF06_8006, // 2264 s_cmp_eq_u32 s6, 0
    0x8509_09F4, // 2268 s_cselect_b32 s9, 2.0, s9 (two deviations where the title does not clamp)
    0x7E0C_0A07, // 226c v_cvt_f32_i32 v6, s7
    0x7E0C_5706, // 2270 v_rcp_iflag_f32 v6, v6
    0x080C_0CF2, // 2274 v_sub_f32 v6, 1.0, v6
    0x0E0C_0D15, // 2278 v_mul_legacy_f32 v6, v21, v6 (the title's weight of the history)
    0x080A_0B11, // 227c v_sub_f32 v5, v17, v5
    0x0808_0910, // 2280 v_sub_f32 v4, v16, v4
    0x0E0A_0B05, // 2284 v_mul_legacy_f32 v5, v5, v5
    0x560A_0904, // 2288 v_fmac_f32 v5, v4, v4
    0x7E08_6705, // 228c v_sqrt_f32 v4, v5 (how far the history lies, of the picture)
    0xD540_8004, // 2290 v_mad_legacy_f32 v4, lit(50.0), -v4, 1.0 clamp (1 for a still surface, 0 from a fiftieth a frame)
    0x43CA_08FF, // 2294
    0x4248_0000, // 2298
    0x5A2E_08F0, // 229c v_fmaak_f32 v23, 0.5, v4, lit(0.25) (the least weight: the title's 0.25 moving, 0.75 still)
    0x3E80_0000, // 22a0
    0x200C_0D17, // 22a4 v_max_f32 v6, v23, v6
    0xD501_0006, // 22a8 v_cndmask_b32 v6, lit(0.98), v6, s[2:3] (the title's 0.98 for a pixel with no ray of its own this frame)
    0x000A_0CFF, // 22ac
    0x3F7A_E148, // 22b0
    0x0E1A_1A09, // 22b4 v_mul_legacy_f32 v13, s9, v13 (the range about the mean: luma)
    0x0E1C_1C09, // 22b8 v_mul_legacy_f32 v14, s9, v14
    0x0E1E_1E09, // 22bc v_mul_legacy_f32 v15, s9, v15
    0x060A_1F08, // 22c0 v_add_f32 v5, v8, v15
    0x0620_1D07, // 22c4 v_add_f32 v16, v7, v14
    0x062E_1B09, // 22c8 v_add_f32 v23, v9, v13
    0x0810_1F08, // 22cc v_sub_f32 v8, v8, v15
    0x080E_1D07, // 22d0 v_sub_f32 v7, v7, v14
    0x0812_1B09, // 22d4 v_sub_f32 v9, v9, v13
    0xD557_000F, // 22d8 v_med3_f32 v15, v18, v8, v5 (the history within the range)
    0x0416_1112, // 22dc
    0xD557_000E, // 22e0 v_med3_f32 v14, v19, v7, v16
    0x0442_0F13, // 22e4
    0xD557_000D, // 22e8 v_med3_f32 v13, v20, v9, v23
    0x045E_1314, // 22ec
    0x0E08_2B04, // 22f0 v_mul_legacy_f32 v4, v4, v21
    0x0608_08F3, // 22f4 v_add_f32 v4, -1.0, v4
    0x081E_1F12, // 22f8 v_sub_f32 v15, v18, v15
    0x081C_1D13, // 22fc v_sub_f32 v14, v19, v14
    0x081A_1B14, // 2300 v_sub_f32 v13, v20, v13
    0x5624_090F, // 2304 v_fmac_f32 v18, v15, v4 (as the title: whole where still and alike, else the clamped)
    0x5626_090E, // 2308 v_fmac_f32 v19, v14, v4
    0x5628_090D, // 230c v_fmac_f32 v20, v13, v4
    0xD557_0008, // 2310 v_med3_f32 v8, v12, v8, v5 (this frame's sample within the same range)
    0x0416_110C, // 2314
    0xD557_0007, // 2318 v_med3_f32 v7, v11, v7, v16
    0x0442_0F0B, // 231c
    0xD557_0009, // 2320 v_med3_f32 v9, v10, v9, v23
    0x045E_130A, // 2324
    0x081E_1112, // 2328 v_sub_f32 v15, v18, v8
    0x081C_0F13, // 232c v_sub_f32 v14, v19, v7
    0x081A_1314, // 2330 v_sub_f32 v13, v20, v9
    0x5610_0D0F, // 2334 v_fmac_f32 v8, v15, v6
    0x560E_0D0E, // 2338 v_fmac_f32 v7, v14, v6
    0x5612_0D0D, // 233c v_fmac_f32 v9, v13, v6
];
const STEADY_CAREFUL: &[u32] = &[
    0xBF06_8039, // 1550 s_cmp_eq_u32 s57, 0 (whether the title clamps)
    0xF420_0018, // 1554 s_buffer_load_dword s0, s[48:51], 0x88 (the width of its clamp)
    0xFA00_0088, // 1558
    0x100A_38F1, // 155c v_mul_f32 v5, -0.5, v28
    0x200A_0AF1, // 1560 v_max_f32 v5, -0.5, v5
    0x060A_0AF2, // 1564 v_add_f32 v5, 1.0, v5 (1 still, 0.5 from a hundredth of the picture a frame, as the title)
    0xBF8C_C07F, // 1568 s_waitcnt lgkmcnt(0)
    0x8500_00F4, // 156c s_cselect_b32 s0, 2.0, s0 (two deviations where the title does not clamp)
    0x0E2E_0A00, // 1570 v_mul_legacy_f32 v23, s0, v5
    0x0E18_1917, // 1574 v_mul_legacy_f32 v12, v23, v12
    0x0E1A_1B17, // 1578 v_mul_legacy_f32 v13, v23, v13
    0x0E1C_1D17, // 157c v_mul_legacy_f32 v14, v23, v14
    0x0626_1911, // 1580 v_add_f32 v19, v17, v12
    0x0624_1B10, // 1584 v_add_f32 v18, v16, v13
    0x060C_1D0B, // 1588 v_add_f32 v6, v11, v14
    0x0822_1911, // 158c v_sub_f32 v17, v17, v12
    0x0820_1B10, // 1590 v_sub_f32 v16, v16, v13
    0x0816_1D0B, // 1594 v_sub_f32 v11, v11, v14
    0xD557_0016, // 1598 v_med3_f32 v22, v22, v17, v19 (the history within the range, as the title)
    0x044E_2316, // 159c
    0xD557_0015, // 15a0 v_med3_f32 v21, v21, v16, v18
    0x044A_2115, // 15a4
    0xD557_000F, // 15a8 v_med3_f32 v15, v15, v11, v6
    0x041A_170F, // 15ac
    0xD557_0008, // 15b0 v_med3_f32 v8, v8, v17, v19 (this frame's sample within the same range)
    0x044E_2308, // 15b4
    0xD557_0000, // 15b8 v_med3_f32 v0, v0, v16, v18
    0x044A_2100, // 15bc
    0xD557_0007, // 15c0 v_med3_f32 v7, v7, v11, v6
    0x041A_1707, // 15c4
    0x7E18_023A, // 15c8 v_mov_b32 v12, s58 (the title's weight of the history)
    0x0218_18F2, // 15cc v_cndmask_b32 v12, 1.0, v12, vcc (the history alone for a pixel with no sample)
    0x080A_1116, // 15d0 v_sub_f32 v5, v22, v8
    0x080C_0115, // 15d4 v_sub_f32 v6, v21, v0
    0x081C_0F0F, // 15d8 v_sub_f32 v14, v15, v7
    0x5610_0B0C, // 15dc v_fmac_f32 v8, v12, v5
    0x5600_0D0C, // 15e0 v_fmac_f32 v0, v12, v6
    0x560E_1D0C, // 15e4 v_fmac_f32 v7, v12, v14
];
const MERGED_STRONG: &[u32] = &[
    0xF420_01DE, // 2220 s_buffer_load_dword s7, s[60:63], 0x80 (N, the frames of a whole history)
    0xFA00_0080, // 2224
    0xF420_019E, // 2228 s_buffer_load_dword s6, s[60:63], 0xa0 (whether the title clamps)
    0xFA00_00A0, // 222c
    0xF420_025E, // 2230 s_buffer_load_dword s9, s[60:63], 0x88 (the width of its clamp, in deviations)
    0xFA00_0088, // 2234
    0x062A_1B0D, // 2238 v_add_f32 v21, v13, v13
    0x080C_1314, // 223c v_sub_f32 v6, v20, v9 (the history less the mean, luma)
    0x7E2A_5515, // 2240 v_rcp_f32 v21, v21
    0xD540_8115, // 2244 v_mad_legacy_f32 v21, -abs(v6), v21, 2.0 clamp (the deviation test as the title has it: 1 to two deviations, 0 from four)
    0x23D2_2B06, // 2248
    0xBF8C_C07F, // 224c s_waitcnt lgkmcnt(0)
    0x8307_9F07, // 2250 s_min_i32 s7, s7, 31
    0x8108_C107, // 2254 s_add_i32 s8, s7, -1
    0x8708_9F08, // 2258 s_and_b32 s8, s8, 31
    0x8F08_0881, // 225c s_lshl_b32 s8, 1, s8
    0x8307_0807, // 2260 s_min_i32 s7, s7, s8
    0xBF06_8006, // 2264 s_cmp_eq_u32 s6, 0
    0x8509_09F4, // 2268 s_cselect_b32 s9, 2.0, s9 (two deviations where the title does not clamp)
    0x7E0C_0A07, // 226c v_cvt_f32_i32 v6, s7
    0x7E0C_5706, // 2270 v_rcp_iflag_f32 v6, v6
    0x080C_0CF2, // 2274 v_sub_f32 v6, 1.0, v6
    0x0E0C_0D15, // 2278 v_mul_legacy_f32 v6, v21, v6 (the title's weight of the history)
    0x080A_0B11, // 227c v_sub_f32 v5, v17, v5
    0x0808_0910, // 2280 v_sub_f32 v4, v16, v4
    0x0E0A_0B05, // 2284 v_mul_legacy_f32 v5, v5, v5
    0x560A_0904, // 2288 v_fmac_f32 v5, v4, v4
    0x7E08_6705, // 228c v_sqrt_f32 v4, v5 (how far the history lies, of the picture)
    0xD540_8004, // 2290 v_mad_legacy_f32 v4, lit(50.0), -v4, 1.0 clamp (1 for a still surface, 0 from a fiftieth a frame)
    0x43CA_08FF, // 2294
    0x4248_0000, // 2298
    0xBE88_03FF, // 229c s_mov_b32 s8, lit(0.71)
    0x3F35_C28F, // 22a0
    0x5A2E_0808, // 22a4 v_fmaak_f32 v23, s8, v4, lit(0.25) (the least weight: the title's 0.25 moving, 0.96 still)
    0x3E80_0000, // 22a8
    0x200C_0D17, // 22ac v_max_f32 v6, v23, v6
    0xD501_0006, // 22b0 v_cndmask_b32 v6, lit(0.98), v6, s[2:3] (the title's 0.98 for a pixel with no ray of its own this frame)
    0x000A_0CFF, // 22b4
    0x3F7A_E148, // 22b8
    0x0E1A_1A09, // 22bc v_mul_legacy_f32 v13, s9, v13 (the range about the mean: luma)
    0x0E1C_1C09, // 22c0 v_mul_legacy_f32 v14, s9, v14
    0x0E1E_1E09, // 22c4 v_mul_legacy_f32 v15, s9, v15
    0x060A_1F08, // 22c8 v_add_f32 v5, v8, v15
    0x0620_1D07, // 22cc v_add_f32 v16, v7, v14
    0x062E_1B09, // 22d0 v_add_f32 v23, v9, v13
    0x0810_1F08, // 22d4 v_sub_f32 v8, v8, v15
    0x080E_1D07, // 22d8 v_sub_f32 v7, v7, v14
    0x0812_1B09, // 22dc v_sub_f32 v9, v9, v13
    0xD557_000F, // 22e0 v_med3_f32 v15, v18, v8, v5 (the history within the range)
    0x0416_1112, // 22e4
    0xD557_000E, // 22e8 v_med3_f32 v14, v19, v7, v16
    0x0442_0F13, // 22ec
    0xD557_000D, // 22f0 v_med3_f32 v13, v20, v9, v23
    0x045E_1314, // 22f4
    0x0E08_2B04, // 22f8 v_mul_legacy_f32 v4, v4, v21
    0x0608_08F3, // 22fc v_add_f32 v4, -1.0, v4
    0x081E_1F12, // 2300 v_sub_f32 v15, v18, v15
    0x081C_1D13, // 2304 v_sub_f32 v14, v19, v14
    0x081A_1B14, // 2308 v_sub_f32 v13, v20, v13
    0x5624_090F, // 230c v_fmac_f32 v18, v15, v4 (as the title: whole where still and alike, else the clamped)
    0x5626_090E, // 2310 v_fmac_f32 v19, v14, v4
    0x5628_090D, // 2314 v_fmac_f32 v20, v13, v4
    0xD557_0008, // 2318 v_med3_f32 v8, v12, v8, v5 (this frame's sample within the same range)
    0x0416_110C, // 231c
    0xD557_0007, // 2320 v_med3_f32 v7, v11, v7, v16
    0x0442_0F0B, // 2324
    0xD557_0009, // 2328 v_med3_f32 v9, v10, v9, v23
    0x045E_130A, // 232c
    0x081E_1112, // 2330 v_sub_f32 v15, v18, v8
    0x081C_0F13, // 2334 v_sub_f32 v14, v19, v7
    0x081A_1314, // 2338 v_sub_f32 v13, v20, v9
    0x5610_0D0F, // 233c v_fmac_f32 v8, v15, v6
    0x560E_0D0E, // 2340 v_fmac_f32 v7, v14, v6
    0x5612_0D0D, // 2344 v_fmac_f32 v9, v13, v6
];
const STEADY_STRONG: &[u32] = &[
    0xBF06_8039, // 1550 s_cmp_eq_u32 s57, 0 (whether the title clamps)
    0xF420_0018, // 1554 s_buffer_load_dword s0, s[48:51], 0x88 (the width of its clamp)
    0xFA00_0088, // 1558
    0x100A_38F1, // 155c v_mul_f32 v5, -0.5, v28
    0x200A_0AF1, // 1560 v_max_f32 v5, -0.5, v5
    0x060A_0AF2, // 1564 v_add_f32 v5, 1.0, v5 (1 still, 0.5 from a hundredth of the picture a frame, as the title)
    0xBF8C_C07F, // 1568 s_waitcnt lgkmcnt(0)
    0x8500_00F4, // 156c s_cselect_b32 s0, 2.0, s0 (two deviations where the title does not clamp)
    0x0E2E_0A00, // 1570 v_mul_legacy_f32 v23, s0, v5
    0x0E18_1917, // 1574 v_mul_legacy_f32 v12, v23, v12
    0x0E1A_1B17, // 1578 v_mul_legacy_f32 v13, v23, v13
    0x0E1C_1D17, // 157c v_mul_legacy_f32 v14, v23, v14
    0x0626_1911, // 1580 v_add_f32 v19, v17, v12
    0x0624_1B10, // 1584 v_add_f32 v18, v16, v13
    0x060C_1D0B, // 1588 v_add_f32 v6, v11, v14
    0x0822_1911, // 158c v_sub_f32 v17, v17, v12
    0x0820_1B10, // 1590 v_sub_f32 v16, v16, v13
    0x0816_1D0B, // 1594 v_sub_f32 v11, v11, v14
    0xD557_0016, // 1598 v_med3_f32 v22, v22, v17, v19 (the history within the range, as the title)
    0x044E_2316, // 159c
    0xD557_0015, // 15a0 v_med3_f32 v21, v21, v16, v18
    0x044A_2115, // 15a4
    0xD557_000F, // 15a8 v_med3_f32 v15, v15, v11, v6
    0x041A_170F, // 15ac
    0xD557_0008, // 15b0 v_med3_f32 v8, v8, v17, v19 (this frame's sample within the same range)
    0x044E_2308, // 15b4
    0xD557_0000, // 15b8 v_med3_f32 v0, v0, v16, v18
    0x044A_2100, // 15bc
    0xD557_0007, // 15c0 v_med3_f32 v7, v7, v11, v6
    0x041A_1707, // 15c4
    0x7E18_663A, // 15c8 v_sqrt_f32 v12, s58 (the root of the title's weight of the history: about half as much of the new sample)
    0x0218_18F2, // 15cc v_cndmask_b32 v12, 1.0, v12, vcc (the history alone for a pixel with no sample)
    0x080A_1116, // 15d0 v_sub_f32 v5, v22, v8
    0x080C_0115, // 15d4 v_sub_f32 v6, v21, v0
    0x081C_0F0F, // 15d8 v_sub_f32 v14, v15, v7
    0x5610_0B0C, // 15dc v_fmac_f32 v8, v12, v5
    0x5600_0D0C, // 15e0 v_fmac_f32 v0, v12, v6
    0x560E_1D0C, // 15e4 v_fmac_f32 v7, v12, v14
];
[
    &[
        // 34992f2b65a789a5
        Code { len: 9728, fnv: 0x4a91_3b36_d8c4_f41d, from: 0x2220, to: 0x2350, every_host: true, words: MERGED_CAREFUL },
        // 1069ceb574bc92ca
        Code { len: 6016, fnv: 0x5457_de77_af45_e6a7, from: 0x1550, to: 0x15e8, every_host: true, words: STEADY_CAREFUL },
    ],
    &[
        // 34992f2b65a789a5
        Code { len: 9728, fnv: 0x4a91_3b36_d8c4_f41d, from: 0x2220, to: 0x2350, every_host: true, words: MERGED_STRONG },
        // 1069ceb574bc92ca
        Code { len: 6016, fnv: 0x5457_de77_af45_e6a7, from: 0x1550, to: 0x15e8, every_host: true, words: STEADY_STRONG },
    ],
]
}
