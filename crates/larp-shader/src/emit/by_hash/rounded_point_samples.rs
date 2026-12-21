// The entries of by_hash::ROUNDED_POINT_SAMPLES (VODKA 599d6c41, from larp-more-better #4426,
// GPL-3.0-or-later).
&[
    // cascadeshadows_processing:CS_MinMaxGenerateMipMaps, the sun shadow's min/max pyramid.
    // Levels 4 to 7 point-sample the level before at the corners of each 2x2 block, at
    // u = n * (1 / w), through a sampler with its truncation bit clear. The console rounds there
    // and reads texel n; NVIDIA reads n - 1 for most n when w is no power of two. Those levels
    // then lie one texel off, and the tile classifier (9991e29f) calls lit tiles shadowed.
    0x52a8_6f2c_41d1_882b,
]
