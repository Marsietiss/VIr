// PROGRAMS-1: the constant views of a native program, in two layouts.
//
// Without NATIVE_ROOT the program opens each view as a translation without LARP_ROOT_VIEWS does: its word in the
// table's list, then a raw view of the view heap. With NATIVE_ROOT it is written against the layout LARP_ROOT_VIEWS=1
// gives its translation: each constant view of a fixed place in a table is a root constant buffer of its own
// (b128.. in space1, `HostShader::direct_constants`), bound by the host for the translation and read here through the
// same register. crates/larp-gpu/src/native.rs (`Contract::direct`) runs that form only where the translation's own
// list names the same views at the same registers with at least as many bytes.
//
// `ROOT_VIEW(name, register)` at file scope, `OPEN_CBV` / `OPEN_RAW(name, word, base)` where the program opened it.
#ifdef NATIVE_ROOT
#define ROOT_VIEW(name, reg) \
    cbuffer name##_root : register(reg, space1) { uint4 name##_dw[4096]; } \
    struct name##_view \
    { \
        uint  Load(uint o)  { return name##_dw[o >> 4u][(o >> 2u) & 3u]; } \
        uint2 Load2(uint o) { return uint2(Load(o), Load(o + 4u)); } \
        uint3 Load3(uint o) { return uint3(Load(o), Load(o + 4u), Load(o + 8u)); } \
        uint4 Load4(uint o) { return uint4(Load(o), Load(o + 4u), Load(o + 8u), Load(o + 12u)); } \
    };
#define OPEN_CBV(name, word, base) name##_view name; base = 0u
#define OPEN_RAW(name, word, base) name##_view name; base = 0u
#else
#define ROOT_VIEW(name, reg)
#define OPEN_CBV(name, word, base) ByteAddressBuffer name = open_cbv_word(word, base)
#define OPEN_RAW(name, word, base) ByteAddressBuffer name = open_raw_word(word, base)
#endif
