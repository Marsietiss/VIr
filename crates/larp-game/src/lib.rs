//! Everything specific to the title: its container formats, build
//! identities, and the hooks we place in its code (located by per-build
//! offsets or byte-pattern signatures).

pub mod hooks;
pub mod mips;
pub mod prompts;
pub mod settings;
pub mod sgd5;
pub mod subrender;

/// A single machine-code patch within a known build image.
#[derive(Debug, Clone, Copy)]
pub struct CodePatch {
    pub name: &'static str,
    pub rva: usize,
    pub expect: &'static [u8],
    pub write: &'static [u8],
}

/// A specific build of the title executable we know how to run.
#[derive(Debug, Clone, Copy)]
pub struct KnownBuild {
    /// Our own label, e.g. "1.0.0 retail".
    pub label: &'static str,
    /// BLAKE3 of the original executable, hex.
    pub blake3: &'static str,
    /// Checked offsets for the button prompt hook.
    pub key_prompts: prompts::HookOffsets,
    /// Title spatial denoisers for RT reflections & shadows replaced by DLSS Ray Reconstruction.
    pub denoiser_filters: &'static [CodePatch],
    /// Temporal history for RT reflections & GI (kept for RR unless `LARP_TITLE_DENOISERS=0`).
    pub denoiser_histories: &'static [CodePatch],
    /// `LARP_REFLECTION_QUALITY` (GLASS-RAYS-1 part B): the title's reflections made for Ray Reconstruction,
    /// their filters and history off, the opaque ones traced at the full size and without the screen's pixels.
    /// From Darner's `rr_patches` (GPL-3.0, (c) its authors, github.com/tyr0nsur/Darner c179e25), less the
    /// shadows' two, which [`Self::denoiser_filters`] has. Some are also in the lists above: a site whose
    /// bytes already are `write` counts as done.
    pub reflection_route: &'static [CodePatch],
}

/// The ray grid of a preset of the reflections: every second pixel (x, y, and the glass's), and every one.
const HALF_GRID: &[u8] = &[1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0];
const FULL_GRID: &[u8] = &[0; 12];

/// Builds we support.
pub const KNOWN_BUILDS: &[KnownBuild] = &[KnownBuild {
    label: "Xbox Series master",
    blake3: "b99f876b74d4a77f03af5f878223b27bd647b5c35a79d5decd9f716504239e93",
    key_prompts: prompts::HookOffsets {
        movie_address_builder: prompts::PointerOffset(0x62f_3388),
        string_assign: prompts::CodeOffset(0xeb_ba60),
        class_lookup: prompts::CodeOffset(0x58f_2b90),
        // push rsi; push rdi; push rbx; sub rsp, 0x60
        class_lookup_entry: &[0x56, 0x57, 0x53, 0x48, 0x83, 0xEC, 0x60],
    },
    denoiser_filters: &[
        CodePatch {
            name: "reflections: spatial filter off",
            rva: 0x15e_b674,
            expect: &[0x0f, 0x97, 0x05, 0xdd, 0x28, 0x56, 0x05],
            write: &[0xc6, 0x05, 0xdd, 0x28, 0x56, 0x05, 0x00],
        },
        CodePatch {
            name: "reflections: blur count 0",
            rva: 0x1ee_d726,
            expect: &[0x8b, 0x8d, 0x38, 0x01, 0x00, 0x00],
            write: &[0x31, 0xc9, 0x0f, 0x1f, 0x40, 0x00],
        },
        CodePatch {
            name: "shadows: denoise stage not called",
            rva: 0x142_8187,
            expect: &[0xe8, 0xa4, 0x22, 0x00, 0x00],
            write: &[0x0f, 0x1f, 0x44, 0x00, 0x00],
        },
        CodePatch {
            name: "shadows: denoise stage not called (second mask)",
            rva: 0x142_81d4,
            expect: &[0xe8, 0x57, 0x22, 0x00, 0x00],
            write: &[0x0f, 0x1f, 0x44, 0x00, 0x00],
        },
    ],
    denoiser_histories: &[
        CodePatch {
            name: "reflections: history length 1",
            rva: 0x358_e470,
            expect: &[0x8b, 0x0d, 0xd6, 0xfa, 0x5b, 0x03],
            write: &[0xb9, 0x01, 0x00, 0x00, 0x00, 0x90],
        },
        CodePatch {
            name: "reflections: history length 1 (second)",
            rva: 0x358_e486,
            expect: &[0x8b, 0x35, 0xc4, 0xfa, 0x5b, 0x03],
            write: &[0xbe, 0x01, 0x00, 0x00, 0x00, 0x90],
        },
        CodePatch {
            name: "reflections: camera cut each frame",
            rva: 0x22_af09,
            expect: &[0x0f, 0x84, 0x03, 0x01, 0x00, 0x00],
            write: &[0x66, 0x0f, 0x1f, 0x44, 0x00, 0x00],
        },
        CodePatch {
            name: "GI: camera cut each frame",
            rva: 0x22_a3e9,
            expect: &[0x0f, 0x44, 0xd1],
            write: &[0x0f, 0x1f, 0x00],
        },
    ],
    reflection_route: &[
        // `seta` -> `mov byte, 0` in the settings loader: the plain resolve in place of the spatial filter.
        CodePatch {
            name: "reflections: spatial filter off",
            rva: 0x15e_b674,
            expect: &[0x0f, 0x97, 0x05, 0xdd, 0x28, 0x56, 0x05],
            write: &[0xc6, 0x05, 0xdd, 0x28, 0x56, 0x05, 0x00],
        },
        // The profile's blur count -> 0: no bilateral blur, no history update.
        CodePatch {
            name: "reflections: blur count 0",
            rva: 0x1ee_d726,
            expect: &[0x8b, 0x8d, 0x38, 0x01, 0x00, 0x00],
            write: &[0x31, 0xc9, 0x0f, 0x1f, 0x40, 0x00],
        },
        // The `je` past the camera-cut branch of the reflections' frame set-up: no history.
        CodePatch {
            name: "reflections: camera cut each frame",
            rva: 0x22_af09,
            expect: &[0x0f, 0x84, 0x03, 0x01, 0x00, 0x00],
            write: &[0x66, 0x0f, 0x1f, 0x44, 0x00, 0x00],
        },
        CodePatch { name: "reflections: traced at the full size", rva: 0x6b4_d780, expect: HALF_GRID, write: FULL_GRID },
        CodePatch { name: "reflections: traced at the full size", rva: 0x6b4_d880, expect: HALF_GRID, write: FULL_GRID },
        CodePatch { name: "reflections: traced at the full size", rva: 0x6b4_d980, expect: HALF_GRID, write: FULL_GRID },
        // `setae al` -> `mov al, 0`: the opaque rays are not first sought in the screen's pixels.
        CodePatch {
            name: "reflections: opaque without the screen's pixels",
            rva: 0x359_2879,
            expect: &[0x0f, 0x93, 0xc0],
            write: &[0xb0, 0x00, 0x90],
        },
    ],
}];

/// Looks up a build by the BLAKE3 hash of its executable.
pub fn identify(blake3_hex: &str) -> Option<&'static KnownBuild> {
    KNOWN_BUILDS
        .iter()
        .find(|b| b.blake3.eq_ignore_ascii_case(blake3_hex))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn denoiser_patches_match_lengths() {
        for build in KNOWN_BUILDS {
            for patch in build.denoiser_filters.iter().chain(build.denoiser_histories).chain(build.reflection_route) {
                assert!(!patch.write.is_empty(), "{}", patch.name);
                assert_eq!(patch.expect.len(), patch.write.len(), "{}", patch.name);
            }
        }
    }

    /// Darner's sites, each where theirs is and with their bytes; where a site is also in another list, the
    /// same bytes.
    #[test]
    fn the_reflection_route_agrees_with_the_other_lists() {
        let build = &KNOWN_BUILDS[0];
        assert_eq!(build.reflection_route.len(), 7);
        let grid: Vec<_> = build.reflection_route.iter().filter(|p| p.expect == HALF_GRID).collect();
        assert_eq!(grid.iter().map(|p| p.rva).collect::<Vec<_>>(), [0x6b4_d780, 0x6b4_d880, 0x6b4_d980]);
        assert_eq!(HALF_GRID, [1u32.to_le_bytes(); 3].concat());
        for p in build.reflection_route {
            for q in build.denoiser_filters.iter().chain(build.denoiser_histories).filter(|q| q.rva == p.rva) {
                assert_eq!((p.expect, p.write), (q.expect, q.write), "{}", p.name);
            }
        }
    }
}
