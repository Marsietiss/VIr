//! Samplers as the host describes them, from the console's sampler
//! description (`CreateSamplerX`), which names the hardware's sampler
//! fields. (Immediate samplers in shader code come decoded with the
//! translation.)

use windows::Win32::Graphics::Direct3D12::*;

/// The fields both forms share.
#[derive(Debug, Clone, Copy, PartialEq)]
struct Fields {
    /// Point 0, bilinear 1, anisotropic point 2, anisotropic bilinear 3.
    mag: u32,
    min: u32,
    /// None 0, point 1, linear 2.
    mip: u32,
    /// Plain 0, minimum 1, maximum 2.
    mode: u32,
    /// Host address modes.
    address: [u32; 3],
    anisotropy: u32,
    /// Host comparison function.
    compare: u32,
    min_lod: f32,
    max_lod: f32,
    bias: f32,
    border: [f32; 4],
    /// Whether anisotropic point stays point ([`point_stays_point`]).
    point: bool,
}

impl Fields {
    fn host(&self) -> D3D12_SAMPLER_DESC {
        let linear = |f: u32| u32::from(f == 1 || f == 3);
        // The host has no anisotropic point filter. Point takes the same single texel wherever
        // the ratio is 1: always for a limit of 1, and where the program names the level.
        // shortcut: with a higher limit and the level from the derivatives the console takes
        // several texels along the footprint and their mean, where this takes one.
        let first = if self.point { 3 } else { 2 };
        let aniso = self.mag >= first || self.min >= first;
        // The console compares when the instruction says so, with the
        // sampler's function; the host needs a comparison sampler for that.
        // A sampler given a real test (less ... greater-or-equal) is one;
        // never, always and none are plain samplers.
        const LESS: u32 = 2;
        const GREATER_EQUAL: u32 = 7;
        let compares = (LESS..=GREATER_EQUAL).contains(&self.compare);
        let reduction = match self.mode {
            1 => 2,
            2 => 3,
            _ => u32::from(compares),
        };
        let filter = if aniso {
            0x55
        } else {
            linear(self.min) << 4 | linear(self.mag) << 2 | u32::from(self.mip == 2)
        };
        D3D12_SAMPLER_DESC {
            Filter: D3D12_FILTER((reduction << 7 | filter) as i32),
            AddressU: D3D12_TEXTURE_ADDRESS_MODE(self.address[0] as i32),
            AddressV: D3D12_TEXTURE_ADDRESS_MODE(self.address[1] as i32),
            AddressW: D3D12_TEXTURE_ADDRESS_MODE(self.address[2] as i32),
            MipLODBias: self.bias,
            MaxAnisotropy: if aniso {
                self.anisotropy.clamp(1, 16)
            } else {
                1
            },
            ComparisonFunc: D3D12_COMPARISON_FUNC(self.compare.max(1) as i32),
            BorderColor: self.border,
            MinLOD: self.min_lod,
            // Without a mip filter the console samples mip 0 only.
            MaxLOD: if self.mip == 0 {
                self.min_lod
            } else {
                self.max_lod
            },
        }
    }
}

/// The words of a console description the host has no field for, where they
/// are not zero: flags, depth filter, secondary LOD bias (taken with the
/// first), anisotropy bias and threshold, performance words.
fn untaken(words: &[u32; 27]) -> Option<[u32; 7]> {
    let w = [0, 4, 12, 14, 15, 21, 22].map(|i| words[i]);
    w.iter().any(|&x| x != 0).then_some(w)
}

/// Names each distinct set of [`untaken`] words once in the log, 64 at most.
fn name_untaken(words: &[u32; 27]) {
    static NAMED: std::sync::Mutex<Vec<[u32; 8]>> = std::sync::Mutex::new(Vec::new());
    let Some([flags, z, second, aniso_bias, threshold, perf_mip, perf_z]) = untaken(words) else { return };
    let key = [flags, z, second, aniso_bias, threshold, perf_mip, perf_z, words[11]];
    let mut named = NAMED.lock().unwrap_or_else(|e| e.into_inner());
    if named.len() >= 64 || named.contains(&key) {
        return;
    }
    named.push(key);
    tracing::info!(
        "sampler words without a host field: flags {flags:#x}, depth filter {z}, level bias {} + {}, anisotropy {} \
         (bias {}, threshold {threshold}), performance {perf_mip} {perf_z}, filters {} {} {}",
        f32::from_bits(words[11]),
        f32::from_bits(second),
        words[13],
        f32::from_bits(aniso_bias),
        words[1],
        words[2],
        words[3],
    );
}

/// `LARP_SAMPLER_LOG` (off by default): the log names every slot of the title's shader-visible
/// sampler heap with what the title made in it, again when it changes. Programs name these slots
/// in their code, so this says which program reads through which filter.
pub(crate) fn name_slot(slot: u32, words: &[u32; 27]) {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    static NAMED: std::sync::Mutex<std::collections::BTreeMap<u32, [u32; 27]>> =
        std::sync::Mutex::new(std::collections::BTreeMap::new());
    if !*ON.get_or_init(|| larp_core::switch::on("LARP_SAMPLER_LOG")) {
        return;
    }
    if NAMED.lock().unwrap_or_else(|e| e.into_inner()).insert(slot, *words) == Some(*words) {
        return;
    }
    let f = |i: usize| f32::from_bits(words[i]);
    tracing::info!(
        "title sampler slot {slot}: filters {} {} {} {} mode {}, address {} {} {}, levels {} to {}, bias {} + {}, \
         anisotropy {}, comparison {}",
        words[1],
        words[2],
        words[3],
        words[4],
        words[5],
        words[6],
        words[7],
        words[8],
        f(9),
        f(10),
        f(11),
        f(12),
        words[13],
        words[16],
    );
}

/// `LARP_LEVEL_BIAS` (off by default): the console's secondary level bias counts too. The title's
/// upscaler path writes log2(render width / output width) - 1 into it on every sampler, so this
/// changes the sharpness of the whole picture's textures. Off, only the first bias is taken.
fn both_biases() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| larp_core::switch::on("LARP_LEVEL_BIAS"))
}

/// `LARP_SAMPLER_POINT` (off by default): a filter word of 2, anisotropic point, is the host's
/// point filter. The title writes 2 wherever its own description says point (its sampler maker
/// puts 1 for linear, 2 for point, 3 for anisotropic), with an anisotropy limit of 1. Off, the
/// host filters those samplers linearly, between texels and between levels.
fn point_stays_point() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| larp_core::switch::on("LARP_SAMPLER_POINT"))
}

/// The host's one level bias for the console's `first` and `second`, both offsets from the
/// calculated level.
fn level_bias(first: f32, second: f32, both: bool) -> f32 {
    if both { first + second } else { first }
}

/// The console's sampler description (27 words): flags, magnification,
/// minification, mip and depth filters, filter mode, three address modes,
/// minimum and maximum LOD, LOD bias, secondary bias, anisotropy, its bias
/// and threshold, comparison, border color, then tuning words.
pub(crate) fn console(words: &[u32; 27]) -> D3D12_SAMPLER_DESC {
    name_untaken(words);
    described(words, both_biases(), point_stays_point())
}

/// [`console`] with its two switches given.
fn described(words: &[u32; 27], both: bool, point: bool) -> D3D12_SAMPLER_DESC {
    let f = |i: usize| f32::from_bits(words[i]);
    Fields {
        mag: words[1],
        min: words[2],
        mip: words[3],
        mode: words[5],
        address: [words[6], words[7], words[8]],
        min_lod: f(9),
        max_lod: f(10),
        bias: level_bias(f(11), f(12), both),
        anisotropy: words[13],
        compare: words[16],
        border: [f(17), f(18), f(19), f(20)],
        point,
    }
    .host()
}

#[cfg(test)]
mod card;

#[cfg(test)]
mod tests {
    use super::*;

    /// The filter words the title's sampler maker writes for its point, linear and anisotropic
    /// descriptions, and one of two kinds (D3D12_FILTER 0x00, 0x15, 0x55, 0x04).
    #[test]
    fn the_titles_point_samplers_are_point() {
        let of = |mag: u32, min: u32, mip: u32, limit: u32, point: bool| {
            let mut w = [0; 27];
            (w[1], w[2], w[3], w[13]) = (mag, min, mip, limit);
            let d = described(&w, false, point);
            (d.Filter.0, d.MaxAnisotropy)
        };
        assert_eq!(of(2, 2, 1, 1, true), (0x00, 1));
        assert_eq!(of(2, 2, 1, 1, false), (0x55, 1));
        assert_eq!(of(1, 2, 1, 1, true), (0x04, 1));
        for point in [false, true] {
            assert_eq!(of(0, 0, 1, 1, point), (0x00, 1));
            assert_eq!(of(1, 1, 2, 1, point), (0x15, 1));
            assert_eq!(of(3, 3, 2, 8, point), (0x55, 8));
        }
    }

    /// Both biases count with the switch, the first alone without it; a description without the
    /// words the host lacks is not named.
    #[test]
    fn both_level_biases_count() {
        assert_eq!(level_bias(-0.5, -0.25, true), -0.75);
        assert_eq!(level_bias(-0.5, -0.25, false), -0.5);
        let mut w = [0; 27];
        w[11] = (-0.5f32).to_bits();
        assert_eq!(console(&w).MipLODBias, -0.5);
        assert_eq!(untaken(&w), None);
        w[12] = (-0.25f32).to_bits();
        assert_eq!(untaken(&w).map(|u| u[2]), Some(w[12]));
    }

    /// What the card reads through samplers made from the title's own words, against what the
    /// console's filters give. One texture of three levels, each with a step from its left half to
    /// its right: 0 to 1, 10 to 12, 20. Five reads a sampler: between the two middle texels of
    /// level 0 and of level 1, between two levels, at a level of the program's own that a bias
    /// moves by one, and a comparison between the middle texels.
    #[test]
    #[ignore = "needs a D3D12 device"]
    fn the_card_reads_point_and_linear_as_the_title_means_them() {
        // filters (mag, min, mip), limit, mode, comparison, bias | the five reads
        type Row = (&'static str, [u32; 3], u32, u32, u32, f32, [f32; 5]);
        const A: f32 = 0.42; // u 0.48 of 4 texels: 1.92, 0.42 of the way from texel 1 to texel 2
        const B: f32 = 10.0 + 2.0 * 0.46; // of 2 texels: 0.96, 0.46 of the way
        let rows: [Row; 10] = [
            ("point", [2, 2, 1], 1, 0, 1, 0.0, [0.0, 10.0, 0.0, 20.0, 0.0]),
            ("linear", [1, 1, 2], 1, 0, 1, 0.0, [A, B, 4.0, 20.0, A]),
            ("anisotropic", [3, 3, 2], 8, 0, 1, 0.0, [A, B, 4.0, 20.0, A]),
            ("linear, level point", [1, 1, 1], 1, 0, 1, 0.0, [A, B, 0.0, 20.0, A]),
            ("point, level linear", [2, 2, 2], 1, 0, 1, 0.0, [0.0, 10.0, 4.0, 20.0, 0.0]),
            ("magnified point", [2, 1, 1], 1, 0, 1, 0.0, [0.0, B, 0.0, 20.0, 0.0]),
            ("minified point", [1, 2, 1], 1, 0, 1, 0.0, [A, 10.0, 0.0, 20.0, A]),
            ("point, greatest", [2, 2, 1], 1, 2, 1, 0.0, [0.0, 10.0, 0.0, 20.0, 0.0]),
            ("linear, greatest", [1, 1, 1], 1, 2, 1, 0.0, [1.0, 12.0, 0.0, 20.0, 1.0]),
            ("point, a level finer", [2, 2, 1], 1, 0, 1, -1.0, [0.0, 0.0, 0.0, 10.0, 0.0]),
        ];
        let words = |r: &Row| {
            let mut w = [0u32; 27];
            (w[1], w[2], w[3], w[5], w[13], w[16]) = (r.1[0], r.1[1], r.1[2], r.3, r.2, r.4);
            (w[6], w[7], w[8]) = (3, 3, 3);
            (w[10], w[12]) = (12f32.to_bits(), r.5.to_bits());
            w
        };
        // (the comparison is a sampler of its own: the same filters with "less")
        let samplers = |point: bool| -> Vec<D3D12_SAMPLER_DESC> {
            let plain = rows.iter().map(|r| described(&words(r), true, point));
            let compared = rows.iter().map(|r| {
                let mut w = words(r);
                (w[5], w[16]) = (0, 2);
                described(&w, true, point)
            });
            plain.chain(compared).collect()
        };
        let far = |point: bool| -> Vec<String> {
            let got = card::reads(&samplers(point), rows.len());
            let mut out = Vec::new();
            for (n, r) in rows.iter().enumerate() {
                // (a comparison has no greatest: what the plain filter gives)
                let compared = if r.1[0] == 2 { 0.0 } else { A };
                for k in 0..5 {
                    let want = if k == 4 { compared } else { r.6[k] };
                    if (got[n][k] - want).abs() > 0.02 {
                        out.push(format!("{} read {k}: {} and not {want}", r.0, got[n][k]));
                    }
                }
            }
            out
        };
        assert_eq!(far(true), Vec::<String>::new(), "with the mend");
        let before = far(false);
        println!("without it {} reads are wrong:\n{}", before.len(), before.join("\n"));
        for name in ["point read 0", "point read 1", "point read 2", "point read 4", "magnified point read 0"] {
            assert!(before.iter().any(|f| f.starts_with(name)), "{name} must fail without the mend");
        }
        assert!(!before.iter().any(|f| f.starts_with("linear") || f.starts_with("anisotropic")));
    }
}
