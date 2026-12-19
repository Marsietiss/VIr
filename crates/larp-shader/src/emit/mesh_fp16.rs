//! `LARP_MESH_FP16` (OCC-STEPS, 18 Dec): a listed mesh program's float vertex outputs other
//! than the position leave it as 16-bit halves, two a dword (`legacyF32ToF16`, low half the
//! even channel), declared `uint` with constant interpolation: 10 output dwords a vertex become
//! 7 on mesh ff2afa5e (position xyzw, texcoord xy -> 1, colour xyzw -> 2).
//!
//! Why: ff2afa5e (drawn with pixel 3084ebdc, the heaviest draw a frame) is held at ~9.2 warps an
//! SM by the mesh output buffer in L1 (ISBE, 37-38 KB allocated in Nsight on every lever form),
//! not by its registers (builds\occ-steps).
//!
//! `LARP_MESH_FP16`: unset or `0` off (nothing changes, keys included); `1` the measured list
//! ([`LISTED`]); else `+`/`,`-separated hash prefixes (8 to 16 hex digits).

/// The mesh programs packed with `LARP_MESH_FP16=1`.
pub(crate) const LISTED: &[u64] = &[0xff2a_fa5e_9a46_0ff0];

fn names() -> &'static Option<Vec<String>> {
    static NAMES: std::sync::OnceLock<Option<Vec<String>>> = std::sync::OnceLock::new();
    NAMES.get_or_init(|| super::bitcode::reg_budget::parse(std::env::var("LARP_MESH_FP16").ok().as_deref()))
}

#[cfg(test)]
thread_local! {
    /// Tests on this thread: Some(on) whatever the environment says.
    pub(crate) static TEST: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

fn listed(names: &[String], h: u64) -> bool {
    if names.is_empty() {
        return LISTED.contains(&h);
    }
    let full = format!("{h:016x}");
    names.iter().any(|n| full.starts_with(n.as_str()))
}

/// Whether mesh program `h`'s outputs are packed.
pub(crate) fn acts(h: u64) -> bool {
    if h == 0 {
        return false;
    }
    #[cfg(test)]
    if let Some(on) = TEST.get() {
        return on && match names() {
            Some(n) => listed(n, h),
            None => LISTED.contains(&h),
        };
    }
    names().as_ref().is_some_and(|n| listed(n, h))
}

/// The translation key: a packed program takes a tag and this file's code; others as they were.
pub(crate) fn keyed(h: u64, d: [u8; 32]) -> [u8; 32] {
    if !acts(h) {
        return d;
    }
    let mut k = blake3::Hasher::new();
    k.update(&d);
    k.update(b"LARP_MESH_FP16 v1");
    k.update(include_str!("mesh_fp16.rs").as_bytes());
    *k.finalize().as_bytes()
}

std::thread_local! {
    /// The program being packed and its packed elements' console layouts (id, row, col, cols):
    /// exports after the first still name the console rows.
    static LAYOUT: std::cell::RefCell<(u64, Vec<(usize, Option<u32>, u8, u8)>)> = const { std::cell::RefCell::new((0, Vec::new())) };
}

/// Keeps the console layout of the elements packed now (current program).
pub(crate) fn keep_layout(v: Vec<(usize, Option<u32>, u8, u8)>) {
    let h = super::by_hash::current_hash();
    LAYOUT.with(|l| {
        let mut l = l.borrow_mut();
        if l.0 == h && v.is_empty() {
            return;
        }
        if l.0 != h || !v.is_empty() {
            *l = (h, v);
        }
    });
}

/// The console layout (row, col, cols) of packed output `id` of the current program, if packed.
pub(crate) fn console_layout(id: usize) -> Option<(Option<u32>, u8, u8)> {
    let h = super::by_hash::current_hash();
    if h == 0 || !acts(h) {
        return None;
    }
    LAYOUT.with(|l| {
        let l = l.borrow();
        (l.0 == h).then(|| l.1.iter().find(|e| e.0 == id).map(|e| (e.1, e.2, e.3))).flatten()
    })
}
