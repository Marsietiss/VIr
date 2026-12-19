fn main() {
    // PGO-1: `build-pgo.py` passes these in the rust flags: `--cfg larp_pgo` in
    // both PGO builds, `--cfg larp_pgo_gen` beside `-Cprofile-generate`.
    println!("cargo::rerun-if-changed=build.rs");
    println!("cargo::rustc-check-cfg=cfg(larp_pgo)");
    println!("cargo::rustc-check-cfg=cfg(larp_pgo_gen)");
}
