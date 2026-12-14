#[path = "../build_support/strict_shader.rs"]
mod strict_shader;

use std::path::PathBuf;
use std::process::Command;

#[test]
fn fast_operations_are_counted_and_nothing_else() {
    let strict = "define void @main() {\n  %1 = fcmp ogt float %0, 1.0  ; not fast\n  %2 = fadd float %0, %0\n  \
                  %fast = fmul float %2, %2\n  %3 = call float @dx.op.unary.f32(i32 24, float %2)\n}\n";
    assert_eq!(strict_shader::fast_operations(strict).0, 0);
    let fast = "  %1 = fcmp fast ogt float %0, 1.0\r\n  %2 = fadd fast float %0, %0\r\n  \
                %3 = tail call fast float @dx.op.unary.f32(i32 24, float %2)\r\n  %4 = fsub float %2, %3\r\n";
    let (count, first) = strict_shader::fast_operations(fast);
    assert_eq!(count, 3);
    assert_eq!(first[0], "%1 = fcmp fast ogt float %0, 1.0");
}

/// The newest dxc of the Windows Kits (or `DXC`), as the build script finds it.
fn dxc() -> Option<PathBuf> {
    if let Some(named) = std::env::var_os("DXC").filter(|d| !d.is_empty()) {
        return Some(named.into());
    }
    let mut found: Vec<PathBuf> = std::fs::read_dir(r"C:\Program Files (x86)\Windows Kits\10\bin")
        .ok()?
        .flatten()
        .map(|version| version.path().join("x64").join("dxc.exe"))
        .filter(|exe| exe.is_file())
        .collect();
    found.sort();
    found.pop()
}

/// The planted error: the same source (a `precise` sum and a compare, as the replacements have) is
/// refused when it is compiled without the flag and taken when it is compiled with it.
#[test]
fn a_build_without_the_flag_is_refused() {
    let Some(dxc) = dxc() else {
        eprintln!("no dxc on this host: not run");
        return;
    };
    let dir = std::env::temp_dir().join(format!("larp-strict-shader-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let source = dir.join("compare.hlsl");
    std::fs::write(
        &source,
        "RWByteAddressBuffer b : register(u0);\n[numthreads(1, 1, 1)] void main() {\n  \
         float x = asfloat(b.Load(0)); precise float y = x * 3.0f + 1.0f;\n  \
         b.Store(4, y < x ? asuint(y) : 7u);\n}\n",
    )
    .unwrap();
    let build = |flag: Option<&str>, name: &str| {
        let made = dir.join(name);
        let run = Command::new(&dxc)
            .args(["-nologo", "-T", "cs_6_6", "-E", "main", "-HV", "2021", "-O3", "-Qstrip_reflect", "-Qstrip_debug"])
            .args(flag)
            .arg(&source)
            .arg("-Fo")
            .arg(&made)
            .output()
            .unwrap();
        assert!(run.status.success(), "{}", String::from_utf8_lossy(&run.stderr));
        strict_shader::check(&dxc, &made)
    };
    let without = build(None, "without.dxil");
    let with = build(Some(strict_shader::FLAG), "with.dxil");
    let no_file = strict_shader::check(&dxc, &dir.join("missing.dxil"));
    let _ = std::fs::remove_dir_all(&dir);
    assert!(without.as_ref().is_err_and(|e| e.contains("fcmp fast")), "{without:?}");
    assert_eq!(with, Ok(()));
    assert!(no_file.is_err());
}
