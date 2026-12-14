//! EXACT-1: a compiled replacement holds no `fast` float operation.
//!
//! dxc marks float operations and compares `fast` unless the source says `precise` or the command
//! line `-Gis`; a compare cannot be marked by the source at all. `fast` lets the driver assume that
//! no operand is a NaN or an infinity, that -0 is +0, and reorder sums: none of that holds for the
//! title's program, whose result a replacement must give.

use std::path::Path;
use std::process::Command;

/// dxc's IEEE strictness.
pub const FLAG: &str = "-Gis";

/// The instructions of a disassembly that carry `fast`, the first few of them in full.
pub fn fast_operations(disassembly: &str) -> (usize, Vec<String>) {
    let mut count = 0;
    let mut first = Vec::new();
    for line in disassembly.lines() {
        // (a comment or a name cannot count: only the words of the instruction itself)
        let code = line.split(';').next().unwrap_or_default().trim();
        let Some((_, operation)) = code.split_once(" = ") else { continue };
        let mut words = operation.split_whitespace();
        let name = words.next().unwrap_or_default();
        let name = if matches!(name, "tail" | "musttail" | "notail") { words.next().unwrap_or_default() } else { name };
        let float = matches!(name, "fadd" | "fsub" | "fmul" | "fdiv" | "frem" | "fcmp" | "call");
        if float && words.next() == Some("fast") {
            count += 1;
            if first.len() < 3 {
                first.push(code.to_owned());
            }
        }
    }
    (count, first)
}

/// Refuses the compiled file `made` when it holds a `fast` operation, or when it cannot be told.
pub fn check(dxc: &Path, made: &Path) -> Result<(), String> {
    let run = Command::new(dxc)
        .arg("-dumpbin")
        .arg(made)
        .output()
        .map_err(|e| format!("dxc ({}) did not start: {e}", dxc.display()))?;
    let text = String::from_utf8_lossy(&run.stdout);
    if !run.status.success() || !text.contains("define void @") {
        return Err(format!("no disassembly to look for `fast` in: {}", String::from_utf8_lossy(&run.stderr)));
    }
    match fast_operations(&text) {
        (0, _) => Ok(()),
        (count, first) => Err(format!(
            "{count} float operations are marked `fast` ({FLAG} missing?), the first:\n  {}",
            first.join("\n  ")
        )),
    }
}
