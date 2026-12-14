//! TRANSLATOR-2, piece 1b: the shader cache filled without the title. Every container of the
//! pipeline book (`created-shaders.bin`) goes through [`crate::shader_cache::host_shader`], the
//! way a pipeline asks for it, on this machine's card and with this process's switches: the keys
//! and the entries are those the next start with the same executable and switches looks for.
//!
//! A program takes the form its pipelines ask for at a start: through the lists where a
//! replacement's code stands in its place, and besides its own the quad masked one where
//! [`crate::pipeline`]'s list of earlier runs queues that variant. The variants made during play
//! (a folded set of facts, split waves) are not made here: no list says which a run will ask for.
//!
//! The record (a line an entry: the container's hash and form, then its digest) lets two
//! builds be compared program by program.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::path::Path;
use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering};

use larp_shader::emit::ports::ExportRounding;

use crate::shader_cache::Form;

/// What a filling did.
#[derive(Debug, Default)]
pub struct Filled {
    /// The identity in the keys; a start whose log names the same one finds these entries.
    pub identity: String,
    /// Programs of the book, each once.
    pub programs: usize,
    /// Entries asked for: each program's form, and the quad masked ones besides.
    pub entries: usize,
    pub through_lists: usize,
    pub quad_masked: usize,
    pub found: u64,
    pub translated: u64,
    /// With `LARP_CACHE_RECORDS`: of the translated, those whose bytes were kept already, and
    /// those written.
    pub kept: Option<(u64, u64)>,
    /// The refused ones' hashes and why.
    pub refused: Vec<(String, String)>,
    /// The digest of each program's entry, by the container's hash.
    pub record: BTreeMap<String, String>,
}

/// Translates or finds every container of the book in `pipelines` with `jobs` threads;
/// `progress` hears how many are done.
pub fn fill(pipelines: &Path, jobs: usize, progress: impl Fn(usize, usize) + Sync) -> Result<Filled, String> {
    // (the keys hold facts of the card: its wave size, its float modes, its heaps)
    if crate::host::host().is_none() {
        return Err("no host device: the keys would not be this machine's".to_owned());
    }
    let bytes = crate::pipeline::book(pipelines).map_err(|e| format!("{}: {e}", pipelines.display()))?;
    let mut seen = HashSet::new();
    let mut programs: Vec<(String, &[u8])> = Vec::new();
    crate::pipeline::visit_book(&bytes, |hash, container| {
        if seen.insert(hash) {
            programs.push((hash.to_hex().to_string(), container));
        }
    });
    if programs.is_empty() {
        return Err(format!("{}: no pipeline book", pipelines.display()));
    }
    let (listed, quads) = crate::pipeline::listed_shaders(pipelines).map_err(|e| format!("{}: {e}", pipelines.display()))?;
    let replaced: HashSet<&str> = listed.iter().filter(|s| s.through_lists()).map(|s| s.hash.as_str()).collect();
    // (a replaced pixel program has no quad masked variant: `Shader::quad_translated`)
    let masked: HashSet<&str> = quads
        .iter()
        .filter(|s| !crate::shader_replace::has(&s.hash, s.stage))
        .map(|s| s.hash.as_str())
        .collect();
    // (`LARP_EXPORT_HALF`: the roundings a listed pipeline asks for; none where no list says)
    let roundings = |of: &[std::sync::Arc<crate::pipeline::Shader>]| {
        let mut by: HashMap<String, Vec<ExportRounding>> = HashMap::new();
        for s in of {
            by.entry(s.hash.clone()).or_default().push(s.rounding);
        }
        by
    };
    let (asked, asked_masked) = (roundings(&listed), roundings(&quads));
    let name = |hash: &str, form: Form, r: ExportRounding| {
        let round = if r.is_none() { String::new() } else { format!("-{:02x}-{:02x}", r.cut, r.half) };
        format!("{hash}:{form:?}{round}")
    };
    let mut all: Vec<(String, &[u8], Form, ExportRounding)> = Vec::new();
    for (hash, container) in &programs {
        let short = &hash[..16];
        let form = if replaced.contains(short) { Form::Lists } else { Form::Plain };
        for &r in asked.get(short).map_or(&[ExportRounding::default()][..], |r| r) {
            all.push((name(hash, form, r), container, form, r));
        }
        if masked.contains(short) {
            for &r in &asked_masked[short] {
                all.push((name(hash, Form::Quad, r), container, Form::Quad, r));
            }
        }
    }
    let of = |form: Form| all.iter().filter(|e| e.2 == form).count();
    let (through_lists, quad_masked) = (of(Form::Lists), of(Form::Quad));
    let before = crate::shader_cache::counts();
    let kept = crate::shader_cache::record_counts();
    let (next, done) = (AtomicUsize::new(0), AtomicUsize::new(0));
    let results = Mutex::new((BTreeMap::new(), Vec::new()));
    std::thread::scope(|s| {
        for _ in 0..jobs.max(1) {
            s.spawn(|| {
                while let Some((name, container, form, rounding)) = all.get(next.fetch_add(1, Ordering::Relaxed)) {
                    let made = crate::shader_cache::entry_digest(container, *form, *rounding);
                    let mut r = results.lock().unwrap_or_else(|e| e.into_inner());
                    match made {
                        Ok(digest) => {
                            r.0.insert(name.clone(), digest);
                        }
                        Err(why) => r.1.push((name.clone(), why)),
                    }
                    drop(r);
                    progress(done.fetch_add(1, Ordering::Relaxed) + 1, all.len());
                }
            });
        }
    });
    let after = crate::shader_cache::counts();
    let (record, mut refused) = results.into_inner().unwrap_or_else(|e| e.into_inner());
    refused.sort();
    let kept = kept.zip(crate::shader_cache::record_counts()).map(|(b, a)| (a.0 - b.0, a.1 - b.1));
    Ok(Filled {
        identity: crate::shader_cache::key_identity(),
        programs: programs.len(),
        entries: all.len(),
        through_lists,
        quad_masked,
        found: after.0 - before.0,
        translated: after.1 - before.1,
        kept,
        refused,
        record,
    })
}

/// The record as text.
pub fn record_text(record: &BTreeMap<String, String>) -> String {
    record.iter().map(|(hash, digest)| format!("{hash} {digest}\n")).collect()
}

/// What differs between two records: changed programs, programs only the earlier has, programs
/// only the later has.
pub fn differences(earlier: &str, later: &BTreeMap<String, String>) -> (Vec<String>, Vec<String>, Vec<String>) {
    let old: BTreeMap<&str, &str> = earlier.lines().filter_map(|l| l.split_once(' ')).collect();
    let changed = later.iter().filter(|(h, d)| old.get(h.as_str()).is_some_and(|o| o != d)).map(|(h, _)| h.clone()).collect();
    let gone = old.keys().filter(|h| !later.contains_key(**h)).map(|h| (*h).to_owned()).collect();
    let new = later.keys().filter(|h| !old.contains_key(h.as_str())).cloned().collect();
    (changed, gone, new)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_changed_a_lost_and_a_new_program_are_each_named() {
        let record = |pairs: &[(&str, &str)]| -> BTreeMap<String, String> {
            pairs.iter().map(|(a, b)| ((*a).to_owned(), (*b).to_owned())).collect()
        };
        let old = record_text(&record(&[("a", "1"), ("b", "2"), ("c", "3")]));
        assert_eq!(differences(&old, &record(&[("a", "1"), ("b", "2"), ("c", "3")])), (vec![], vec![], vec![]));
        let (changed, gone, new) = differences(&old, &record(&[("a", "1"), ("b", "9"), ("d", "4")]));
        assert_eq!((changed, gone, new), (vec!["b".to_owned()], vec!["c".to_owned()], vec!["d".to_owned()]));
    }
}
