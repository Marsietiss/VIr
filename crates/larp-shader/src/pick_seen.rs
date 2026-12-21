//! `LARP_PICK_SEEN` (PICK-SEEN, diagnostic, off by default): which slots of the view heap the
//! listed draw programs ask for at run time.
//!
//! A pick is a view taken from the heap at a slot number the program computes; no record of a
//! frame holds it. With the switch set, each listed vertex, mesh or pixel program stores its
//! number in the list into a map of one dword a slot, at every slot it picks, in the lanes that
//! make the access (`emit/bitcode/pick_store.rs`). `larp-gpu` (`pickseen.rs`) owns the map, reads
//! it back and says what each slot held.
//!
//! - `LARP_PICK_SEEN=head`: the programs are those of the file `LARP_PICK_SEEN_LIST` (one hash of
//!   16 hex digits a line; `#` begins a remark). Any other value: hash prefixes of 8 to 16 hex
//!   digits joined by `+`.
//! - Nothing is recorded, and no key changes, before the layer has the map ([`arm`]).
//! - A listed compute program is left as it is and counted: the map has one writer, the graphics
//!   queue.
//!
//! This file holds the list and the counts and makes no code; the pass takes its text in the key
//! of the programs it changes.

use std::collections::{BTreeMap, BTreeSet};
use std::sync::atomic::{AtomicBool, Ordering::Relaxed};
use std::sync::{Mutex, OnceLock};

use crate::HwStage;

/// Slots of one plane of the map: a power of two above any view heap's end.
pub const SLOTS: u32 = 1 << 20;
/// Planes of the map. A program stores into plane `number % PLANES`, so that of the programs that
/// read one slot in one interval up to this many are kept, not only the last to write.
pub const PLANES: u32 = 4;

/// The programs of a run, numbered from 1 in the order given.
#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub struct List {
    /// Whole hashes, with their numbers, by hash.
    whole: BTreeMap<u64, u32>,
    /// Prefixes shorter than a hash, with their numbers.
    short: Vec<(String, u32)>,
    /// What was given, by number from 1.
    given: Vec<String>,
}

impl List {
    /// The list of `LARP_PICK_SEEN=value`, `read` giving the text of the list file. `Ok(None)`: off.
    pub fn parse(
        value: Option<&str>,
        read: impl FnOnce() -> Result<String, String>,
    ) -> Result<Option<List>, String> {
        let value = value.unwrap_or("").trim();
        if value.is_empty() || value == "0" {
            return Ok(None);
        }
        let mut list = List::default();
        if value.eq_ignore_ascii_case("head") {
            for line in read()?.lines() {
                let line = line.split('#').next().unwrap_or("");
                if let Some(word) = line.split_whitespace().next() {
                    list.add(word, 16)?;
                }
            }
        } else {
            for word in value
                .split(['+', ','])
                .map(str::trim)
                .filter(|w| !w.is_empty())
            {
                list.add(word, 8)?;
            }
        }
        if list.given.is_empty() {
            Err("the list names no program".into())
        } else {
            Ok(Some(list))
        }
    }

    fn add(&mut self, word: &str, least: usize) -> Result<(), String> {
        let word = word.to_ascii_lowercase();
        if !(least..=16).contains(&word.len()) || !word.bytes().all(|b| b.is_ascii_hexdigit()) {
            return Err(format!("`{word}` is no program hash"));
        }
        if self.given.contains(&word) {
            return Ok(());
        }
        let number = self.given.len() as u32 + 1;
        match u64::from_str_radix(&word, 16) {
            Ok(h) if word.len() == 16 => {
                self.whole.insert(h, number);
            }
            _ => self.short.push((word.clone(), number)),
        }
        self.given.push(word);
        Ok(())
    }

    /// The number of program `h`; 0: not in the list.
    pub fn number(&self, h: u64) -> u32 {
        if h == 0 {
            return 0;
        }
        if let Some(&n) = self.whole.get(&h) {
            return n;
        }
        if self.short.is_empty() {
            return 0;
        }
        let full = format!("{h:016x}");
        self.short
            .iter()
            .find(|(p, _)| full.starts_with(p.as_str()))
            .map_or(0, |x| x.1)
    }

    /// What was given as number `n`: a hash, or a prefix of one.
    pub fn name(&self, n: u32) -> Option<&str> {
        self.given
            .get((n as usize).checked_sub(1)?)
            .map(String::as_str)
    }

    pub fn len(&self) -> usize {
        self.given.len()
    }

    pub fn is_empty(&self) -> bool {
        self.given.is_empty()
    }
}

/// The run's list, read once: `Ok(None)` with the switch unset, `Err` with the reason it is refused.
pub fn list() -> &'static Result<Option<List>, String> {
    static LIST: OnceLock<Result<Option<List>, String>> = OnceLock::new();
    LIST.get_or_init(|| {
        List::parse(std::env::var("LARP_PICK_SEEN").ok().as_deref(), || {
            let path =
                std::env::var_os("LARP_PICK_SEEN_LIST").ok_or("LARP_PICK_SEEN_LIST is not set")?;
            std::fs::read_to_string(&path).map_err(|e| format!("{}: {e}", path.to_string_lossy()))
        })
    })
}

static ARMED: AtomicBool = AtomicBool::new(false);

/// The layer has the map and shows it at [`slot`]: from here on the listed programs record. Called
/// before any program is translated or looked up, or never (then nothing changes).
pub fn arm() {
    ARMED.store(true, Relaxed);
}

/// The map's slot in the view heap, the third past the title's: after the null slot that ends the
/// title's come [`crate::emit::heap_view_slot`] and the loop report's. 0: no limits are set.
pub fn slot() -> u32 {
    match crate::emit::view_title_limit() {
        0 => 0,
        limit => limit + 3,
    }
}

#[cfg(test)]
thread_local! {
    /// Tests on this thread: the list, armed, whatever the environment says.
    pub(crate) static TEST: std::cell::RefCell<Option<List>> = const { std::cell::RefCell::new(None) };
}

/// The number of program `h` in the run's list; 0: it is not to record.
pub(crate) fn number(h: u64) -> u32 {
    #[cfg(test)]
    if let Some(n) = TEST.with_borrow(|t| t.as_ref().map(|l| l.number(h))) {
        return if slot() == 0 { 0 } else { n };
    }
    if !ARMED.load(Relaxed) || slot() == 0 {
        return 0;
    }
    match list() {
        Ok(Some(l)) => l.number(h),
        _ => 0,
    }
}

/// What the translator did with the listed programs, since the start.
#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub struct Counts {
    /// Listed programs whose translation was asked for, made in this run or kept from another.
    pub asked: usize,
    /// Of them, made in this run with the store: programs, pixel programs, pixel programs that
    /// wrote no memory before (their depth test may now come after them), stores.
    pub made: usize,
    pub pixel: usize,
    pub late: usize,
    pub stores: usize,
    /// Made in this run and picking nothing from the heap; compute programs left as they are.
    pub none: usize,
    pub compute: usize,
}

#[derive(Default)]
struct Seen {
    asked: BTreeMap<u64, u32>,
    /// By program: stage is pixel, late, stores.
    made: BTreeMap<u64, (bool, bool, usize)>,
    compute: BTreeSet<u64>,
}

static SEEN: Mutex<Option<Seen>> = Mutex::new(None);

fn seen<R>(f: impl FnOnce(&mut Seen) -> R) -> R {
    f(SEEN
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .get_or_insert_with(Default::default))
}

pub(crate) fn note_asked(h: u64, number: u32) {
    seen(|s| s.asked.insert(h, number));
}

/// Program `h` was made: its stage, the stores put in it, and whether it wrote memory before.
pub(crate) fn note_made(h: u64, stage: HwStage, stores: usize, wrote: bool) {
    seen(|s| {
        if stage == HwStage::Cs {
            s.compute.insert(h);
        } else {
            let pixel = stage == HwStage::Ps;
            s.made
                .insert(h, (pixel, pixel && !wrote && stores > 0, stores));
        }
    });
}

pub fn counts() -> Counts {
    seen(|s| Counts {
        asked: s.asked.len() - s.compute.len().min(s.asked.len()),
        made: s.made.values().filter(|m| m.2 > 0).count(),
        pixel: s.made.values().filter(|m| m.2 > 0 && m.0).count(),
        late: s.made.values().filter(|m| m.1).count(),
        stores: s.made.values().map(|m| m.2).sum(),
        none: s.made.values().filter(|m| m.2 == 0).count(),
        compute: s.compute.len(),
    })
}

/// The program that stored `number`: its hash where it was asked for in this run, else what the
/// list says.
pub fn program(number: u32) -> Option<String> {
    let asked = seen(|s| {
        s.asked
            .iter()
            .find(|(_, n)| **n == number)
            .map(|(h, _)| format!("{h:016x}"))
    });
    asked.or_else(|| match list() {
        Ok(Some(l)) => l.name(number).map(str::to_owned),
        _ => None,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn no_file() -> Result<String, String> {
        panic!("the list file is read for `head` alone")
    }

    #[test]
    fn pick_seen_list_off_and_on() {
        for off in [None, Some(""), Some(" "), Some("0")] {
            assert_eq!(List::parse(off, no_file), Ok(None), "{off:?}");
        }
        let l = List::parse(Some("d4f7cbbb+3B8E20BF00000001"), no_file)
            .unwrap()
            .unwrap();
        assert_eq!(
            (
                l.len(),
                l.number(0xd4f7_cbbb_f181_e452),
                l.number(0x3b8e_20bf_0000_0001)
            ),
            (2, 1, 2)
        );
        assert_eq!(
            (l.number(0x3b8e_20bf_0000_0002), l.number(0)),
            (0, 0),
            "a program not named records nothing"
        );
        assert_eq!(
            (l.name(1), l.name(2), l.name(0), l.name(3)),
            (Some("d4f7cbbb"), Some("3b8e20bf00000001"), None, None)
        );
        // a wrong value is refused with its reason, never half taken
        assert!(List::parse(Some("d4f7cbbb+nonsense"), no_file).is_err());
        assert!(
            List::parse(Some("d4f7"), no_file).is_err(),
            "a prefix too short names too much"
        );
    }

    #[test]
    fn pick_seen_head_reads_the_file() {
        let text = "# the head's draw programs\r\n00167d58cc5a78d7  PS_One\r\n\r\n00a5896a6ac7b7c7 # two\n00167d58cc5a78d7\n";
        let l = List::parse(Some("head"), || Ok(text.into()))
            .unwrap()
            .unwrap();
        assert_eq!(
            (
                l.len(),
                l.number(0x0016_7d58_cc5a_78d7),
                l.number(0x00a5_896a_6ac7_b7c7)
            ),
            (2, 1, 2)
        );
        assert_eq!(
            List::parse(Some("head"), || Err("gone".into())),
            Err("gone".into())
        );
        assert!(
            List::parse(Some("head"), || Ok("# nothing\n".into())).is_err(),
            "an empty list would prove nothing"
        );
        assert!(
            List::parse(Some("head"), || Ok("00167d58\n".into())).is_err(),
            "the file names whole hashes"
        );
    }

    /// The four planes hold every slot, and the numbers of neighbours in the list part.
    #[test]
    fn pick_seen_map_holds_every_slot() {
        assert!(SLOTS.is_power_of_two() && SLOTS > 1_000_000);
        assert_eq!(
            (1..=PLANES)
                .map(|n| n % PLANES)
                .collect::<BTreeSet<_>>()
                .len(),
            PLANES as usize
        );
    }
}
