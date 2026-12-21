//! On/off switches, and variables that take one of a few words, read from
//! the environment.
//!
//! The switch words: `1`, `on`, `true` and `yes` turn a switch on; `0`,
//! `off`, `false`, `no` and an empty value turn it off. Any other value turns
//! the switch on, with a warning, except a value that is not text, which reads
//! as off with a warning. A switch whose unset value is its reader's default
//! ([`asked`]) keeps that default for an empty value and for any other value.
//! A word variable ([`word`]) takes one of the words its reader lists. All
//! ignore case, and surrounding whitespace, which cmd keeps:
//! `set LARP_X=0 && ...` stores `"0 "`. A switch also ignores one pair of
//! surrounding double quotes (`set LARP_X="0"` stores `"0"`).

use std::ffi::OsStr;

/// Read the switch `name` from the environment: off when unset or an off
/// word, on for an on word, and on with a warning for any other value. Each
/// call reads the variable again and warns again, so a caller that needs a
/// fixed answer caches it.
pub fn on(name: &str) -> bool {
    value_on(name, std::env::var_os(name).as_deref())
}

/// Read a switch that is on unless it is set to an off word: a measured win
/// made the code's own default (21 Dec), with `NAME=0` kept as the way off.
/// An empty value or one that is no switch word keeps the default (on), as
/// [`asked`] reads it.
pub fn on_unless_off(name: &str) -> bool {
    asked(name) != Some(false)
}

/// What a switch's log line ends with: ` (default)` when nothing sets `name`
/// (unset, or blanked to clear it), so the line says where its value came from.
pub fn default_note(name: &str) -> &'static str {
    default_note_in(std::env::var_os(name).as_deref())
}

/// [`default_note`] of a value already read.
pub fn default_note_in(value: Option<&OsStr>) -> &'static str {
    if value.is_none_or(|v| v.to_str().is_some_and(|v| unquoted_once(v).is_empty())) { " (default)" } else { "" }
}

/// [`on_unless_off`] of a value already read; `name` is only for the warning.
pub fn on_unless_off_in(name: &str, value: Option<&OsStr>) -> bool {
    asked_in(name, value) != Some(false)
}

/// Read a switch from a value already read as text, as [`on`] does; `name`
/// is only for the warning. For a reader that keeps its own value source
/// (a test override, a settings file).
/// [`on_unless_off_in`] of a text value (a test override's): on unless an off word.
pub fn on_unless_off_value(name: &str, value: Option<&str>) -> bool {
    on_unless_off_in(name, value.map(OsStr::new))
}

pub fn on_value(name: &str, value: Option<&str>) -> bool {
    value_on(name, value.map(OsStr::new))
}

// Test overrides of switch values, per thread: a test sets the value its
// own thread reads, so parallel tests of one switch do not leak into each
// other through the environment or a process-wide latch. A reader checks
// `override_raw` before its cached environment answer.
//
// Always compiled (not `cfg(test)`): a dependent crate's test build sees
// this crate as a normal dependency, where `cfg(test)` items are configured
// out. The readers gate their override check under their own `cfg(test)`,
// so a production build never reads or writes the map.
thread_local! {
    static OVERRIDES: std::cell::RefCell<std::collections::HashMap<String, Option<String>>> =
        std::cell::RefCell::new(std::collections::HashMap::new());
}

/// Set the test override of `name` on this thread (`None`: unset).
pub fn set_override(name: &str, value: Option<&str>) {
    OVERRIDES.with(|o| {
        o.borrow_mut().insert(name.to_owned(), value.map(str::to_owned));
    });
}

/// The test override of `name` on this thread: outer `None` when no
/// override was set (read the environment), inner `None` for unset.
pub fn override_raw(name: &str) -> Option<Option<String>> {
    OVERRIDES.with(|o| o.borrow().get(name).cloned())
}

/// Read a switch from a value already read, as [`on`] does; `name` is only
/// for the warning. For a reader that keeps its own value parser (for
/// example a `controls.ini` switch), so such a value takes the same
/// on/off/unknown policy as an environment variable instead of a second
/// local one.
pub fn value_on(name: &str, value: Option<&OsStr>) -> bool {
    match said(value) {
        Said::Unset | Said::Off => false,
        Said::On => true,
        Said::Unknown(value) => {
            tracing::warn!("{name}: {value:?} is not a switch word, read as on; use 1 or 0");
            true
        }
        Said::NonUtf8(value) => {
            tracing::warn!("{name}: {value:?} is not Unicode text, read as off; use 1 or 0");
            false
        }
    }
}

/// Read a switch whose unset value has a default of the caller's (a
/// three-state switch): `Some(true)` for an on word, `Some(false)` for an
/// off word, `None` when unset or empty (a value blanked to clear it), and
/// `None` with a warning for any other value or one that is not text.
pub fn asked(name: &str) -> Option<bool> {
    asked_in(name, std::env::var_os(name).as_deref())
}

/// [`asked`] of a value already read; `name` is only for the warning.
pub fn asked_in(name: &str, value: Option<&OsStr>) -> Option<bool> {
    if value.and_then(OsStr::to_str).is_some_and(|v| unquoted_once(v).is_empty()) {
        return None;
    }
    match said(value) {
        Said::Unset => None,
        Said::Off => Some(false),
        Said::On => Some(true),
        Said::Unknown(value) => {
            tracing::warn!("{name}: {value:?} is not a switch word, its default is kept; use 1 or 0");
            None
        }
        Said::NonUtf8(value) => {
            tracing::warn!("{name}: {value:?} is not Unicode text, its default is kept; use 1 or 0");
            None
        }
    }
}

/// Read the word variable `name` from the environment: the one of `words`
/// it is set to, `None` when unset or empty, and `None` with a warning for
/// any other value (the caller decides what `None` means). Each call reads the variable again and warns again, so
/// a caller that needs a fixed answer caches it.
pub fn word<'a>(name: &str, words: &[&'a str]) -> Option<&'a str> {
    word_in(name, std::env::var_os(name).as_deref(), words)
}

/// Match a trimmed, case-insensitive word without warning. Use this when other
/// values are meaningful to the caller (for example, a path with a `0` sentinel).
pub fn match_word<'a>(value: &str, words: &[&'a str]) -> Option<&'a str> {
    let said = value.trim();
    if said.is_empty() {
        return None;
    }
    words
        .iter()
        .copied()
        .find(|word| word.eq_ignore_ascii_case(said))
}

/// Read a word variable from a value already read, as [`word`] does; `name`
/// is only for the warning. For a reader that keeps its own value parser.
pub fn word_in<'a>(name: &str, value: Option<&OsStr>, words: &[&'a str]) -> Option<&'a str> {
    let raw = value?;
    let lossy = raw.to_string_lossy();
    let said = lossy.trim();
    if said.is_empty() {
        return None;
    }
    let found = match_word(said, words);
    if found.is_none() {
        let list = words.join(", ");
        tracing::warn!("{name}: {raw:?} is none of {list}; ignored");
    }
    found
}

/// Read an opt-in switch that is enabled only by `word`. The usual off words
/// disable it; case and surrounding whitespace are ignored, and unknown
/// values are ignored with a warning.
pub fn exact_on(name: &str, word: &str) -> bool {
    exact_on_in(name, std::env::var_os(name).as_deref(), word)
}

fn exact_on_in(name: &str, value: Option<&OsStr>, word: &str) -> bool {
    let accepted = [word, "0", "off", "false", "no"];
    word_in(name, value, &accepted).is_some_and(|found| found.eq_ignore_ascii_case(word))
}

/// What a switch's raw value says.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Said<'a> {
    Unset,
    Off,
    On,
    Unknown(&'a OsStr),
    /// The value is not text (invalid UTF-8, or on Windows unpaired
    /// surrogates): a lossy decode of it is no switch word, and reading that
    /// as on flipped an off value on.
    NonUtf8(&'a OsStr),
}

/// One pair of surrounding double quotes gone, and the spaces inside them.
/// An unpaired quote is left alone.
fn unquoted_once(value: &str) -> &str {
    let value = value.trim();
    value
        .strip_prefix('"')
        .and_then(|rest| rest.strip_suffix('"'))
        .map_or(value, str::trim)
}

/// Classify a switch's raw value (see the module docs).
fn said(value: Option<&OsStr>) -> Said<'_> {
    let Some(value) = value else {
        return Said::Unset;
    };
    let Some(text) = value.to_str() else {
        return Said::NonUtf8(value);
    };
    match unquoted_once(text).to_ascii_lowercase().as_str() {
        "1" | "on" | "true" | "yes" => Said::On,
        "" | "0" | "off" | "false" | "no" => Said::Off,
        _ => Said::Unknown(value),
    }
}

/// A switch value with surrounding whitespace and one pair of surrounding
/// double quotes gone, as the runtime switch reads it: `set LARP_X="0"` stores `"0"`,
/// and the runtime switch reads that as `0`. For a per-frame reader that
/// must classify the same value the way [`value_on`] does, without warning
/// on every frame.
pub fn unquoted(text: &str) -> &str {
    unquoted_once(text)
}

/// What `text` says as a switch word, with no warning: `Some(true)` for an
/// on word, `Some(false)` for an off word, `None` for anything else (an
/// empty value included). For a reader whose variable takes other values
/// beside the switch words, as a list. (Upstream's `switch::on_off`, #5861.)
pub fn on_off(text: &str) -> Option<bool> {
    let word = text.trim();
    if word.is_empty() {
        return None;
    }
    match said(Some(OsStr::new(word))) {
        Said::On => Some(true),
        Said::Off => Some(false),
        Said::Unset | Said::Unknown(_) | Said::NonUtf8(_) => None,
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn a_line_says_default_only_where_nothing_sets_the_switch() {
        use super::default_note_in;
        for none in [None, Some(""), Some("  "), Some("\"\"")] {
            assert_eq!(default_note_in(none.map(std::ffi::OsStr::new)), " (default)", "{none:?}");
        }
        for set in ["1", "0", "all"] {
            assert_eq!(default_note_in(Some(std::ffi::OsStr::new(set))), "", "{set:?}");
        }
    }

    use super::{
        Said, asked_in, exact_on_in, match_word, on_unless_off_in, on_value, override_raw, said, set_override,
        unquoted, value_on, word_in,
    };
    use std::ffi::OsStr;

    fn said_str(value: &str) -> Said<'_> {
        said(Some(OsStr::new(value)))
    }

    /// A switch made on by default: only an off word turns it off (a reader
    /// that took any set value as off, or unset as off, fails here).
    #[test]
    fn on_unless_off_is_on_but_for_an_off_word() {
        let read = |v: Option<&str>| on_unless_off_in("A_SWITCH", v.map(OsStr::new));
        assert!(read(None), "unset is on");
        for on in ["1", "on", "", "maybe"] {
            assert!(read(Some(on)), "{on:?}");
        }
        for off in ["0", " off ", "false", "no", "\"0\""] {
            assert!(!read(Some(off)), "{off:?}");
        }
    }

    /// A three-state switch: the words, unset for the caller's default, and
    /// an unknown value left to that default too.
    #[test]
    fn asked_reads_three_states() {
        let asked = |v: Option<&str>| asked_in("A_SWITCH", v.map(OsStr::new));
        for on in ["1", " ON ", "true", "yes", " \"on\" "] {
            assert_eq!(asked(Some(on)), Some(true), "{on:?}");
        }
        for off in ["0 ", "off", "False", "no", "\"0\""] {
            assert_eq!(asked(Some(off)), Some(false), "{off:?}");
        }
        // Quotes around nothing are an empty value.
        for none in [None, Some(""), Some("  "), Some("maybe"), Some("\"\""), Some("\" \"")] {
            assert_eq!(asked(none), None, "{none:?}");
        }
    }

    /// `0` and `1` with a lone surrogate behind them: not text. An opt-in switch reads it as off,
    /// a three-state one keeps its default.
    #[cfg(windows)]
    /// One pair of surrounding quotes goes, spaces inside them included;
    /// an unpaired quote is left alone, and a second pair is kept.
    #[test]
    fn unquoted_strips_one_quote_pair() {
        assert_eq!(unquoted("\"0\""), "0");
        assert_eq!(unquoted(" \"on\" "), "on");
        assert_eq!(unquoted("\"\""), "");
        assert_eq!(unquoted("\" \""), "");
        assert_eq!(unquoted("\"0"), "\"0");
        assert_eq!(unquoted("0\""), "0\"");
        assert_eq!(unquoted("\"\"0\"\""), "\"0\"");
        assert_eq!(unquoted(" 0 "), "0");
    }

    #[test]
    fn a_value_that_is_not_text_turns_nothing_on() {
        use std::os::windows::ffi::OsStringExt;
        for wide in [&[0x30, 0xD800][..], &[0xD800][..], &[0x31, 0xD800][..]] {
            let value = std::ffi::OsString::from_wide(wide);
            assert!(!value_on("LARP_TEST", Some(&value)), "{wide:?}");
            assert_eq!(asked_in("A_SWITCH", Some(&value)), None, "{wide:?}");
        }
    }

    #[test]
    fn one_pair_of_surrounding_double_quotes_is_ignored() {
        for value in ["\"0\"", "\"off\"", " \"0\" ", "\" 0 \"", "\"\"", "\"NO\""] {
            assert_eq!(said_str(value), Said::Off, "{value:?}");
        }
        for value in ["\"1\"", "\"yes\"", " \"1\" "] {
            assert_eq!(said_str(value), Said::On, "{value:?}");
        }
        // Only one pair goes: a second pair is part of the value.
        assert_eq!(said_str("\"\"0\"\""), Said::Unknown(OsStr::new("\"\"0\"\"")));
        assert!(!value_on("LARP_TEST", Some(OsStr::new("\"0\""))));
    }

    #[test]
    fn unset_is_unset() {
        assert_eq!(said(None), Said::Unset);
    }

    #[test]
    fn off_words() {
        for value in [
            "0", "", "off", "OFF", "false", "No", " 0", "0 ", "0\r", " off ",
        ] {
            assert_eq!(
                said_str(value),
                Said::Off,
                "{value:?} should be an off word"
            );
        }
    }

    #[test]
    fn on_words() {
        for value in ["1", "on", "yes", "TRUE", " 1 "] {
            assert_eq!(said_str(value), Said::On, "{value:?} should be an on word");
        }
    }

    #[test]
    fn other_values_are_unknown() {
        for value in ["2", "00", "offline", "disabled", "\"0", "0\"", "\"", "y", "enabled"] {
            assert_eq!(
                said_str(value),
                Said::Unknown(OsStr::new(value)),
                "{value:?} should not be a switch word"
            );
        }
    }

    #[test]
    fn on_reads_unset_and_off_words_as_off_and_anything_else_as_on() {
        let on = |value: Option<&str>| value_on("LARP_TEST", value.map(OsStr::new));
        assert!(!on(None), "unset");
        assert!(!on(Some("0")), "\"0\", the documented off");
        assert!(!on(Some("")), "empty");
        assert!(on(Some("1")), "\"1\"");
        assert!(on(Some("garbage")), "an unknown word reads as on");
    }

    #[test]
    fn exact_on_only_accepts_its_word_and_trims_cmd_padding() {
        let on = |value: Option<&str>| exact_on_in("LARP_TEST", value.map(OsStr::new), "1");
        assert!(on(Some("1")));
        assert!(on(Some(" 1 ")));
        for value in [
            None,
            Some(""),
            Some("0 "),
            Some("off"),
            Some("false"),
            Some("true"),
            Some("yes"),
            Some("2"),
        ] {
            assert!(!on(value), "{value:?} must not enable an exact-word switch");
        }
    }

    const WORDS: &[&str] = &["fast", "title", "free"];

    fn word_str(value: &str) -> Option<&'static str> {
        word_in("LARP_TEST", Some(OsStr::new(value)), WORDS)
    }

    #[test]
    fn match_word_trims_and_ignores_ascii_case_without_warning() {
        assert_eq!(match_word(" OFF ", &["0", "off"]), Some("off"));
        assert_eq!(match_word("FALSE", &["false", "no"]), Some("false"));
        assert_eq!(match_word(" 0 ", &["0"]), Some("0"));
        assert_eq!(match_word("C:\\logs", &["0"]), None);
        assert_eq!(match_word(" ", &["0"]), None);
    }

    #[test]
    fn word_unset_and_empty_are_none() {
        assert_eq!(word_in("LARP_TEST", None, WORDS), None, "unset");
        for value in ["", " ", "\r\n"] {
            assert_eq!(word_str(value), None, "{value:?} reads as unset");
        }
    }

    #[test]
    fn word_finds_each_listed_word_whatever_its_case_and_padding() {
        for (value, word) in [
            ("fast", "fast"),
            ("title", "title"),
            ("free", "free"),
            ("FREE", "free"),
            ("FAST", "fast"),
            ("Title", "title"),
            (" free ", "free"),
            ("free\r", "free"),
        ] {
            assert_eq!(word_str(value), Some(word), "{value:?} should be {word:?}");
        }
    }

    #[test]
    fn word_reads_other_values_as_unset() {
        // `fre` and `freely` are near the word `free`; `1` is a switch word,
        // not one of these.
        for value in ["fre", "freely", "fast title", "\"free\"", "1", "0"] {
            assert_eq!(word_str(value), None, "{value:?} should not be a word");
        }
    }

    #[cfg(unix)]
    #[test]
    fn word_reads_a_value_that_is_not_utf8_as_unset() {
        use std::os::unix::ffi::OsStrExt;
        let value = OsStr::from_bytes(b"fre\xffe");
        assert_eq!(word_in("LARP_TEST", Some(value), WORDS), None);
    }

    #[cfg(windows)]
    #[test]
    fn word_reads_a_value_that_is_not_utf16_text_as_unset() {
        use std::os::windows::ffi::OsStringExt;
        // `free` with a lone surrogate in it.
        let value = std::ffi::OsString::from_wide(&[0x66, 0x72, 0xD800, 0x65, 0x65]);
        assert_eq!(word_in("LARP_TEST", Some(&value), WORDS), None);
    }

    #[test]
    fn word_with_no_words_reads_everything_as_unset() {
        assert_eq!(word_in("LARP_TEST", Some(OsStr::new("fast")), &[]), None);
    }

    #[test]
    fn on_value_reads_text_as_the_environment_switch() {
        assert!(!on_value("LARP_TEST", None));
        assert!(!on_value("LARP_TEST", Some("0")));
        assert!(!on_value("LARP_TEST", Some(" off ")));
        assert!(on_value("LARP_TEST", Some("1")));
        assert!(on_value("LARP_TEST", Some("yes")));
    }

    #[test]
    fn test_override_is_per_thread_and_unset_means_unset() {
        set_override("LARP_TEST_OVR", Some("1"));
        assert_eq!(override_raw("LARP_TEST_OVR"), Some(Some("1".to_owned())));
        assert!(on_value("LARP_TEST_OVR", override_raw("LARP_TEST_OVR").unwrap().as_deref()));
        set_override("LARP_TEST_OVR", None);
        assert_eq!(override_raw("LARP_TEST_OVR"), Some(None));
        assert!(!on_value("LARP_TEST_OVR", override_raw("LARP_TEST_OVR").unwrap().as_deref()));
        // Another thread sees no override (the map is thread-local).
        let other = std::thread::spawn(|| override_raw("LARP_TEST_OVR")).join().unwrap();
        assert_eq!(other, None);
        // A name never set has no override.
        assert_eq!(override_raw("LARP_TEST_OVR_NEVER"), None);
    }
}
