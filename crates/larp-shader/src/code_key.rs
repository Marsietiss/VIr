//! TRANSLATOR-2, piece 1: the translator's identity by the code a translation runs, not by
//! the text of its files (`LARP_CACHE_KEY_CODE`, launch, off by default; off, every key is
//! what it was).
//!
//! Counted over the 54 first-parent steps 65238fdc..6f89dfaf: 13 changed the digest of
//! [`crate::sources`] and so made every kept translation again. Five of them changed only
//! tests or comments (a `#[cfg(test)] mod x;` line in `emit/mod.rs`, the list of test files
//! in `lib.rs`), one a rule of a single program. With this key:
//!
//! - a source is taken as its tokens ([`code_text`]): no comments, no layout, no item only
//!   tests compile, in any of its forms;
//! - `lib.rs` is left out ([`KEY_ONLY`]): it holds the module list, the error type and the
//!   key's own lists, none of which a translation reads (`tests/code_key.rs` holds that);
//! - `emit/by_hash.rs` is left out of the common part. It only answers questions about one
//!   program, and [`crate::emit::rules_for`] already puts every answer in that program's key.
//!   Its text is in the keys of the programs it names ([`crate::emit::by_hash`]'s `named`);
//! - a switch that is not set is not in the key, so a new one changes no key until it is set
//!   (`larp-gpu` `shader_cache`).
//!
//! Every doubt keeps more in the key: a text the lexer cannot read to its end is taken whole,
//! an item it cannot tell the end of stays.
//!
//! This file makes keys and no translation, so it is not in [`crate::sources`] itself: a
//! change here that matters gives other digests.

use std::sync::OnceLock;

/// The sources [`code_digest`] leaves out, by the marker line only each of them holds.
const KEY_ONLY: [&str; 2] = ["//! Xbox Series shaders to host shaders.", "//! Rules for single programs, keyed by hash:"];

/// The tag [`code_digest`] starts with: a change of what it takes changes it.
const TAG: &[u8] = b"TRANSLATOR-2 code tokens v1";

/// Whether kept translations are keyed by code (`LARP_CACHE_KEY_CODE=1`).
pub fn code_key() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    #[cfg(test)]
    if let Some(on) = TEST_ON.get() {
        return on;
    }
    *ON.get_or_init(|| std::env::var("LARP_CACHE_KEY_CODE").is_ok_and(|v| on_word(&v)))
}

fn on_word(v: &str) -> bool {
    matches!(v.trim().to_ascii_lowercase().as_str(), "1" | "on" | "true" | "yes")
}

#[cfg(test)]
thread_local! {
    /// For tests on this thread: what [`code_key`] gives, whatever the environment says.
    pub(crate) static TEST_ON: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

/// [`crate::translator_digest`] by tokens and without [`KEY_ONLY`].
pub fn code_digest() -> &'static [u8; 32] {
    static DIGEST: OnceLock<[u8; 32]> = OnceLock::new();
    DIGEST.get_or_init(|| {
        let switched: Vec<(&str, bool, &str)> =
            crate::switched_sources().iter().map(|&(name, on, text)| (name, on(), text)).collect();
        code_digest_of(crate::sources(), &switched)
    })
}

/// The translator's identity in this run's keys: [`code_digest`] with [`code_key`] on,
/// [`crate::translator_digest`] with it off.
pub fn identity() -> &'static [u8; 32] {
    if code_key() { code_digest() } else { crate::translator_digest() }
}

/// [`code_digest`] of the sources `texts` and of the switched sources `switched` (name,
/// whether its code runs, text): one whose code does not run is not in it at all, so a new
/// switched file changes no key until its switch is set.
pub fn code_digest_of(texts: &[&str], switched: &[(&str, bool, &str)]) -> [u8; 32] {
    let mut hash = blake3::Hasher::new();
    hash.update(TAG);
    let mut take = |name: &str, text: &str| {
        let text = code_text(text);
        for part in [name, &text] {
            hash.update(&(part.len() as u64).to_le_bytes());
            hash.update(part.as_bytes());
        }
    };
    for text in texts.iter().filter(|t| !key_only(t)) {
        take("", text);
    }
    for &(name, _, text) in switched.iter().filter(|s| s.1) {
        take(name, text);
    }
    *hash.finalize().as_bytes()
}

/// Whether `text` is one of [`KEY_ONLY`].
pub fn key_only(text: &str) -> bool {
    text.lines().next().is_some_and(|first| KEY_ONLY.iter().any(|k| first.starts_with(k)))
}

/// What a program's own key takes of the source `text`: its tokens with [`code_key`] on, the
/// text as it stands with it off (as before).
pub(crate) fn own_text(text: &str) -> std::borrow::Cow<'_, str> {
    if code_key() { code_text(text).into() } else { text.into() }
}

/// What of a source can change what it makes: its tokens, one space between them, without
/// the items only tests compile.
pub fn code_text(text: &str) -> String {
    match tokens(text) {
        Some(t) => without_tests(&t).join(" "),
        None => text.to_owned(),
    }
}

/// The tokens of `text` without comments: names, numbers, texts and characters whole, every
/// other character alone. `None` where a comment or a text does not end.
fn tokens(text: &str) -> Option<Vec<&str>> {
    let b = text.as_bytes();
    let mut out = Vec::new();
    let mut i = 0;
    let name = |c: u8| c == b'_' || c.is_ascii_alphanumeric() || c >= 0x80;
    while i < b.len() {
        let start = i;
        match b[i] {
            c if c.is_ascii_whitespace() => {
                i += 1;
                continue;
            }
            b'/' if b.get(i + 1) == Some(&b'/') => {
                i += b[i..].iter().position(|&c| c == b'\n').unwrap_or(b.len() - i);
                continue;
            }
            b'/' if b.get(i + 1) == Some(&b'*') => {
                let mut depth = 1;
                i += 2;
                while depth > 0 {
                    match (b.get(i)?, b.get(i + 1)) {
                        (b'*', Some(b'/')) => (depth, i) = (depth - 1, i + 2),
                        (b'/', Some(b'*')) => (depth, i) = (depth + 1, i + 2),
                        _ => i += 1,
                    }
                }
                continue;
            }
            b'"' => i = quoted(b, i)?,
            b'\'' => i = character(b, i)?,
            c if name(c) => {
                while b.get(i).is_some_and(|&c| name(c)) {
                    i += 1;
                }
                let word = &text[start..i];
                // a text or character with a prefix: r"", r#""#, b"", br"", c"", cr"", b''
                if matches!(word, "r" | "br" | "cr") && matches!(b.get(i), Some(b'"' | b'#')) {
                    let hashes = b[i..].iter().take_while(|&&c| c == b'#').count();
                    if b.get(i + hashes) == Some(&b'"') {
                        let close = format!("\"{}", "#".repeat(hashes));
                        let from = i + hashes + 1;
                        i = from + text[from..].find(&close)? + close.len();
                    }
                } else if matches!(word, "b" | "c") && b.get(i) == Some(&b'"') {
                    i = quoted(b, i)?;
                } else if word == "b" && b.get(i) == Some(&b'\'') {
                    i = character(b, i)?;
                }
            }
            _ => i += 1,
        }
        out.push(&text[start..i]);
    }
    Some(out)
}

/// The end of the text that opens at `b[at]`.
fn quoted(b: &[u8], at: usize) -> Option<usize> {
    let mut i = at + 1;
    loop {
        match b.get(i)? {
            b'\\' => i += 2,
            b'"' => return Some(i + 1),
            _ => i += 1,
        }
    }
}

/// The end of the character, or of the lifetime, that opens at `b[at]`.
fn character(b: &[u8], at: usize) -> Option<usize> {
    if b.get(at + 1)? == &b'\\' {
        // (the escaped character itself may be a quote)
        return Some(at + 3 + b.get(at + 3..)?.iter().position(|&c| c == b'\'')? + 1);
    }
    let mut end = at + 2;
    while b.get(end).is_some_and(|&c| c & 0xc0 == 0x80) {
        end += 1;
    }
    if b.get(end) == Some(&b'\'') {
        return Some(end + 1);
    }
    let mut i = at + 1;
    while b.get(i).is_some_and(|&c| c == b'_' || c.is_ascii_alphanumeric()) {
        i += 1;
    }
    Some(i)
}

/// The place after the bracket that closes the one at `t[at]`.
fn group(t: &[&str], at: usize) -> Option<usize> {
    let mut depth = 0;
    for (i, &s) in t.iter().enumerate().skip(at) {
        match s {
            "(" | "[" | "{" => depth += 1,
            ")" | "]" | "}" => depth -= 1,
            _ => {}
        }
        if depth == 0 {
            return Some(i + 1);
        }
    }
    None
}

/// `t` without the items and statements under `#[cfg(test)]` or `#[cfg(all(test, ..))]`.
fn without_tests<'a>(t: &[&'a str]) -> Vec<&'a str> {
    let mut out = Vec::with_capacity(t.len());
    let mut i = 0;
    while i < t.len() {
        if let Some(end) = test_item(t, i) {
            i = end;
            continue;
        }
        out.push(t[i]);
        i += 1;
    }
    out
}

/// The end of the test-only item whose attribute starts at `t[at]`, where one does and its
/// kind is one whose end is known.
fn test_item(t: &[&str], at: usize) -> Option<usize> {
    if t[at] != "#" || t.get(at + 1) != Some(&"[") {
        return None;
    }
    let close = group(t, at + 1)?;
    let cfg = &t[at + 2..close - 1];
    if cfg != ["cfg", "(", "test", ")"] && !cfg.starts_with(&["cfg", "(", "all", "(", "test", ","]) {
        return None;
    }
    let mut i = close;
    while t.get(i) == Some(&"#") && t.get(i + 1) == Some(&"[") {
        i = group(t, i + 1)?;
    }
    // `pub(super) const unsafe` ...
    let mut constant = false;
    loop {
        match *t.get(i)? {
            "pub" if t.get(i + 1) == Some(&"(") => i = group(t, i + 1)?,
            "pub" | "unsafe" | "async" => i += 1,
            "const" => (constant, i) = (true, i + 1),
            _ => break,
        }
    }
    let kind = *t.get(i)?;
    let block = matches!(
        kind,
        "fn" | "mod" | "impl" | "struct" | "enum" | "trait" | "if" | "for" | "while" | "match" | "loop" | "{" | "thread_local" | "macro_rules"
    );
    let line = matches!(kind, "use" | "static" | "let" | "type") || constant && !block;
    if !block && !line {
        return None;
    }
    // to the first `;` outside brackets, or for a block through its first `{..}`
    while let Some(&s) = t.get(i) {
        match s {
            ";" => return Some(i + 1),
            "{" if block => {
                i = group(t, i)?;
                if kind != "if" || t.get(i) != Some(&"else") {
                    return Some(i);
                }
                i += 1;
            }
            "(" | "[" | "{" => i = group(t, i)?,
            ")" | "]" | "}" => return None,
            _ => i += 1,
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tokens_keep_code_and_drop_comments_and_layout() {
        let a = "fn f<'a>(x: &'a str) -> char { /* a /* b */ c */ let q = \"//\\\"\"; // end\n '\\'' }";
        let b = "/// What it does – changed.\nfn f < 'a > (x : &'a str) -> char {\r\n\tlet q = \"//\\\"\";\n\n'\\'' }";
        assert_eq!(code_text(a), code_text(b));
        assert!(code_text(a).contains("\"//\\\"\"") && code_text(a).ends_with("'\\'' }"), "{}", code_text(a));
        // Must differ: a text's own spaces, a number, a character, a raw text.
        for (x, y) in [("\"a b\"", "\"a  b\""), ("1", "2"), ("'a'", "'b'"), ("'\u{2013}'", "'-'"), ("r#\"a // b\"#", "r#\"a // c\"#"), ("b'\\''", "b'\"'")] {
            assert_ne!(code_text(x), code_text(y), "{x}");
        }
        // Two names never run together, nor a name and a number apart.
        assert_ne!(code_text("a b"), code_text("ab"));
        // A text without its end is taken whole, comments included.
        for torn in ["fn f() { \"a // b", "a /* b", "r#\"a\""] {
            assert_eq!(code_text(torn), torn);
        }
    }

    #[test]
    fn test_only_items_of_every_form_leave_the_key() {
        let code = "fn real() -> u32 { 1 }\nconst K: [u8; 2] = [1, 2];\n";
        for item in [
            "#[cfg(test)]\nmod x;\n",
            "/// Doc.\n#[cfg(all(test, windows))]\nmod x;\n",
            "#[cfg(test)]\n#[allow(dead_code)]\npub(crate) mod x { fn a() { if b { c } } }\n",
            "#[cfg(test)]\npub(super) const fn a(x: [u8; 2]) -> u32 { x[0] }\n",
            "#[cfg(test)]\nconst A: S = S { a: 1 };\n",
            "#[cfg(test)]\npub(super) static A: Cell<u8> = const { Cell::new(0) };\n",
            "#[cfg(test)]\nthread_local! { static A: u8 = 1; }\n",
            "#[cfg(test)]\nuse super::{a, b};\n",
            "#[cfg(test)]\nstruct A(u32);\n",
            "#[cfg(test)]\nimpl A { fn b() {} }\n",
        ] {
            assert_eq!(code_text(&format!("{item}{code}")), code_text(code), "{item}");
            assert_eq!(code_text(&format!("{code}{item}")), code_text(code), "{item}");
        }
        let body = |s: &str| format!("fn f() -> u32 {{ {s} 2 }}");
        for statement in ["#[cfg(test)] if let Some(r) = T.get() { return r; }", "#[cfg(test)] if a { b() } else if c { d() } else { e() }", "#[cfg(test)] let x = S { a: 1 };", "#[cfg(test)] { g(); }"] {
            assert_eq!(code_text(&body(statement)), code_text(&body("")), "{statement}");
        }
        // What stays: another cfg, a test-only field or argument (no item), `cfg!(test)`, and
        // the code after a test-only item.
        for kept in ["#[cfg(not(test))]\nfn a() {}\n", "#[cfg(windows)]\nmod x;\n", "#[cfg(any(test, windows))]\nmod x;\n", "struct S { #[cfg(test)] a: u8, b: u8 }\n"] {
            assert_ne!(code_text(&format!("{kept}{code}")), code_text(code), "{kept}");
        }
        assert_ne!(code_text("#[cfg(test)]\nmod x;\nfn a() { 1 }"), code_text("#[cfg(test)]\nmod x;\nfn a() { 2 }"));
    }

    #[test]
    fn a_switched_source_is_in_the_digest_only_while_it_runs() {
        let core = ["fn a() {}", "//! Rules for single programs, keyed by hash: x\nfn r() {}"];
        let base = code_digest_of(&core, &[]);
        assert_eq!(code_digest_of(&core, &[("LARP_X", false, "fn x() {}")]), base);
        assert_ne!(code_digest_of(&core, &[("LARP_X", true, "fn x() {}")]), base);
        // the files that only make keys are out, every other is in
        assert_eq!(code_digest_of(&[core[0], "//! Rules for single programs, keyed by hash: x\nfn r() { 2 }"], &[]), base);
        assert_ne!(code_digest_of(&["fn a() { 1 }", core[1]], &[]), base);
        assert_eq!(crate::sources().iter().filter(|t| key_only(t)).count(), KEY_ONLY.len());
    }
}
