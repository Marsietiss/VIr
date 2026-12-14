//! JSON as the control port needs it: one value from a line, and a value as a line.

use std::fmt::{self, Write};

#[derive(Clone, Debug, PartialEq)]
pub(super) enum Json {
    Null,
    Bool(bool),
    Number(f64),
    Text(String),
    List(Vec<Json>),
    /// In the order given.
    Map(Vec<(String, Json)>),
}

/// The deepest nesting read.
const DEEPEST: u32 = 16;

impl Json {
    /// The one value `text` holds.
    pub(super) fn read(text: &str) -> Result<Json, String> {
        let mut r = Reader { text, at: 0 };
        let value = r.value(0)?;
        r.space();
        if r.at < text.len() { Err(format!("more after the value, at byte {}", r.at)) } else { Ok(value) }
    }

    /// The value of `key`; none where it is null too.
    pub(super) fn get(&self, key: &str) -> Option<&Json> {
        match self {
            Json::Map(m) => m.iter().find(|(k, _)| k == key).map(|(_, v)| v).filter(|v| **v != Json::Null),
            _ => None,
        }
    }
}

impl From<&str> for Json {
    fn from(v: &str) -> Self {
        Json::Text(v.to_owned())
    }
}
impl From<String> for Json {
    fn from(v: String) -> Self {
        Json::Text(v)
    }
}
impl From<bool> for Json {
    fn from(v: bool) -> Self {
        Json::Bool(v)
    }
}
impl From<f64> for Json {
    fn from(v: f64) -> Self {
        Json::Number(v)
    }
}
impl From<u32> for Json {
    fn from(v: u32) -> Self {
        Json::Number(f64::from(v))
    }
}
impl From<u64> for Json {
    fn from(v: u64) -> Self {
        Json::Number(v as f64)
    }
}
impl<T: Into<Json>> From<Option<T>> for Json {
    fn from(v: Option<T>) -> Self {
        v.map_or(Json::Null, Into::into)
    }
}
impl<T: Into<Json>> From<Vec<T>> for Json {
    fn from(v: Vec<T>) -> Self {
        Json::List(v.into_iter().map(Into::into).collect())
    }
}

/// A map of `(key, value)` pairs.
pub(super) fn map<const N: usize>(pairs: [(&str, Json); N]) -> Json {
    Json::Map(pairs.into_iter().map(|(k, v)| (k.to_owned(), v)).collect())
}

fn text(f: &mut fmt::Formatter<'_>, s: &str) -> fmt::Result {
    f.write_char('"')?;
    for c in s.chars() {
        match c {
            '"' => f.write_str("\\\"")?,
            '\\' => f.write_str("\\\\")?,
            '\n' => f.write_str("\\n")?,
            c if c < ' ' || c == '\u{7f}' => write!(f, "\\u{:04x}", c as u32)?,
            c => f.write_char(c)?,
        }
    }
    f.write_char('"')
}

impl fmt::Display for Json {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Json::Null => f.write_str("null"),
            Json::Bool(b) => write!(f, "{b}"),
            // (JSON has neither an infinity nor a NaN.)
            Json::Number(n) if !n.is_finite() => f.write_str("null"),
            Json::Number(n) => write!(f, "{n}"),
            Json::Text(s) => text(f, s),
            Json::List(l) => {
                f.write_char('[')?;
                for (i, v) in l.iter().enumerate() {
                    if i > 0 {
                        f.write_char(',')?;
                    }
                    write!(f, "{v}")?;
                }
                f.write_char(']')
            }
            Json::Map(m) => {
                f.write_char('{')?;
                for (i, (k, v)) in m.iter().enumerate() {
                    if i > 0 {
                        f.write_char(',')?;
                    }
                    text(f, k)?;
                    write!(f, ":{v}")?;
                }
                f.write_char('}')
            }
        }
    }
}

struct Reader<'a> {
    text: &'a str,
    at: usize,
}

impl Reader<'_> {
    fn rest(&self) -> &str {
        &self.text[self.at..]
    }

    fn space(&mut self) {
        self.at = self.text.len() - self.rest().trim_start_matches([' ', '\t', '\r', '\n']).len();
    }

    fn bad<T>(&self, what: &str) -> Result<T, String> {
        Err(format!("{what} at byte {}", self.at))
    }

    /// `c` after any space, if it is next.
    fn take(&mut self, c: char) -> bool {
        self.space();
        let there = self.rest().starts_with(c);
        if there {
            self.at += c.len_utf8();
        }
        there
    }

    fn value(&mut self, deep: u32) -> Result<Json, String> {
        if deep > DEEPEST {
            return self.bad("nested too deep");
        }
        self.space();
        for (word, value) in [("null", Json::Null), ("true", Json::Bool(true)), ("false", Json::Bool(false))] {
            if self.rest().starts_with(word) {
                self.at += word.len();
                return Ok(value);
            }
        }
        match self.rest().chars().next() {
            Some('"') => self.string().map(Json::Text),
            Some('[') => self.list(deep),
            Some('{') => self.map(deep),
            Some('-' | '0'..='9') => {
                let rest = self.rest();
                let end = rest.find(|c: char| !matches!(c, '-' | '+' | '.' | 'e' | 'E' | '0'..='9')).unwrap_or(rest.len());
                match rest[..end].parse::<f64>() {
                    Ok(n) if n.is_finite() => {
                        self.at += end;
                        Ok(Json::Number(n))
                    }
                    _ => self.bad("no number"),
                }
            }
            _ => self.bad("no value"),
        }
    }

    fn list(&mut self, deep: u32) -> Result<Json, String> {
        self.at += 1;
        let mut list = Vec::new();
        if self.take(']') {
            return Ok(Json::List(list));
        }
        loop {
            list.push(self.value(deep + 1)?);
            if self.take(']') {
                return Ok(Json::List(list));
            }
            if !self.take(',') {
                return self.bad("`,` or `]` wanted");
            }
        }
    }

    fn map(&mut self, deep: u32) -> Result<Json, String> {
        self.at += 1;
        let mut pairs = Vec::new();
        if self.take('}') {
            return Ok(Json::Map(pairs));
        }
        loop {
            self.space();
            let key = self.string()?;
            if !self.take(':') {
                return self.bad("`:` wanted");
            }
            pairs.push((key, self.value(deep + 1)?));
            if self.take('}') {
                return Ok(Json::Map(pairs));
            }
            if !self.take(',') {
                return self.bad("`,` or `}` wanted");
            }
        }
    }

    /// The four hex digits after `\u`.
    fn unit(&mut self) -> Result<u32, String> {
        let digits = self.rest().get(..4).filter(|d| d.bytes().all(|b| b.is_ascii_hexdigit()));
        match digits.and_then(|d| u32::from_str_radix(d, 16).ok()) {
            Some(unit) => {
                self.at += 4;
                Ok(unit)
            }
            None => self.bad("no four hex digits"),
        }
    }

    fn string(&mut self) -> Result<String, String> {
        if !self.rest().starts_with('"') {
            return self.bad("`\"` wanted");
        }
        self.at += 1;
        let mut out = String::new();
        loop {
            let Some(c) = self.rest().chars().next() else { return self.bad("the text does not end") };
            self.at += c.len_utf8();
            match c {
                '"' => return Ok(out),
                '\\' => out.push(self.escape()?),
                c if c < ' ' => return self.bad("a control character in a text"),
                c => out.push(c),
            }
        }
    }

    /// The character an escape stands for, after its `\`.
    fn escape(&mut self) -> Result<char, String> {
        let Some(e) = self.rest().chars().next() else { return self.bad("the text does not end") };
        self.at += e.len_utf8();
        Ok(match e {
            '"' | '\\' | '/' => e,
            'n' => '\n',
            't' => '\t',
            'r' => '\r',
            'b' => '\u{8}',
            'f' => '\u{c}',
            'u' => {
                let mut unit = self.unit()?;
                if (0xd800..0xdc00).contains(&unit) && self.rest().starts_with("\\u") {
                    self.at += 2;
                    let low = self.unit()?;
                    unit = 0x10000 + ((unit - 0xd800) << 10) + (low.wrapping_sub(0xdc00) & 0x3ff);
                }
                char::from_u32(unit).unwrap_or('\u{fffd}')
            }
            _ => return self.bad("no such escape"),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn values_go_there_and_back() {
        let text = r#"{"id":1,"cmd":"a \"b\" \\ c\n","list":[1.5,-2,true,false,null,[],{}],"more":{"x":0}}"#;
        let v = Json::read(text).expect("read");
        assert_eq!(v.to_string(), text);
        assert_eq!(v.get("id"), Some(&Json::Number(1.0)));
        assert_eq!(v.get("nothing"), None);
        assert_eq!(Json::read(r#" "\u00e9\ud83d\ude00\t" "#), Ok(Json::Text("\u{e9}\u{1f600}\t".into())));
        assert_eq!(Json::from(f64::NAN).to_string(), "null");
        assert_eq!(Json::from("\u{1}").to_string(), "\"\\u0001\"");
    }

    #[test]
    fn what_is_no_json_is_refused() {
        let deep = "[".repeat(40);
        for bad in [
            "", "{", "{\"a\"}", "{\"a\":}", "[1,]", "[1 2]", "\"a", "\"\\x\"", "\"\\u12g4\"", "nul", "1e999", "--1", "{} {}", "\"\n\"", &deep,
        ] {
            assert!(Json::read(bad).is_err(), "{bad:?}");
        }
    }
}
