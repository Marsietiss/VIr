//! UNNEEDED-WORK-1 (vfrcp-larp #4649): the XMA decoder the audio uses, [`crate::xma`]'s, or
//! with `LARP_XMA_SIMD=1` (launch, default off) [`crate::xma_simd`]'s. Off: every call is
//! [`crate::xma::Decoder`]'s, as before.

use crate::{xma, xma_simd};

/// Whether `LARP_XMA_SIMD=1` asks for the #4649 decoder (read once).
pub fn simd() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| simd_of(std::env::var("LARP_XMA_SIMD").ok().as_deref()))
}

fn simd_of(value: Option<&str>) -> bool {
    value.is_some_and(|v| v.trim() == "1")
}

/// A voice's decoder.
#[derive(Clone)]
pub enum Decoder {
    Plain(xma::Decoder),
    Simd(xma_simd::Decoder),
}

/// A decoder's carried state, of the decoder that made it.
#[derive(Debug, Clone, PartialEq)]
pub enum Carry {
    Plain(xma::Carry),
    Simd(xma_simd::Carry),
}

impl Decoder {
    pub fn new(channels: usize, sample_rate: u32) -> Decoder {
        Self::new_as(simd(), channels, sample_rate)
    }

    /// [`Decoder::new`] with the choice given (tests).
    pub fn new_as(simd: bool, channels: usize, sample_rate: u32) -> Decoder {
        if simd {
            Decoder::Simd(xma_simd::Decoder::new(channels, sample_rate))
        } else {
            Decoder::Plain(xma::Decoder::new(channels, sample_rate))
        }
    }

    pub fn channels(&self) -> usize {
        match self {
            Decoder::Plain(d) => d.channels(),
            Decoder::Simd(d) => d.channels(),
        }
    }

    pub fn decode(&mut self, data: &[u8], bits: usize, out: &mut Vec<i16>) -> Result<(), xma::Error> {
        match self {
            Decoder::Plain(d) => d.decode(data, bits, out),
            Decoder::Simd(d) => d.decode(data, bits, out).map_err(|e| xma::Error(e.0)),
        }
    }

    pub fn carry(&self) -> Carry {
        match self {
            Decoder::Plain(d) => Carry::Plain(d.carry()),
            Decoder::Simd(d) => Carry::Simd(d.carry()),
        }
    }

    /// Resumes from `carry`; a carry of the other decoder is refused (false), as a bad one is.
    pub fn resume(&mut self, carry: &Carry) -> bool {
        match (self, carry) {
            (Decoder::Plain(d), Carry::Plain(c)) => d.resume(c),
            (Decoder::Simd(d), Carry::Simd(c)) => d.resume(c),
            _ => false,
        }
    }

    pub fn flush(&mut self, out: &mut Vec<i16>) {
        match self {
            Decoder::Plain(d) => d.flush(out),
            Decoder::Simd(d) => d.flush(out),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn xma_simd_is_off_unless_asked_and_off_is_the_plain_decoder() {
        assert!(!simd_of(None));
        assert!(!simd_of(Some("0")));
        assert!(simd_of(Some("1")));
        assert!(matches!(Decoder::new_as(false, 2, 48000), Decoder::Plain(_)));
        assert!(matches!(Decoder::new_as(true, 2, 48000), Decoder::Simd(_)));
        // Must fail: a carry of one decoder never resumes the other.
        let simd = Decoder::new_as(true, 2, 48000);
        let mut plain = Decoder::new_as(false, 2, 48000);
        assert!(!plain.resume(&simd.carry()));
    }
}
