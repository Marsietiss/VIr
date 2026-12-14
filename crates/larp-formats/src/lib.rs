//! Platform-level data formats, shared by every Xbox Series title.
//!
//! Each module is pure (bytes in, bytes out, no I/O): [`texture`] (the
//! GPU's tiled texture layouts and copies to and from linear rows). Planned:
//! BCPack textures, audio codecs (XMA2, Opus), and the zlib streams used by
//! hardware decompression.

pub mod abc;
pub mod bcpack;
pub mod gfx;
pub mod texture;
pub mod xma;
// The SIMD decoder permits a one-bit PCM error. Keep it available for tests only.
#[cfg(test)]
pub mod xma_any;
#[cfg(test)]
pub mod xma_simd;
