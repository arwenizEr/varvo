//! Version record body: tagged fields.

use super::{id_at, invalid, u16_at, u32_at, FormatError, Id, Result};

pub const TAG_TEXT: u16 = 0x0001;
pub const TAG_SOURCES: u16 = 0x0002;
pub const TAG_PROVENANCE: u16 = 0x0003;
pub const TAG_LINKS: u16 = 0x0004;
pub const TAG_KEEP: u16 = 0x0005;
pub const TAG_CACHE_KEY: u16 = 0x0006;
/// The text as one zstd frame that declares its size, in place of `TAG_TEXT`.
pub const TAG_TEXT_ZSTD: u16 = 0x0007;
pub const TAG_KEYWORDS: u16 = 0x4001;
pub const TAG_ATTRIBUTES: u16 = 0x4002;
pub const TAG_MEDIA: u16 = 0x4003;
/// Tags below this are critical: an unknown one makes the record unreadable.
pub const FIRST_OPTIONAL_TAG: u16 = 0x4000;

/// `None` means the field is absent; `Some(empty)` is written as a zero-length field.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Body {
    pub text: Option<String>,
    pub sources: Option<Vec<(Id, Id)>>,
    pub provenance: Option<String>,
    pub links: Option<Vec<Id>>,
    pub keep: Option<Vec<String>>,
    pub cache_key: Option<[u8; 32]>,
    pub keywords: Option<Vec<String>>,
    pub attributes: Option<String>,
    /// JSON naming the file the memory stands for: `type` and `uri`.
    pub media: Option<String>,
    /// Optional tags this version doesn't know, kept so they survive a rewrite.
    pub unknown_optional: Vec<(u16, Vec<u8>)>,
}

fn strings(list: &[String]) -> Vec<u8> {
    let mut v = Vec::new();
    for s in list {
        v.extend_from_slice(&(s.len() as u32).to_le_bytes());
        v.extend_from_slice(s.as_bytes());
    }
    v
}

fn parse_strings(mut v: &[u8]) -> Result<Vec<String>> {
    let mut out = Vec::new();
    while !v.is_empty() {
        if v.len() < 4 {
            return invalid("string list");
        }
        let n = u32_at(v, 0) as usize;
        if n > v.len() - 4 {
            return invalid("string list");
        }
        out.push(utf8(&v[4..4 + n])?);
        v = &v[4 + n..];
    }
    Ok(out)
}

/// Texts shorter than this stay plain: zstd saves too little on them.
const PACK_FROM: usize = 128;
/// No text is larger than a record can be (`max_record_bytes` is at most 64 MiB).
const TEXT_MAX: u64 = 1 << 26;

/// The text as stored: zstd level 1 when that saves at least an eighth of it, else none (plain).
/// The same text gives the same bytes in one build, so `files_holding` can look for them.
pub fn packed_text(t: &str) -> Option<Vec<u8>> {
    if t.len() < PACK_FROM {
        return None;
    }
    let c = zstd::bulk::compress(t.as_bytes(), 1).ok()?;
    (c.len() <= t.len() - t.len() / 8).then_some(c)
}

fn unpacked_text(v: &[u8]) -> Result<String> {
    let n = match zstd::zstd_safe::get_frame_content_size(v) {
        Ok(Some(n)) if n <= TEXT_MAX => n as usize,
        _ => return invalid("text frame size"),
    };
    let out = zstd::bulk::decompress(v, n).or_else(|_| invalid("text frame"))?;
    if out.len() != n {
        return invalid("text frame size");
    }
    utf8(&out)
}

fn utf8(v: &[u8]) -> Result<String> {
    std::str::from_utf8(v).map(str::to_owned).or_else(|_| invalid("utf-8"))
}

fn chunks(v: &[u8], size: usize) -> Result<std::slice::ChunksExact<'_, u8>> {
    if !v.len().is_multiple_of(size) {
        return invalid("list length");
    }
    Ok(v.chunks_exact(size))
}

impl Body {
    pub fn text(text: &str) -> Self {
        Body { text: Some(text.to_owned()), ..Default::default() }
    }

    pub fn encode(&self, out: &mut Vec<u8>) {
        let mut f: Vec<(u16, Vec<u8>)> = Vec::new();
        let mut add = |tag, v: Option<Vec<u8>>| {
            if let Some(v) = v {
                f.push((tag, v));
            }
        };
        match self.text.as_deref().map(|t| (t, packed_text(t))) {
            Some((_, Some(c))) => add(TAG_TEXT_ZSTD, Some(c)),
            Some((t, None)) => add(TAG_TEXT, Some(t.as_bytes().to_vec())),
            None => {}
        }
        add(TAG_SOURCES, self.sources.as_ref().map(|l| l.iter().flat_map(|(m, v)| m.iter().chain(v).copied()).collect()));
        add(TAG_PROVENANCE, self.provenance.as_ref().map(|s| s.as_bytes().to_vec()));
        add(TAG_LINKS, self.links.as_ref().map(|l| l.concat()));
        add(TAG_KEEP, self.keep.as_deref().map(strings));
        add(TAG_CACHE_KEY, self.cache_key.map(|k| k.to_vec()));
        add(TAG_KEYWORDS, self.keywords.as_deref().map(strings));
        add(TAG_ATTRIBUTES, self.attributes.as_ref().map(|s| s.as_bytes().to_vec()));
        add(TAG_MEDIA, self.media.as_ref().map(|s| s.as_bytes().to_vec()));
        f.extend(self.unknown_optional.iter().cloned());
        f.sort_by_key(|(t, _)| *t);
        for (tag, v) in f {
            out.extend_from_slice(&tag.to_le_bytes());
            out.extend_from_slice(&(v.len() as u32).to_le_bytes());
            out.extend_from_slice(&v);
        }
    }

    pub fn decode(b: &[u8]) -> Result<Self> {
        let mut body = Body::default();
        let mut seen: Vec<u16> = Vec::new();
        let mut o = 0;
        while o < b.len() {
            if b.len() - o < 6 {
                return invalid("field header");
            }
            let tag = u16_at(b, o);
            let len = u32_at(b, o + 2) as usize;
            o += 6;
            if len > b.len() - o {
                return invalid("field runs past body");
            }
            let v = &b[o..o + len];
            o += len;
            if seen.contains(&tag) {
                return invalid("duplicate tag");
            }
            seen.push(tag);
            match tag {
                TAG_TEXT | TAG_TEXT_ZSTD if body.text.is_some() => return invalid("two texts"),
                TAG_TEXT => body.text = Some(utf8(v)?),
                TAG_TEXT_ZSTD => body.text = Some(unpacked_text(v)?),
                TAG_SOURCES => body.sources = Some(chunks(v, 32)?.map(|c| (id_at(c, 0), id_at(c, 16))).collect()),
                TAG_PROVENANCE => body.provenance = Some(utf8(v)?),
                TAG_LINKS => body.links = Some(chunks(v, 16)?.map(|c| id_at(c, 0)).collect()),
                TAG_KEEP => body.keep = Some(parse_strings(v)?),
                TAG_CACHE_KEY => body.cache_key = Some(v.try_into().or_else(|_| invalid("cache_key length"))?),
                TAG_KEYWORDS => body.keywords = Some(parse_strings(v)?),
                TAG_ATTRIBUTES => body.attributes = Some(utf8(v)?),
                TAG_MEDIA => body.media = Some(utf8(v)?),
                t if t < FIRST_OPTIONAL_TAG => return Err(FormatError::UnknownCriticalTag(t)),
                t => body.unknown_optional.push((t, v.to_vec())),
            }
        }
        body.unknown_optional.sort_by_key(|(t, _)| *t);
        Ok(body)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn long_texts_are_stored_compressed_and_read_back() {
        let long = "The user moved to Porto in March and prefers green tea in the morning. ".repeat(8);
        for (t, packed) in [("short note", false), (long.as_str(), true), (&"çğüşöı 中文 ".repeat(40)[..], true)] {
            let b = Body::text(t);
            let mut e = Vec::new();
            b.encode(&mut e);
            assert_eq!(u16_at(&e, 0) == TAG_TEXT_ZSTD, packed, "{t}");
            assert!(!packed || e.len() < t.len());
            assert_eq!(Body::decode(&e).unwrap(), b);
        }
    }

    #[test]
    fn a_bad_or_doubled_text_frame_is_refused() {
        let field = |tag: u16, v: &[u8]| [&tag.to_le_bytes()[..], &(v.len() as u32).to_le_bytes(), v].concat();
        let c = packed_text(&"abc ".repeat(100)).unwrap();
        assert!(Body::decode(&[field(TAG_TEXT, b"x"), field(TAG_TEXT_ZSTD, &c)].concat()).is_err(), "two texts");
        let mut e = zstd::stream::Encoder::new(Vec::new(), 1).unwrap();
        e.include_contentsize(false).unwrap();
        std::io::Write::write_all(&mut e, "abc ".repeat(100).as_bytes()).unwrap();
        let no_size = e.finish().unwrap();
        assert!(Body::decode(&field(TAG_TEXT_ZSTD, &no_size)).is_err());
        assert!(Body::decode(&field(TAG_TEXT_ZSTD, &c[..c.len() - 1])).is_err(), "cut short");
        let bad_utf8 = zstd::bulk::compress(&[0xff; 200], 1).unwrap();
        assert!(Body::decode(&field(TAG_TEXT_ZSTD, &bad_utf8)).is_err());
    }
}
