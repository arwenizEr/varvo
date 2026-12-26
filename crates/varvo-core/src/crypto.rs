//! Encryption at rest (SPEC "Encryption at rest"): the wrapped data key, the keys derived from it,
//! and the three ways bytes are sealed: `RCE1` records, archive blocks, and cache pages. Nothing
//! here touches a file; the store calls it where it reads and writes.

use crate::format::Id;
use chacha20poly1305::aead::{Aead, KeyInit, Payload};
use chacha20poly1305::{XChaCha20Poly1305, XNonce};
use zeroize::Zeroizing;

/// Sync word of an encrypted record.
pub const RCE1: &[u8; 4] = b"RCE1";
/// A cache page's plain bytes, and what one takes on disk with its tag.
pub const PAGE_PLAIN: usize = 4080;
pub const PAGE_STORED: usize = 4096;
const TAG: usize = 16;
/// What an `RCE1` frame adds to the plain record it holds: sync, length, nonce, tag and CRC.
pub const RCE1_OVERHEAD: usize = 8 + NONCE + TAG + 4;
const NONCE: usize = 24;

#[derive(Debug, Clone, PartialEq)]
pub enum CryptoError {
    /// The passphrase or outside key doesn't open the wrapped data key.
    WrongKey,
    /// Bytes that fail their tag: damaged, or not made with this store's key.
    Forged,
    Malformed(&'static str),
}

/// How the data key is wrapped (SPEC: `MANIFEST`'s `encryption.kdf`).
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(tag = "name", rename_all = "lowercase")]
pub enum Kdf {
    Argon2id { m_kib: u32, t: u32, p: u32, salt: String },
    External { key_id: String },
}

/// `MANIFEST`'s `encryption` object.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct Encryption {
    pub cipher: String,
    pub kdf: Kdf,
    pub nonce: String,
    pub wrapped_key: String,
}

/// What opens a store: a passphrase, or a 32-byte key from a keychain or KMS.
pub enum Secret<'a> {
    Passphrase(&'a [u8]),
    External(&'a [u8; 32]),
}

/// How a caller gives an encrypted store's key (SPEC "Encryption at rest").
#[derive(Clone, Copy)]
pub enum Key<'a> {
    /// A passphrase, stretched with Argon2id.
    Passphrase(&'a [u8]),
    /// 32 bytes from a keychain or KMS. `id` is written into `MANIFEST` to say which key it is;
    /// it is a name, never the key.
    External { id: &'a str, key: &'a [u8; 32] },
}

impl<'a> Key<'a> {
    pub(crate) fn secret(&self) -> Secret<'a> {
        match *self {
            Key::Passphrase(p) => Secret::Passphrase(p),
            Key::External { key, .. } => Secret::External(key),
        }
    }

    /// How a new wrap of the data key is made: RFC 9106's second option for a passphrase.
    pub(crate) fn kdf(&self) -> Kdf {
        match self {
            Key::Passphrase(_) => Kdf::Argon2id { m_kib: 65_536, t: 3, p: 4, salt: String::new() },
            Key::External { id, .. } => Kdf::External { key_id: (*id).into() },
        }
    }
}

impl std::fmt::Debug for Key<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("Key(..)") // never the secret
    }
}

/// The keys of an open store. Zeroed when dropped.
pub struct Keys {
    data: Zeroizing<[u8; 32]>,
    record: XChaCha20Poly1305,
    store_id: Id,
    /// The labels' first word: "varvo", or "silt" for a store in Silt's format (SPEC "Migrating a Silt store").
    label: &'static str,
    /// The store's decrypted cache pages (SPEC "Encryption at rest", Decrypted pages).
    pub(crate) pages: std::sync::Arc<crate::cachefile::Pages>,
}

impl std::fmt::Debug for Keys {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("Keys(..)") // never the key
    }
}

impl PartialEq for Keys {
    fn eq(&self, o: &Self) -> bool {
        self.store_id == o.store_id && *self.data == *o.data
    }
}
impl Eq for Keys {}

fn random<const N: usize>() -> [u8; N] {
    let mut b = [0u8; N];
    getrandom::fill(&mut b).expect("the system's random source");
    b
}

fn hex(b: &[u8]) -> String {
    b.iter().map(|x| format!("{x:02x}")).collect()
}

fn unhex(s: &str) -> Result<Vec<u8>, CryptoError> {
    if !s.len().is_multiple_of(2) {
        return Err(CryptoError::Malformed("hex"));
    }
    (0..s.len()).step_by(2).map(|i| u8::from_str_radix(&s[i..i + 2], 16).map_err(|_| CryptoError::Malformed("hex"))).collect()
}

fn aad(label: &str, store_id: &Id, extra: &[u8]) -> Vec<u8> {
    [label.as_bytes(), &[0], store_id, extra].concat()
}

/// The key that wraps the data key.
fn wrapping_key(kdf: &Kdf, secret: &Secret) -> Result<Zeroizing<[u8; 32]>, CryptoError> {
    let mut k = Zeroizing::new([0u8; 32]);
    match (kdf, secret) {
        (Kdf::Argon2id { m_kib, t, p, salt }, Secret::Passphrase(pw)) => {
            let params = argon2::Params::new(*m_kib, *t, *p, Some(32)).map_err(|_| CryptoError::Malformed("argon2 parameters"))?;
            argon2::Argon2::new(argon2::Algorithm::Argon2id, argon2::Version::V0x13, params)
                .hash_password_into(pw, &unhex(salt)?, &mut *k)
                .map_err(|_| CryptoError::Malformed("argon2"))?;
        }
        (Kdf::External { .. }, Secret::External(key)) => k.copy_from_slice(&key[..]),
        _ => return Err(CryptoError::WrongKey), // a passphrase for an outside key, or the reverse
    }
    Ok(k)
}

impl Keys {
    /// A new store's keys: a random data key, wrapped as `kdf` says. Argon2id gets a fresh salt.
    pub fn create(store_id: Id, secret: &Secret, kdf: Kdf) -> Result<(Keys, Encryption), CryptoError> {
        let kdf = match kdf {
            Kdf::Argon2id { m_kib, t, p, .. } => Kdf::Argon2id { m_kib, t, p, salt: hex(&random::<16>()) },
            k => k,
        };
        let data = Zeroizing::new(random::<32>());
        let wrap = wrapping_key(&kdf, secret)?;
        let nonce = random::<NONCE>();
        let wrapped = XChaCha20Poly1305::new(&(*wrap).into())
            .encrypt(&XNonce::from(nonce), Payload { msg: &data[..], aad: &aad("varvo.key", &store_id, &[]) })
            .map_err(|_| CryptoError::Malformed("wrap"))?;
        let enc = Encryption { cipher: "xchacha20poly1305".into(), kdf, nonce: hex(&nonce), wrapped_key: hex(&wrapped) };
        Ok((Keys::from_data(data, store_id, "varvo"), enc))
    }

    /// An existing store's keys, unwrapped with its passphrase or outside key.
    pub fn open(store_id: Id, secret: &Secret, enc: &Encryption) -> Result<Keys, CryptoError> {
        Self::open_labelled(store_id, secret, enc, "varvo")
    }

    /// `open` for a store whose labels begin with `label` ("silt": a store in Silt's format).
    pub(crate) fn open_labelled(store_id: Id, secret: &Secret, enc: &Encryption, label: &'static str) -> Result<Keys, CryptoError> {
        if enc.cipher != "xchacha20poly1305" {
            return Err(CryptoError::Malformed("unknown cipher"));
        }
        let wrap = wrapping_key(&enc.kdf, secret)?;
        let nonce: [u8; NONCE] = unhex(&enc.nonce)?.try_into().map_err(|_| CryptoError::Malformed("nonce"))?;
        let data = Zeroizing::new(
            XChaCha20Poly1305::new(&(*wrap).into())
                .decrypt(&XNonce::from(nonce), Payload { msg: &unhex(&enc.wrapped_key)?, aad: &aad(&format!("{label}.key"), &store_id, &[]) })
                .map_err(|_| CryptoError::WrongKey)?,
        );
        let data: [u8; 32] = data.as_slice().try_into().map_err(|_| CryptoError::Malformed("data key"))?;
        Ok(Keys::from_data(Zeroizing::new(data), store_id, label))
    }

    /// The same data key wrapped by a new passphrase or outside key: the store's bytes don't change.
    pub fn rewrap(&self, secret: &Secret, kdf: Kdf) -> Result<Encryption, CryptoError> {
        let kdf = match kdf {
            Kdf::Argon2id { m_kib, t, p, .. } => Kdf::Argon2id { m_kib, t, p, salt: hex(&random::<16>()) },
            k => k,
        };
        let wrap = wrapping_key(&kdf, secret)?;
        let nonce = random::<NONCE>();
        let wrapped = XChaCha20Poly1305::new(&(*wrap).into())
            .encrypt(&XNonce::from(nonce), Payload { msg: &self.data[..], aad: &aad(&format!("{}.key", self.label), &self.store_id, &[]) })
            .map_err(|_| CryptoError::Malformed("wrap"))?;
        Ok(Encryption { cipher: "xchacha20poly1305".into(), kdf, nonce: hex(&nonce), wrapped_key: hex(&wrapped) })
    }

    fn from_data(data: Zeroizing<[u8; 32]>, store_id: Id, label: &'static str) -> Keys {
        let record = XChaCha20Poly1305::new(&(*derive(&data, &store_id, format!("{label}.record").as_bytes())).into());
        Keys { data, record, store_id, label, pages: Default::default() }
    }

    /// The same data key under other labels: a Silt store's keys made Varvo's, for `migrate`.
    pub(crate) fn relabelled(&self, label: &'static str) -> Keys {
        Keys::from_data(self.data.clone(), self.store_id, label)
    }

    /// The cipher for one cache file, by its path relative to the store.
    pub fn page_key(&self, path: &str) -> PageCipher {
        let info = [format!("{}.page", self.label).as_bytes(), &[0], path.as_bytes()].concat();
        PageCipher { aead: XChaCha20Poly1305::new(&(*derive(&self.data, &self.store_id, &info)).into()), store_id: self.store_id, label: self.label }
    }

    /// A plain record, as `RCE1` bytes padded to 8 (SPEC "Encryption at rest").
    pub fn seal_record(&self, plain: &[u8]) -> Vec<u8> {
        let nonce = random::<NONCE>();
        let ct = self.record.encrypt(&XNonce::from(nonce), Payload { msg: plain, aad: &aad(&format!("{}.record", self.label), &self.store_id, &[]) }).expect("a record fits");
        let len = 8 + NONCE + ct.len() + 4;
        let mut out = Vec::with_capacity(len.div_ceil(8) * 8);
        out.extend_from_slice(RCE1);
        out.extend_from_slice(&(len as u32).to_le_bytes());
        out.extend_from_slice(&nonce);
        out.extend_from_slice(&ct);
        let crc = crc32c::crc32c(&out);
        out.extend_from_slice(&crc.to_le_bytes());
        out.resize(len.div_ceil(8) * 8, 0);
        out
    }

    /// The plain record inside `RCE1` bytes (padding allowed after it).
    pub fn open_record(&self, b: &[u8]) -> Result<Vec<u8>, CryptoError> {
        let len = rce1_len(b).ok_or(CryptoError::Malformed("RCE1 frame"))?;
        let nonce: [u8; NONCE] = b[8..8 + NONCE].try_into().unwrap();
        self.record
            .decrypt(&XNonce::from(nonce), Payload { msg: &b[8 + NONCE..len - 4], aad: &aad(&format!("{}.record", self.label), &self.store_id, &[]) })
            .map_err(|_| CryptoError::Forged)
    }

    /// An archive block's compressed bytes, sealed: the nonce, then the ciphertext and tag.
    pub fn seal_block(&self, compressed: &[u8]) -> Vec<u8> {
        let nonce = random::<NONCE>();
        let ct = self.record.encrypt(&XNonce::from(nonce), Payload { msg: compressed, aad: &aad(&format!("{}.block", self.label), &self.store_id, &[]) }).expect("a block fits");
        [nonce.as_slice(), &ct].concat()
    }

    pub fn open_block(&self, sealed: &[u8]) -> Result<Vec<u8>, CryptoError> {
        if sealed.len() < NONCE + TAG {
            return Err(CryptoError::Malformed("sealed block"));
        }
        let nonce: [u8; NONCE] = sealed[..NONCE].try_into().unwrap();
        self.record.decrypt(&XNonce::from(nonce), Payload { msg: &sealed[NONCE..], aad: &aad(&format!("{}.block", self.label), &self.store_id, &[]) }).map_err(|_| CryptoError::Forged)
    }
}

/// HKDF-SHA-256 of the data key, salted with the store id.
fn derive(data: &[u8; 32], store_id: &Id, info: &[u8]) -> Zeroizing<[u8; 32]> {
    let mut k = Zeroizing::new([0u8; 32]);
    hkdf::Hkdf::<sha2::Sha256>::new(Some(store_id), data).expand(info, &mut *k).expect("32 bytes is a valid length");
    k
}

/// The length of the `RCE1` record at the start of `b`, before padding, if its sync, length and
/// CRC hold: the torn-write rule's check, made without the key.
pub fn rce1_len(b: &[u8]) -> Option<usize> {
    if b.len() < 8 + NONCE + TAG + 4 || &b[..4] != RCE1 {
        return None;
    }
    let len = u32::from_le_bytes(b[4..8].try_into().unwrap()) as usize;
    if len < 8 + NONCE + TAG + 4 || len > b.len() {
        return None;
    }
    (crc32c::crc32c(&b[..len - 4]) == u32::from_le_bytes(b[len - 4..len].try_into().unwrap())).then_some(len)
}

/// One cache file's page cipher (SPEC "Encryption at rest", Caches).
pub struct PageCipher {
    aead: XChaCha20Poly1305,
    store_id: Id,
    label: &'static str,
}

impl PageCipher {
    fn nonce(salt: &[u8; 16], page: u64) -> XNonce {
        let mut n = [0u8; NONCE];
        n[..16].copy_from_slice(salt);
        n[16..].copy_from_slice(&page.to_le_bytes());
        XNonce::from(n)
    }

    /// A plain cache file as stored: its 40-byte header as given (the caller sets the encrypted
    /// bit), a new random salt, then the rest in sealed pages.
    pub fn seal_file(&self, plain: &[u8]) -> Vec<u8> {
        let salt = random::<16>();
        let mut out = Vec::with_capacity(plain.len() + 16 + (plain.len() / PAGE_PLAIN + 1) * TAG);
        out.extend_from_slice(&plain[..40.min(plain.len())]);
        out.extend_from_slice(&salt);
        for (i, page) in plain.get(40..).unwrap_or(&[]).chunks(PAGE_PLAIN).enumerate() {
            let ad = aad(&format!("{}.page", self.label), &self.store_id, &(i as u64).to_le_bytes());
            out.extend(self.aead.encrypt(&Self::nonce(&salt, i as u64), Payload { msg: page, aad: &ad }).expect("a page fits"));
        }
        out
    }

    /// The plain file back, whole.
    pub fn open_file(&self, stored: &[u8]) -> Result<Vec<u8>, CryptoError> {
        if stored.len() < 56 {
            return Err(CryptoError::Malformed("encrypted cache too short"));
        }
        let salt: [u8; 16] = stored[40..56].try_into().unwrap();
        let mut out = stored[..40].to_vec();
        for (i, page) in stored[56..].chunks(PAGE_STORED).enumerate() {
            let ad = aad(&format!("{}.page", self.label), &self.store_id, &(i as u64).to_le_bytes());
            out.extend(self.aead.decrypt(&Self::nonce(&salt, i as u64), Payload { msg: page, aad: &ad }).map_err(|_| CryptoError::Forged)?);
        }
        Ok(out)
    }

    /// Page `p` of a file whose salt is `salt`, from its stored bytes (`PAGE_STORED`, or fewer for
    /// the last page).
    pub fn open_page(&self, salt: &[u8; 16], p: u64, stored: &[u8]) -> Result<Vec<u8>, CryptoError> {
        let ad = aad(&format!("{}.page", self.label), &self.store_id, &p.to_le_bytes());
        self.aead.decrypt(&Self::nonce(salt, p), Payload { msg: stored, aad: &ad }).map_err(|_| CryptoError::Forged)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const STORE: Id = [7; 16];
    // test-strength Argon2 parameters: real stores use far more memory
    fn kdf() -> Kdf {
        Kdf::Argon2id { m_kib: 256, t: 1, p: 1, salt: String::new() }
    }

    #[test]
    fn the_data_key_opens_only_with_its_secret_and_rewraps() {
        let (keys, enc) = Keys::create(STORE, &Secret::Passphrase(b"correct horse"), kdf()).unwrap();
        let sealed = keys.seal_record(b"a plain record's bytes");
        let again = Keys::open(STORE, &Secret::Passphrase(b"correct horse"), &enc).unwrap();
        assert_eq!(again.open_record(&sealed).unwrap(), b"a plain record's bytes");
        assert!(matches!(Keys::open(STORE, &Secret::Passphrase(b"wrong"), &enc), Err(CryptoError::WrongKey)));
        assert!(matches!(Keys::open([8; 16], &Secret::Passphrase(b"correct horse"), &enc), Err(CryptoError::WrongKey)), "another store's id");
        let ext = [9u8; 32];
        let enc2 = again.rewrap(&Secret::External(&ext), Kdf::External { key_id: "kms:varvo".into() }).unwrap();
        let third = Keys::open(STORE, &Secret::External(&ext), &enc2).unwrap();
        assert_eq!(third.open_record(&sealed).unwrap(), b"a plain record's bytes", "rewrapping keeps the data key");
        assert!(matches!(Keys::open(STORE, &Secret::Passphrase(b"correct horse"), &enc2), Err(CryptoError::WrongKey)));
        // the wrapped form in MANIFEST round-trips as JSON
        let j = serde_json::to_string(&enc).unwrap();
        assert_eq!(serde_json::from_str::<Encryption>(&j).unwrap(), enc);
        assert!(j.contains("\"name\":\"argon2id\""), "{j}");
    }

    #[test]
    fn records_and_blocks_are_sealed_and_any_change_is_caught() {
        let (keys, _) = Keys::create(STORE, &Secret::External(&[1; 32]), Kdf::External { key_id: "k".into() }).unwrap();
        let plain = vec![0xabu8; 100];
        let s = keys.seal_record(&plain);
        assert_eq!(s.len() % 8, 0);
        assert_eq!(rce1_len(&s), Some(8 + 24 + 100 + 16 + 4), "framed without the key");
        assert_ne!(keys.seal_record(&plain), s, "a fresh nonce each time");
        for i in 0..rce1_len(&s).unwrap() {
            let mut t = s.clone();
            t[i] ^= 1;
            assert!(rce1_len(&t).is_none() || keys.open_record(&t).is_err(), "byte {i}");
        }
        // with the CRC fixed, a changed ciphertext still fails its tag
        let mut t = s.clone();
        t[40] ^= 1;
        let n = rce1_len(&s).unwrap();
        let c = crc32c::crc32c(&t[..n - 4]);
        t[n - 4..n].copy_from_slice(&c.to_le_bytes());
        assert_eq!(keys.open_record(&t), Err(CryptoError::Forged));
        let (other, _) = Keys::create(STORE, &Secret::External(&[2; 32]), Kdf::External { key_id: "k".into() }).unwrap();
        assert_eq!(other.open_record(&s), Err(CryptoError::Forged), "another key");
        let b = keys.seal_block(b"zstd frame");
        assert_eq!(keys.open_block(&b).unwrap(), b"zstd frame");
        assert!(other.open_block(&b).is_err());
    }

    #[test]
    fn cache_pages_read_back_whole_or_in_pieces() {
        let (keys, _) = Keys::create(STORE, &Secret::External(&[3; 32]), Kdf::External { key_id: "k".into() }).unwrap();
        let pc = keys.page_key("clusters/c00000001/cache.vv");
        let plain: Vec<u8> = (0..40 + 3 * PAGE_PLAIN + 123).map(|i| (i * 31 % 251) as u8).collect();
        let stored = pc.seal_file(&plain);
        assert_eq!(stored.len(), 40 + 16 + 3 * PAGE_STORED + 123 + 16);
        assert_eq!(pc.open_file(&stored).unwrap(), plain);
        let salt: [u8; 16] = stored[40..56].try_into().unwrap();
        for p in 0..4u64 {
            let page = &stored[56 + p as usize * PAGE_STORED..(56 + (p as usize + 1) * PAGE_STORED).min(stored.len())];
            let want = &plain[40 + p as usize * PAGE_PLAIN..(40 + (p as usize + 1) * PAGE_PLAIN).min(plain.len())];
            assert_eq!(pc.open_page(&salt, p, page).unwrap(), want, "page {p}");
            assert!(pc.open_page(&salt, p + 1, page).is_err(), "a page is bound to its number");
        }
        assert!(keys.page_key("words.vv").open_file(&stored).is_err(), "another file's key");
        let mut swapped = stored.clone();
        let (a, b) = (56..56 + PAGE_STORED, 56 + PAGE_STORED..56 + 2 * PAGE_STORED);
        let first = swapped[a.clone()].to_vec();
        swapped.copy_within(b.clone(), a.start);
        swapped[b].copy_from_slice(&first);
        assert!(pc.open_file(&swapped).is_err(), "pages can't be reordered");
    }
}
