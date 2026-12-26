//! Varvo's C ABI (`include/varvo.h`): a store handle, writes, recall and housekeeping for any
//! language with a C foreign-function interface. Every pointer in is checked for NULL and every
//! string for UTF-8; a failure sets a per-thread message and returns -1 (or NULL).

use varvo_core::format::new_id;
use varvo_core::{Keep, Manifest, NewMemory, RecallOpts, Store};
use std::cell::RefCell;
use std::ffi::{c_char, CStr, CString};
use std::path::Path;
use std::ptr;

thread_local!(static LAST: RefCell<Option<CString>> = const { RefCell::new(None) });

/// A store, as C sees it.
pub struct VarvoStore(Store);

#[repr(C)]
pub struct VarvoHit {
    pub id: [u8; 16],
    pub text: *const c_char,
    pub score: f64,
    pub trust: u8,
    pub level: u8,
}

#[repr(C)]
pub struct VarvoHits {
    pub hits: *mut VarvoHit,
    pub len: usize,
}

fn fail<T>(why: impl std::fmt::Display, out: T) -> T {
    LAST.with(|l| *l.borrow_mut() = CString::new(why.to_string().replace('\0', " ")).ok());
    out
}

fn ok() {
    LAST.with(|l| *l.borrow_mut() = None);
}

/// A borrowed UTF-8 string from C, or why not.
unsafe fn text<'a>(p: *const c_char, what: &str) -> Result<&'a str, String> {
    if p.is_null() {
        return Err(format!("{what} is NULL"));
    }
    unsafe { CStr::from_ptr(p) }.to_str().map_err(|_| format!("{what} is not UTF-8"))
}

unsafe fn floats<'a>(p: *const f32, n: usize) -> Result<&'a [f32], String> {
    if p.is_null() {
        return Err("embedding is NULL".into());
    }
    Ok(unsafe { std::slice::from_raw_parts(p, n) })
}

fn boxed(r: Result<Store, String>) -> *mut VarvoStore {
    match r {
        Ok(s) => {
            ok();
            Box::into_raw(Box::new(VarvoStore(s)))
        }
        Err(e) => fail(e, ptr::null_mut()),
    }
}

/// The key a caller gives: a passphrase (NUL-terminated) or 32 bytes named `key_id`, exactly one.
enum CKey {
    Pass(zeroize::Zeroizing<Vec<u8>>),
    Ext(String, zeroize::Zeroizing<[u8; 32]>),
}

impl CKey {
    fn key(&self) -> varvo_core::Key<'_> {
        match self {
            CKey::Pass(p) => varvo_core::Key::Passphrase(p),
            CKey::Ext(id, k) => varvo_core::Key::External { id, key: k },
        }
    }
}

/// # Safety
/// `passphrase` is NULL or NUL-terminated; `key` is NULL or 32 readable bytes; `key_id` is NULL
/// or NUL-terminated.
unsafe fn c_key(passphrase: *const c_char, key: *const u8, key_id: *const c_char) -> Result<CKey, String> {
    match (passphrase.is_null(), key.is_null()) {
        (false, true) => Ok(CKey::Pass(zeroize::Zeroizing::new(unsafe { CStr::from_ptr(passphrase) }.to_bytes().to_vec()))),
        (true, false) => {
            let mut k = zeroize::Zeroizing::new([0u8; 32]);
            k.copy_from_slice(unsafe { std::slice::from_raw_parts(key, 32) });
            let id = if key_id.is_null() { "external".to_string() } else { unsafe { text(key_id, "key_id") }?.to_string() };
            Ok(CKey::Ext(id, k))
        }
        _ => Err("give a passphrase or a key, exactly one".into()),
    }
}

fn status(r: Result<(), String>) -> i32 {
    match r {
        Ok(()) => {
            ok();
            0
        }
        Err(e) => fail(e, -1),
    }
}

/// # Safety
/// `path` and `model_id` are NUL-terminated strings.
#[no_mangle]
pub unsafe extern "C" fn varvo_create(path: *const c_char, model_id: *const c_char, dims: u16) -> *mut VarvoStore {
    boxed((|| {
        let (p, m) = unsafe { (text(path, "path")?, text(model_id, "model_id")?) };
        Store::create(Path::new(p), &Manifest::new(m, dims, new_id(), varvo_core::store::now_micros())).map_err(|e| e.to_string())
    })())
}

/// # Safety
/// `path` is a NUL-terminated string.
#[no_mangle]
pub unsafe extern "C" fn varvo_open(path: *const c_char) -> *mut VarvoStore {
    boxed(unsafe { text(path, "path") }.and_then(|p| Store::open(Path::new(p)).map_err(|e| e.to_string())))
}

/// # Safety
/// `path` is a NUL-terminated string.
#[no_mangle]
pub unsafe extern "C" fn varvo_join(path: *const c_char) -> *mut VarvoStore {
    boxed(unsafe { text(path, "path") }.and_then(|p| Store::join(Path::new(p)).map_err(|e| e.to_string())))
}

/// # Safety
/// `path` and `model_id` are NUL-terminated; the key as for `c_key`.
#[no_mangle]
pub unsafe extern "C" fn varvo_create_encrypted(path: *const c_char, model_id: *const c_char, dims: u16, passphrase: *const c_char, key: *const u8, key_id: *const c_char) -> *mut VarvoStore {
    boxed((|| {
        let (p, m, k) = unsafe { (text(path, "path")?, text(model_id, "model_id")?, c_key(passphrase, key, key_id)?) };
        Store::create_encrypted(Path::new(p), &Manifest::new(m, dims, new_id(), varvo_core::store::now_micros()), k.key()).map_err(|e| e.to_string())
    })())
}

/// # Safety
/// `path` is NUL-terminated; the key as for `c_key` (no `key_id`).
#[no_mangle]
pub unsafe extern "C" fn varvo_open_with_key(path: *const c_char, passphrase: *const c_char, key: *const u8) -> *mut VarvoStore {
    boxed((|| {
        let (p, k) = unsafe { (text(path, "path")?, c_key(passphrase, key, ptr::null())?) };
        Store::open_with_key(Path::new(p), k.key()).map_err(|e| e.to_string())
    })())
}

/// # Safety
/// As for `varvo_open_with_key`.
#[no_mangle]
pub unsafe extern "C" fn varvo_join_with_key(path: *const c_char, passphrase: *const c_char, key: *const u8) -> *mut VarvoStore {
    boxed((|| {
        let (p, k) = unsafe { (text(path, "path")?, c_key(passphrase, key, ptr::null())?) };
        Store::join_with_key(Path::new(p), k.key()).map_err(|e| e.to_string())
    })())
}

/// # Safety
/// `path` is NUL-terminated; each key as for `c_key`.
#[no_mangle]
pub unsafe extern "C" fn varvo_change_key(path: *const c_char, passphrase: *const c_char, key: *const u8, new_passphrase: *const c_char, new_key: *const u8, new_key_id: *const c_char) -> i32 {
    status((|| {
        let (p, old, new) = unsafe { (text(path, "path")?, c_key(passphrase, key, ptr::null())?, c_key(new_passphrase, new_key, new_key_id)?) };
        Store::change_key(Path::new(p), old.key(), new.key()).map_err(|e| e.to_string())
    })())
}

/// # Safety
/// `path` and `to` are NUL-terminated; the key as for `c_key`.
#[no_mangle]
pub unsafe extern "C" fn varvo_encrypt_into(path: *const c_char, to: *const c_char, passphrase: *const c_char, key: *const u8, key_id: *const c_char) -> i32 {
    status((|| {
        let (p, t, k) = unsafe { (text(path, "path")?, text(to, "to")?, c_key(passphrase, key, key_id)?) };
        Store::encrypt_into(Path::new(p), Path::new(t), k.key()).map(|_| ()).map_err(|e| e.to_string())
    })())
}

/// # Safety
/// `path` and `to` are NUL-terminated; for a plain store both key arguments are NULL, else as for
/// `c_key`.
#[no_mangle]
pub unsafe extern "C" fn varvo_migrate(path: *const c_char, to: *const c_char, passphrase: *const c_char, key: *const u8) -> i32 {
    status((|| {
        let (p, t) = unsafe { (text(path, "path")?, text(to, "to")?) };
        let k = if passphrase.is_null() && key.is_null() { None } else { Some(unsafe { c_key(passphrase, key, std::ptr::null()) }?) };
        Store::migrate(Path::new(p), Path::new(t), k.as_ref().map(|k| k.key())).map(|_| ()).map_err(|e| e.to_string())
    })())
}

/// # Safety
/// `store` is a live store; `id` is 16 readable bytes.
#[no_mangle]
pub unsafe extern "C" fn varvo_current_text(store: *mut VarvoStore, id: *const u8) -> *mut c_char {
    if store.is_null() || id.is_null() {
        return fail("store or id is NULL", ptr::null_mut());
    }
    let id: [u8; 16] = unsafe { std::slice::from_raw_parts(id, 16) }.try_into().unwrap();
    match unsafe { &*store }.0.current(id) {
        Ok(Some((_, _, v))) => {
            ok();
            CString::new(v.body.text.unwrap_or_default().replace('\0', " ")).map(CString::into_raw).unwrap_or(ptr::null_mut())
        }
        Ok(None) => fail("no such memory", ptr::null_mut()),
        Err(e) => fail(e.to_string(), ptr::null_mut()),
    }
}

/// # Safety
/// `s` came from varvo_current_text, or is NULL, and is not used again.
#[no_mangle]
pub unsafe extern "C" fn varvo_string_free(s: *mut c_char) {
    if !s.is_null() {
        drop(unsafe { CString::from_raw(s) });
    }
}

/// # Safety
/// `store` came from varvo_create, varvo_open or varvo_join and is not used again.
#[no_mangle]
pub unsafe extern "C" fn varvo_close(store: *mut VarvoStore) -> i32 {
    if store.is_null() {
        ok();
        return 0;
    }
    match unsafe { Box::from_raw(store) }.0.close() {
        Ok(()) => {
            ok();
            0
        }
        Err(e) => fail(e.to_string(), -1),
    }
}

/// # Safety
/// `store` is live; `text_` and `provenance` are NUL-terminated; `embedding` holds `dims` floats;
/// `out_id` has room for 16 bytes (or is NULL).
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn varvo_write(store: *mut VarvoStore, text_: *const c_char, embedding: *const f32, dims: usize, trust: u8, source_kind: u8, provenance: *const c_char, out_id: *mut u8) -> i32 {
    let Some(s) = (unsafe { store.as_ref() }) else { return fail("store is NULL", -1) };
    let r = (|| {
        let m = NewMemory {
            text: unsafe { text(text_, "text") }?.into(),
            embedding: unsafe { floats(embedding, dims) }?.to_vec(),
            trust,
            source_kind,
            provenance: unsafe { text(provenance, "provenance") }?.into(),
            ..Default::default()
        };
        let (id, _pending) = s.0.write(&m).map_err(|e| e.to_string())?;
        Ok::<_, String>(id)
    })();
    match r {
        Ok(id) => {
            if !out_id.is_null() {
                unsafe { ptr::copy_nonoverlapping(id.as_ptr(), out_id, 16) };
            }
            ok();
            0
        }
        Err(e) => fail(e, -1),
    }
}

/// # Safety
/// `store` is live.
#[no_mangle]
pub unsafe extern "C" fn varvo_flush(store: *mut VarvoStore) -> i32 {
    let Some(s) = (unsafe { store.as_ref() }) else { return fail("store is NULL", -1) };
    match s.0.flush() {
        Ok(()) => {
            ok();
            0
        }
        Err(e) => fail(e.to_string(), -1),
    }
}

/// # Safety
/// `store` is live; `text_` is NUL-terminated; `embedding` holds `dims` floats.
#[no_mangle]
pub unsafe extern "C" fn varvo_recall(store: *mut VarvoStore, text_: *const c_char, embedding: *const f32, dims: usize, k: usize) -> *mut VarvoHits {
    let Some(s) = (unsafe { store.as_ref() }) else { return fail("store is NULL", ptr::null_mut()) };
    let r = (|| {
        let (t, e) = unsafe { (text(text_, "text")?, floats(embedding, dims)?) };
        s.0.recall(t, e, RecallOpts { k, probe: None, meaning_weight: None }).map_err(|e| e.to_string())
    })();
    let hits = match r {
        Ok(h) => h,
        Err(e) => return fail(e, ptr::null_mut()),
    };
    let mut out: Vec<VarvoHit> = hits
        .into_iter()
        .map(|h| VarvoHit { id: h.memory_id, text: CString::new(h.text.replace('\0', " ")).unwrap().into_raw(), score: h.score, trust: h.trust, level: h.level })
        .collect();
    out.shrink_to_fit();
    let (len, p) = (out.len(), out.as_mut_ptr());
    std::mem::forget(out);
    ok();
    Box::into_raw(Box::new(VarvoHits { hits: p, len }))
}

/// # Safety
/// `hits` came from varvo_recall and is not used again. NULL is allowed.
#[no_mangle]
pub unsafe extern "C" fn varvo_hits_free(hits: *mut VarvoHits) {
    if hits.is_null() {
        return;
    }
    let h = unsafe { Box::from_raw(hits) };
    for x in unsafe { Vec::from_raw_parts(h.hits, h.len, h.len) } {
        drop(unsafe { CString::from_raw(x.text as *mut c_char) });
    }
}

/// # Safety
/// `store` is live; `id` points at 16 bytes.
#[no_mangle]
pub unsafe extern "C" fn varvo_delete(store: *mut VarvoStore, id: *const u8) -> i32 {
    let Some(s) = (unsafe { store.as_ref() }) else { return fail("store is NULL", -1) };
    if id.is_null() {
        return fail("id is NULL", -1);
    }
    let mut m = [0u8; 16];
    unsafe { ptr::copy_nonoverlapping(id, m.as_mut_ptr(), 16) };
    match s.0.delete(m) {
        Ok(()) => {
            ok();
            0
        }
        Err(e) => fail(e.to_string(), -1),
    }
}

/// # Safety
/// `store` is a live store.
#[no_mangle]
pub unsafe extern "C" fn varvo_sleep_dialogue(store: *mut VarvoStore) -> i32 {
    let Some(s) = (unsafe { store.as_ref() }) else { return fail("store is NULL", -1) };
    status(s.0.sleep(&varvo_core::Dialogue::default()).map(|_| ()).map_err(|e| e.to_string()))
}

/// # Safety
/// `store` is a live store; `user` is NUL-terminated: the role whose words are kept.
#[no_mangle]
pub unsafe extern "C" fn varvo_sleep_dialogue_as(store: *mut VarvoStore, user: *const c_char) -> i32 {
    let Some(s) = (unsafe { store.as_ref() }) else { return fail("store is NULL", -1) };
    status((|| {
        let user = unsafe { text(user, "user") }?.to_owned();
        s.0.sleep(&varvo_core::Dialogue { user }).map(|_| ()).map_err(|e| e.to_string())
    })())
}

/// # Safety
/// `store` is live.
#[no_mangle]
pub unsafe extern "C" fn varvo_sleep(store: *mut VarvoStore) -> i32 {
    let Some(s) = (unsafe { store.as_ref() }) else { return fail("store is NULL", -1) };
    match s.0.sleep(&Keep) {
        Ok(_) => {
            ok();
            0
        }
        Err(e) => fail(e.to_string(), -1),
    }
}

/// Why the last call on this thread failed, or NULL. Valid until the next call on this thread.
#[no_mangle]
pub extern "C" fn varvo_last_error() -> *const c_char {
    LAST.with(|l| l.borrow().as_ref().map_or(ptr::null(), |c| c.as_ptr()))
}


fn owned_string(s: String) -> *mut c_char {
    CString::new(s.replace('\0', " ")).map(CString::into_raw).unwrap_or(ptr::null_mut())
}

unsafe fn id16(p: *const u8) -> Option<[u8; 16]> {
    (!p.is_null()).then(|| unsafe { std::slice::from_raw_parts(p, 16) }.try_into().unwrap())
}

/// # Safety
/// `store` is a live store; `dir` is NUL-terminated.
#[no_mangle]
pub unsafe extern "C" fn varvo_snapshot(store: *mut VarvoStore, dir: *const c_char) -> i32 {
    let Some(s) = (unsafe { store.as_ref() }) else { return fail("store is NULL", -1) };
    status(unsafe { text(dir, "dir") }.and_then(|d| s.0.snapshot(Path::new(d)).map(|_| ()).map_err(|e| e.to_string())))
}

fn facts_json(facts: Vec<(String, varvo_core::format::VersionRecord)>) -> String {
    serde_json::Value::Array(facts.into_iter().map(|(k, v)| serde_json::json!({"key": k, "text": v.body.text.unwrap_or_default(), "id": hex(&v.memory_id)})).collect()).to_string()
}

/// # Safety
/// `store` is a live store; strings NUL-terminated; `embedding` holds `dims` floats; `out_id` is
/// NULL or 16 writable bytes; `out_what` is NULL or writable.
#[no_mangle]
pub unsafe extern "C" fn varvo_write_keyed(store: *mut VarvoStore, key: *const c_char, text_: *const c_char, embedding: *const f32, dims: usize, trust: u8, out_id: *mut u8, out_what: *mut i32) -> i32 {
    let Some(s) = (unsafe { store.as_ref() }) else { return fail("store is NULL", -1) };
    let r = (|| {
        let (k, t, e) = unsafe { (text(key, "key")?, text(text_, "text")?, floats(embedding, dims)?) };
        let m = NewMemory { text: t.into(), embedding: e.to_vec(), trust, provenance: r#"{"origin":"c"}"#.into(), ..Default::default() };
        s.0.write_keyed(k, &m).map_err(|e| e.to_string())
    })();
    match r {
        Ok((id, what)) => {
            if !out_id.is_null() {
                unsafe { std::slice::from_raw_parts_mut(out_id, 16) }.copy_from_slice(&id);
            }
            if let Some(w) = unsafe { out_what.as_mut() } {
                *w = match what {
                    varvo_core::Keyed::Written => 0,
                    varvo_core::Keyed::Seen => 1,
                    varvo_core::Keyed::Replaced => 2,
                    varvo_core::Keyed::Noted => 3,
                };
            }
            ok();
            0
        }
        Err(e) => fail(e, -1),
    }
}

/// # Safety
/// `store` is a live store; `subject` is NUL-terminated.
#[no_mangle]
pub unsafe extern "C" fn varvo_facts_about_json(store: *mut VarvoStore, subject: *const c_char) -> *mut c_char {
    let Some(s) = (unsafe { store.as_ref() }) else { return fail("store is NULL", std::ptr::null_mut()) };
    match unsafe { text(subject, "subject") }.and_then(|x| s.0.facts_about(x).map_err(|e| e.to_string())) {
        Ok(f) => owned_string(facts_json(f)),
        Err(e) => fail(e, std::ptr::null_mut()),
    }
}

/// # Safety
/// `store` is a live store; `texts` holds `n` NUL-terminated strings.
#[no_mangle]
pub unsafe extern "C" fn varvo_facts_named_in_json(store: *mut VarvoStore, texts: *const *const c_char, n: usize, hops: u32) -> *mut c_char {
    let Some(s) = (unsafe { store.as_ref() }) else { return fail("store is NULL", std::ptr::null_mut()) };
    let r = (|| {
        if texts.is_null() && n > 0 {
            return Err("texts is NULL".to_string());
        }
        let list: Vec<String> = (0..n).map(|i| unsafe { text(*texts.add(i), "text") }.map(str::to_owned)).collect::<Result<_, _>>()?;
        s.0.facts_named_in(&list, hops as usize).map_err(|e| e.to_string())
    })();
    match r {
        Ok(f) => owned_string(facts_json(f)),
        Err(e) => fail(e, std::ptr::null_mut()),
    }
}

/// # Safety
/// `store` is a live store; `folder` is NUL-terminated.
#[no_mangle]
pub unsafe extern "C" fn varvo_set_cold_folder(store: *mut VarvoStore, folder: *const c_char) -> i32 {
    let Some(s) = (unsafe { store.as_ref() }) else { return fail("store is NULL", -1) };
    status(unsafe { text(folder, "folder") }.and_then(|f| s.0.set_cold_archive(std::sync::Arc::new(varvo_core::ColdFolder(f.into()))).map_err(|e| e.to_string())))
}

/// A cold archive of the program's own (`varvo.h`, `VarvoCold`).
#[repr(C)]
#[derive(Clone, Copy)]
pub struct VarvoCold {
    pub user: *mut std::ffi::c_void,
    pub put: Option<unsafe extern "C" fn(*mut std::ffi::c_void, *const c_char, *const u8, usize, *mut c_char, usize) -> i32>,
    pub get: Option<unsafe extern "C" fn(*mut std::ffi::c_void, *const c_char, *mut u8, usize) -> usize>,
    pub remove: Option<unsafe extern "C" fn(*mut std::ffi::c_void, *const c_char) -> i32>,
}

struct CCold(VarvoCold);
// the program promises (varvo.h) its callbacks may be called from any thread that calls into the store
unsafe impl Send for CCold {}
unsafe impl Sync for CCold {}

fn c_text(s: &str) -> std::io::Result<CString> {
    CString::new(s).map_err(|_| std::io::Error::other("a NUL inside"))
}

impl varvo_core::ColdArchive for CCold {
    fn put(&self, name: &str, bytes: &[u8]) -> std::io::Result<String> {
        let (n, mut out) = (c_text(name)?, vec![0u8; 4096]);
        if unsafe { (self.0.put.unwrap())(self.0.user, n.as_ptr(), bytes.as_ptr(), bytes.len(), out.as_mut_ptr() as *mut c_char, out.len() - 1) } != 0 {
            return Err(std::io::Error::other(format!("put {name} failed")));
        }
        let end = out.iter().position(|b| *b == 0).unwrap_or(out.len());
        Ok(String::from_utf8_lossy(&out[..end]).into_owned())
    }
    fn get(&self, location: &str) -> std::io::Result<Vec<u8>> {
        let l = c_text(location)?;
        let mut buf = Vec::new();
        loop {
            let n = unsafe { (self.0.get.unwrap())(self.0.user, l.as_ptr(), buf.as_mut_ptr(), buf.len()) };
            if n == usize::MAX {
                return Err(std::io::Error::other(format!("get {location} failed")));
            }
            if n <= buf.len() {
                buf.truncate(n);
                return Ok(buf);
            }
            buf = vec![0u8; n]; // too small: again with the size it said
        }
    }
    fn remove(&self, location: &str) -> std::io::Result<()> {
        let l = c_text(location)?;
        match unsafe { (self.0.remove.unwrap())(self.0.user, l.as_ptr()) } {
            0 => Ok(()),
            _ => Err(std::io::Error::other(format!("remove {location} failed"))),
        }
    }
}

fn c_cold(cold: *const VarvoCold) -> Result<std::sync::Arc<dyn varvo_core::ColdArchive>, String> {
    let c = unsafe { cold.as_ref() }.ok_or("cold is NULL")?;
    if c.put.is_none() || c.get.is_none() || c.remove.is_none() {
        return Err("put, get and remove are all needed".into());
    }
    Ok(std::sync::Arc::new(CCold(*c)))
}

/// # Safety
/// `store` is a live store; `cold`'s callbacks and `user` stay valid while any store uses them.
#[no_mangle]
pub unsafe extern "C" fn varvo_set_cold_archive(store: *mut VarvoStore, cold: *const VarvoCold) -> i32 {
    let Some(s) = (unsafe { store.as_ref() }) else { return fail("store is NULL", -1) };
    status(c_cold(cold).and_then(|c| s.0.set_cold_archive(c).map_err(|e| e.to_string())))
}

/// # Safety
/// `cold` is NULL, or its callbacks and `user` stay valid while any store uses them.
#[no_mangle]
pub unsafe extern "C" fn varvo_set_default_cold_archive(cold: *const VarvoCold) -> i32 {
    if cold.is_null() {
        varvo_core::cold::set_default(None);
        return 0;
    }
    status(c_cold(cold).map(|c| varvo_core::cold::set_default(Some(c))))
}

/// # Safety
/// `folder` is NULL or NUL-terminated.
#[no_mangle]
pub unsafe extern "C" fn varvo_set_default_cold_folder(folder: *const c_char) -> i32 {
    if folder.is_null() {
        varvo_core::cold::set_default(None);
        return 0;
    }
    status(unsafe { text(folder, "folder") }.map(|f| varvo_core::cold::set_default(Some(std::sync::Arc::new(varvo_core::ColdFolder(f.into()))))))
}

/// # Safety
/// `store` is a live store; `files` is NULL or writable.
#[no_mangle]
pub unsafe extern "C" fn varvo_offload_archive(store: *mut VarvoStore, files: *mut u64) -> i32 {
    let Some(s) = (unsafe { store.as_ref() }) else { return fail("store is NULL", -1) };
    status(s.0.offload_archive().map(|r| unsafe { files.as_mut().map(|f| *f = r.files as u64); }).map_err(|e| e.to_string()))
}

/// # Safety
/// `store` is a live store; `files` is NULL or writable.
#[no_mangle]
pub unsafe extern "C" fn varvo_fetch_archive(store: *mut VarvoStore, files: *mut u64) -> i32 {
    let Some(s) = (unsafe { store.as_ref() }) else { return fail("store is NULL", -1) };
    status(s.0.fetch_archive().map(|r| unsafe { files.as_mut().map(|f| *f = r.files as u64); }).map_err(|e| e.to_string()))
}

/// # Safety
/// The three are NUL-terminated.
#[no_mangle]
pub unsafe extern "C" fn varvo_set_setting(path: *const c_char, key: *const c_char, value: *const c_char) -> i32 {
    status((|| {
        let (p, k, v) = unsafe { (text(path, "path")?, text(key, "key")?, text(value, "value")?) };
        Store::set_setting(Path::new(p), k, v).map_err(|e| e.to_string())
    })())
}

/// # Safety
/// `store` is a live store.
#[no_mangle]
pub unsafe extern "C" fn varvo_stats_json(store: *mut VarvoStore) -> *mut c_char {
    let Some(s) = (unsafe { store.as_ref() }) else { return fail("store is NULL", ptr::null_mut()) };
    match s.0.memories() {
        Ok(m) => {
            ok();
            owned_string(serde_json::json!({"memories": m.len(), "clusters": s.0.cluster_count(), "owner": s.0.is_owner(), "damaged": s.0.damaged().len(), "agent_hours": s.0.agent_time() as f64 / 3.6e9}).to_string())
        }
        Err(e) => fail(e.to_string(), ptr::null_mut()),
    }
}

/// # Safety
/// `store` is a live store.
#[no_mangle]
pub unsafe extern "C" fn varvo_meter_json(store: *mut VarvoStore) -> *mut c_char {
    let Some(s) = (unsafe { store.as_ref() }) else { return fail("store is NULL", ptr::null_mut()) };
    let u = s.0.meter();
    ok();
    owned_string(serde_json::json!({"counters": u.counters, "tokenizers": u.tokenizers, "recall_cost": u.recall_cost, "helper_cost": u.helper_cost}).to_string())
}

/// # Safety
/// `store` is a live store.
#[no_mangle]
pub unsafe extern "C" fn varvo_replay(store: *mut VarvoStore, session_no: u64) -> *mut VarvoHits {
    let Some(s) = (unsafe { store.as_ref() }) else { return fail("store is NULL", ptr::null_mut()) };
    match s.0.replay(session_no) {
        Ok(vs) => {
            let mut out: Vec<VarvoHit> = vs.into_iter().map(|v| VarvoHit { id: v.memory_id, text: owned_string(v.body.text.unwrap_or_default()), score: 0.0, trust: v.trust, level: v.level }).collect();
            out.shrink_to_fit();
            let (len, p) = (out.len(), out.as_mut_ptr());
            std::mem::forget(out);
            ok();
            Box::into_raw(Box::new(VarvoHits { hits: p, len }))
        }
        Err(e) => fail(e.to_string(), ptr::null_mut()),
    }
}

/// # Safety
/// `store` is a live store; `name` is NUL-terminated; `out_version` is NULL or 16 writable bytes.
#[no_mangle]
pub unsafe extern "C" fn varvo_get_state(store: *mut VarvoStore, name: *const c_char, out_version: *mut u8) -> *mut c_char {
    let Some(s) = (unsafe { store.as_ref() }) else { return fail("store is NULL", ptr::null_mut()) };
    let r = unsafe { text(name, "name") }.and_then(|n| s.0.get_state(n).map_err(|e| e.to_string()));
    match r {
        Ok(Some((value, version))) => {
            if !out_version.is_null() {
                unsafe { std::slice::from_raw_parts_mut(out_version, 16) }.copy_from_slice(&version);
            }
            ok();
            owned_string(value)
        }
        Ok(None) => {
            ok(); // no state of that name: NULL, and no error
            ptr::null_mut()
        }
        Err(e) => fail(e, ptr::null_mut()),
    }
}

/// # Safety
/// `store` is a live store; strings NUL-terminated; `embedding` holds `dims` floats; `expected`
/// is NULL (a new state) or 16 bytes; `out_version` is NULL or 16 writable bytes.
#[no_mangle]
pub unsafe extern "C" fn varvo_put_state(store: *mut VarvoStore, name: *const c_char, value: *const c_char, embedding: *const f32, dims: usize, expected: *const u8, out_version: *mut u8) -> i32 {
    let Some(s) = (unsafe { store.as_ref() }) else { return fail("store is NULL", -1) };
    let r = (|| {
        let (n, v, e) = unsafe { (text(name, "name")?, text(value, "value")?, floats(embedding, dims)?) };
        let m = NewMemory { text: v.into(), embedding: e.to_vec(), trust: 2, source_kind: 1, provenance: r#"{"origin":"c"}"#.into(), ..Default::default() };
        s.0.put_state(n, &m, unsafe { id16(expected) }).map_err(|e| e.to_string())
    })();
    match r {
        Ok(version) => {
            if !out_version.is_null() {
                unsafe { std::slice::from_raw_parts_mut(out_version, 16) }.copy_from_slice(&version);
            }
            ok();
            0
        }
        Err(e) => fail(e, -1),
    }
}

/// A judge from C: returns 0 consistent, 1 adds, 2 contradicts (anything else counts as adds).
pub type VarvoJudge = unsafe extern "C" fn(user: *mut std::ffi::c_void, memory: *const c_char, new_text: *const c_char) -> i32;

struct CJudge(VarvoJudge, *mut std::ffi::c_void);

impl varvo_core::Judge for CJudge {
    fn judge(&self, memory: &str, new: &str) -> varvo_core::Outcome {
        let (m, n) = (CString::new(memory.replace('\0', " ")).unwrap(), CString::new(new.replace('\0', " ")).unwrap());
        match unsafe { (self.0)(self.1, m.as_ptr(), n.as_ptr()) } {
            0 => varvo_core::Outcome::Consistent,
            2 => varvo_core::Outcome::Contradicts,
            _ => varvo_core::Outcome::Adds,
        }
    }
}

/// # Safety
/// `store` is a live store; `id` 16 bytes; strings NUL-terminated; `embedding` holds `dims`
/// floats; `judge` is callable with `user` during this call.
#[no_mangle]
pub unsafe extern "C" fn varvo_rewrite_on_surprise(store: *mut VarvoStore, id: *const u8, text_: *const c_char, embedding: *const f32, dims: usize, trust: u8, source_kind: u8, provenance: *const c_char, judge: Option<VarvoJudge>, user: *mut std::ffi::c_void) -> i32 {
    let Some(s) = (unsafe { store.as_ref() }) else { return fail("store is NULL", -1) };
    let Some(judge) = judge else { return fail("judge is NULL", -1) };
    let r = (|| {
        let id = unsafe { id16(id) }.ok_or("id is NULL")?;
        let (t, e, p) = unsafe { (text(text_, "text")?, floats(embedding, dims)?, text(provenance, "provenance")?) };
        let m = NewMemory { text: t.into(), embedding: e.to_vec(), trust, source_kind, provenance: p.into(), ..Default::default() };
        s.0.rewrite_on_surprise(id, &m, &CJudge(judge, user)).map_err(|e| e.to_string())
    })();
    match r {
        Ok(a) => {
            ok();
            match a {
                varvo_core::Action::Accessed => 0,
                varvo_core::Action::Noted => 1,
                varvo_core::Action::Rewritten { .. } => 2,
                varvo_core::Action::ConflictNoted => 3,
            }
        }
        Err(e) => fail(e, -1),
    }
}

/// A summarizer from C: writes the shorter text of `text` (keep strings joined by newlines) into
/// `out`, at most `cap` bytes, and returns how many; 0 means truncate instead.
pub type VarvoGist = unsafe extern "C" fn(user: *mut std::ffi::c_void, text: *const c_char, level: u8, keep: *const c_char, out: *mut c_char, cap: usize) -> usize;

struct CGister(VarvoGist, *mut std::ffi::c_void);

impl CGister {
    fn ask(&self, text: &str, level: u8, keep: &[String]) -> Option<String> {
        let (t, k) = (CString::new(text.replace('\0', " ")).unwrap(), CString::new(keep.join("\n").replace('\0', " ")).unwrap());
        let mut buf = vec![0u8; text.len().max(256) + 1];
        let n = unsafe { (self.0)(self.1, t.as_ptr(), level, k.as_ptr(), buf.as_mut_ptr() as *mut c_char, buf.len() - 1) }.min(buf.len() - 1);
        (n > 0).then(|| String::from_utf8_lossy(&buf[..n]).into_owned()).filter(|s| !s.trim().is_empty())
    }
}

impl varvo_core::Gister for CGister {
    fn shorten(&self, text: &str, level: u8, keep: &[String]) -> String {
        self.ask(text, level, keep).unwrap_or_else(|| varvo_core::Truncate.shorten(text, level, keep))
    }
    fn merge(&self, texts: &[String], keep: &[String]) -> String {
        self.ask(&texts.join("\n"), 3, keep).unwrap_or_else(|| varvo_core::Truncate.merge(texts, keep))
    }
}

/// # Safety
/// `store` is a live store; `gist` is callable with `user` during this call.
#[no_mangle]
pub unsafe extern "C" fn varvo_sleep_with(store: *mut VarvoStore, gist: Option<VarvoGist>, user: *mut std::ffi::c_void) -> i32 {
    let Some(s) = (unsafe { store.as_ref() }) else { return fail("store is NULL", -1) };
    let Some(gist) = gist else { return fail("gist is NULL", -1) };
    status(s.0.sleep(&CGister(gist, user)).map(|_| ()).map_err(|e| e.to_string()))
}

/// # Safety
/// `store` is a live store.
#[no_mangle]
pub unsafe extern "C" fn varvo_advance_agent_clock(store: *mut VarvoStore, micros: i64) -> i32 {
    let Some(s) = (unsafe { store.as_ref() }) else { return fail("store is NULL", -1) };
    s.0.advance_agent_clock(micros);
    ok();
    0
}


fn hits_out(hits: Vec<varvo_core::Hit>) -> *mut VarvoHits {
    let mut out: Vec<VarvoHit> = hits.into_iter().map(|h| VarvoHit { id: h.memory_id, text: owned_string(h.text), score: h.score, trust: h.trust, level: h.level }).collect();
    out.shrink_to_fit();
    let (len, p) = (out.len(), out.as_mut_ptr());
    std::mem::forget(out);
    ok();
    Box::into_raw(Box::new(VarvoHits { hits: p, len }))
}

/// # Safety
/// `store` is a live store; `text_` NUL-terminated; `embedding` holds `dims` floats.
#[no_mangle]
pub unsafe extern "C" fn varvo_recall_filtered(store: *mut VarvoStore, text_: *const c_char, embedding: *const f32, dims: usize, k: usize, min_trust: u8, classes: u32, sources: u32, session_no: u64) -> *mut VarvoHits {
    let Some(s) = (unsafe { store.as_ref() }) else { return fail("store is NULL", ptr::null_mut()) };
    let mask = |m: u32, n: u8| (m != 0).then(|| (0..n).filter(|i| m >> i & 1 == 1).collect::<Vec<u8>>());
    let filter = varvo_core::Filter { min_trust, classes: mask(classes, 4), sources: mask(sources, 6), session: (session_no != 0).then_some(session_no), ..Default::default() };
    let r = (|| {
        let (t, e) = unsafe { (text(text_, "text")?, floats(embedding, dims)?) };
        s.0.recall_with(t, e, RecallOpts { k, probe: None, meaning_weight: None }, &filter, None).map_err(|e| e.to_string())
    })();
    match r {
        Ok(h) => hits_out(h),
        Err(e) => fail(e, ptr::null_mut()),
    }
}

/// # Safety
/// As for `varvo_recall_filtered`.
#[no_mangle]
pub unsafe extern "C" fn varvo_context_json(store: *mut VarvoStore, text_: *const c_char, embedding: *const f32, dims: usize, budget: usize) -> *mut c_char {
    unsafe { varvo_context_whole_json(store, text_, embedding, dims, budget, 0) }
}

/// # Safety
/// As for `varvo_recall_filtered`.
#[no_mangle]
pub unsafe extern "C" fn varvo_context_whole_json(store: *mut VarvoStore, text_: *const c_char, embedding: *const f32, dims: usize, budget: usize, whole: i32) -> *mut c_char {
    let Some(s) = (unsafe { store.as_ref() }) else { return fail("store is NULL", ptr::null_mut()) };
    let r = (|| {
        let (t, e) = unsafe { (text(text_, "text")?, floats(embedding, dims)?) };
        s.0.assemble_context_full(t, e, budget, &|t: &str| t.len(), whole != 0).map_err(|e| e.to_string())
    })();
    match r {
        Ok(c) => {
            let forms: Vec<&str> = c.forms.iter().map(|f| match f { varvo_core::Form::Full => "full", varvo_core::Form::Short => "short", varvo_core::Form::Cut => "cut" }).collect();
            let fresh: Vec<serde_json::Value> = c.fresh.iter().map(|h| serde_json::json!({"id": hex(&h.memory_id), "text": h.text, "trust": h.trust, "level": h.level, "score": h.score, "stale": h.stale})).collect();
            ok();
            owned_string(serde_json::json!({"stable": c.stable, "stable_hash": c.stable_hash, "fresh": fresh, "forms": forms}).to_string())
        }
        Err(e) => fail(e, ptr::null_mut()),
    }
}

fn hex(id: &[u8; 16]) -> String {
    id.iter().map(|b| format!("{b:02x}")).collect()
}

/// # Safety
/// `store` live; strings NUL-terminated (`env` may be NULL); `found` NULL or writable.
#[no_mangle]
pub unsafe extern "C" fn varvo_tool_get(store: *mut VarvoStore, tool: *const c_char, args: *const c_char, env: *const c_char, found: *mut i32) -> *mut c_char {
    let Some(s) = (unsafe { store.as_ref() }) else { return fail("store is NULL", ptr::null_mut()) };
    let set = |v: i32| if !found.is_null() { unsafe { *found = v } };
    set(0);
    let r = (|| {
        let (t, a) = unsafe { (text(tool, "tool")?, text(args, "args")?) };
        let e = if env.is_null() { "" } else { unsafe { text(env, "env")? } };
        s.0.tool_get(&varvo_core::ToolCall { tool: t, args: a, env: e }).map_err(|e| e.to_string())
    })();
    match r {
        Ok(Some(hit)) => {
            set(1);
            ok();
            hit.text.map_or(ptr::null_mut(), owned_string) // found with NULL text: the call returned nothing
        }
        Ok(None) => {
            ok();
            ptr::null_mut()
        }
        Err(e) => fail(e, ptr::null_mut()),
    }
}

/// # Safety
/// `store` live; strings NUL-terminated (`result` and `env` may be NULL); `embedding` holds
/// `dims` floats; `tags` holds `ntags` NUL-terminated strings (NULL when 0).
#[no_mangle]
pub unsafe extern "C" fn varvo_tool_put(store: *mut VarvoStore, tool: *const c_char, args: *const c_char, result: *const c_char, embedding: *const f32, dims: usize, env: *const c_char, tags: *const *const c_char, ntags: usize, out_id: *mut u8) -> i32 {
    let Some(s) = (unsafe { store.as_ref() }) else { return fail("store is NULL", -1) };
    let r = (|| {
        let (t, a, e) = unsafe { (text(tool, "tool")?, text(args, "args")?, floats(embedding, dims)?) };
        let res = if result.is_null() { None } else { Some(unsafe { text(result, "result")? }) };
        let en = if env.is_null() { "" } else { unsafe { text(env, "env")? } };
        if tags.is_null() && ntags > 0 {
            return Err("tags is NULL".to_string());
        }
        let tg: Vec<&str> = (0..ntags).map(|i| unsafe { text(*tags.add(i), "tag") }).collect::<Result<_, _>>()?;
        s.0.tool_put(&varvo_core::ToolCall { tool: t, args: a, env: en }, res, e, &[], &tg).map_err(|e| e.to_string())
    })();
    match r {
        Ok(id) => {
            if !out_id.is_null() {
                unsafe { std::slice::from_raw_parts_mut(out_id, 16) }.copy_from_slice(&id);
            }
            ok();
            0
        }
        Err(e) => fail(e, -1),
    }
}

/// # Safety
/// `store` live; `tag` NUL-terminated.
#[no_mangle]
pub unsafe extern "C" fn varvo_tool_invalidate(store: *mut VarvoStore, tag: *const c_char) -> i64 {
    let Some(s) = (unsafe { store.as_ref() }) else { return fail("store is NULL", -1) };
    match unsafe { text(tag, "tag") }.and_then(|t| s.0.tool_invalidate(t).map_err(|e| e.to_string())) {
        Ok(n) => {
            ok();
            n as i64
        }
        Err(e) => fail(e, -1),
    }
}

/// # Safety
/// `store` live; `scope` NUL-terminated.
#[no_mangle]
pub unsafe extern "C" fn varvo_brief_sources(store: *mut VarvoStore, scope: *const c_char) -> *mut VarvoHits {
    let Some(s) = (unsafe { store.as_ref() }) else { return fail("store is NULL", ptr::null_mut()) };
    match unsafe { text(scope, "scope") }.and_then(|sc| s.0.brief_sources(sc).map_err(|e| e.to_string())) {
        Ok(src) => {
            let mut out: Vec<VarvoHit> = src.into_iter().map(|(id, v)| VarvoHit { id, text: owned_string(v.body.text.unwrap_or_default()), score: 0.0, trust: v.trust, level: v.level }).collect();
            out.shrink_to_fit();
            let (len, p) = (out.len(), out.as_mut_ptr());
            std::mem::forget(out);
            ok();
            Box::into_raw(Box::new(VarvoHits { hits: p, len }))
        }
        Err(e) => fail(e, ptr::null_mut()),
    }
}

/// # Safety
/// `store` live; strings NUL-terminated; `embedding` holds `dims` floats; `sources` holds
/// `nsources` 16-byte ids back to back.
#[no_mangle]
pub unsafe extern "C" fn varvo_brief_put(store: *mut VarvoStore, scope: *const c_char, text_: *const c_char, embedding: *const f32, dims: usize, sources: *const u8, nsources: usize, out_id: *mut u8) -> i32 {
    let Some(s) = (unsafe { store.as_ref() }) else { return fail("store is NULL", -1) };
    let r = (|| {
        let (sc, t, e) = unsafe { (text(scope, "scope")?, text(text_, "text")?, floats(embedding, dims)?) };
        if sources.is_null() && nsources > 0 {
            return Err("sources is NULL".to_string());
        }
        let ids: Vec<[u8; 16]> = (0..nsources).map(|i| unsafe { std::slice::from_raw_parts(sources.add(16 * i), 16) }.try_into().unwrap()).collect();
        s.0.brief_put(sc, t, e, &ids).map_err(|e| e.to_string())
    })();
    match r {
        Ok(id) => {
            if !out_id.is_null() {
                unsafe { std::slice::from_raw_parts_mut(out_id, 16) }.copy_from_slice(&id);
            }
            ok();
            0
        }
        Err(e) => fail(e, -1),
    }
}

/// # Safety
/// `store` live; `scope` NUL-terminated.
#[no_mangle]
pub unsafe extern "C" fn varvo_brief_json(store: *mut VarvoStore, scope: *const c_char) -> *mut c_char {
    let Some(s) = (unsafe { store.as_ref() }) else { return fail("store is NULL", ptr::null_mut()) };
    match unsafe { text(scope, "scope") }.and_then(|sc| s.0.brief(sc).map_err(|e| e.to_string())) {
        Ok(Some(b)) => {
            ok();
            owned_string(serde_json::json!({"id": hex(&b.memory_id), "text": b.text, "trust": b.trust, "created_at": b.created_at, "sources": b.sources.iter().map(hex).collect::<Vec<_>>(), "stale": b.stale}).to_string())
        }
        Ok(None) => {
            ok();
            ptr::null_mut()
        }
        Err(e) => fail(e, ptr::null_mut()),
    }
}
