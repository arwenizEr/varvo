//! Silt's C ABI (`include/silt.h`): a store handle, writes, recall and housekeeping for any
//! language with a C foreign-function interface. Every pointer in is checked for NULL and every
//! string for UTF-8; a failure sets a per-thread message and returns -1 (or NULL).

use silt_core::format::new_id;
use silt_core::{Keep, Manifest, NewMemory, RecallOpts, Store};
use std::cell::RefCell;
use std::ffi::{c_char, CStr, CString};
use std::path::Path;
use std::ptr;

thread_local!(static LAST: RefCell<Option<CString>> = const { RefCell::new(None) });

/// A store, as C sees it.
pub struct SiltStore(Store);

#[repr(C)]
pub struct SiltHit {
    pub id: [u8; 16],
    pub text: *const c_char,
    pub score: f64,
    pub trust: u8,
    pub level: u8,
}

#[repr(C)]
pub struct SiltHits {
    pub hits: *mut SiltHit,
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

fn boxed(r: Result<Store, String>) -> *mut SiltStore {
    match r {
        Ok(s) => {
            ok();
            Box::into_raw(Box::new(SiltStore(s)))
        }
        Err(e) => fail(e, ptr::null_mut()),
    }
}

/// # Safety
/// `path` and `model_id` are NUL-terminated strings.
#[no_mangle]
pub unsafe extern "C" fn silt_create(path: *const c_char, model_id: *const c_char, dims: u16) -> *mut SiltStore {
    boxed((|| {
        let (p, m) = unsafe { (text(path, "path")?, text(model_id, "model_id")?) };
        Store::create(Path::new(p), &Manifest::new(m, dims, new_id(), silt_core::store::now_micros())).map_err(|e| format!("{e:?}"))
    })())
}

/// # Safety
/// `path` is a NUL-terminated string.
#[no_mangle]
pub unsafe extern "C" fn silt_open(path: *const c_char) -> *mut SiltStore {
    boxed(unsafe { text(path, "path") }.and_then(|p| Store::open(Path::new(p)).map_err(|e| format!("{e:?}"))))
}

/// # Safety
/// `path` is a NUL-terminated string.
#[no_mangle]
pub unsafe extern "C" fn silt_join(path: *const c_char) -> *mut SiltStore {
    boxed(unsafe { text(path, "path") }.and_then(|p| Store::join(Path::new(p)).map_err(|e| format!("{e:?}"))))
}

/// # Safety
/// `store` came from silt_create, silt_open or silt_join and is not used again.
#[no_mangle]
pub unsafe extern "C" fn silt_close(store: *mut SiltStore) -> i32 {
    if store.is_null() {
        ok();
        return 0;
    }
    match unsafe { Box::from_raw(store) }.0.close() {
        Ok(()) => {
            ok();
            0
        }
        Err(e) => fail(format!("{e:?}"), -1),
    }
}

/// # Safety
/// `store` is live; `text_` and `provenance` are NUL-terminated; `embedding` holds `dims` floats;
/// `out_id` has room for 16 bytes (or is NULL).
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn silt_write(store: *mut SiltStore, text_: *const c_char, embedding: *const f32, dims: usize, trust: u8, source_kind: u8, provenance: *const c_char, out_id: *mut u8) -> i32 {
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
        let (id, _pending) = s.0.write(&m).map_err(|e| format!("{e:?}"))?;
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
pub unsafe extern "C" fn silt_flush(store: *mut SiltStore) -> i32 {
    let Some(s) = (unsafe { store.as_ref() }) else { return fail("store is NULL", -1) };
    match s.0.flush() {
        Ok(()) => {
            ok();
            0
        }
        Err(e) => fail(format!("{e:?}"), -1),
    }
}

/// # Safety
/// `store` is live; `text_` is NUL-terminated; `embedding` holds `dims` floats.
#[no_mangle]
pub unsafe extern "C" fn silt_recall(store: *mut SiltStore, text_: *const c_char, embedding: *const f32, dims: usize, k: usize) -> *mut SiltHits {
    let Some(s) = (unsafe { store.as_ref() }) else { return fail("store is NULL", ptr::null_mut()) };
    let r = (|| {
        let (t, e) = unsafe { (text(text_, "text")?, floats(embedding, dims)?) };
        s.0.recall(t, e, RecallOpts { k, probe: None, meaning_weight: None }).map_err(|e| format!("{e:?}"))
    })();
    let hits = match r {
        Ok(h) => h,
        Err(e) => return fail(e, ptr::null_mut()),
    };
    let mut out: Vec<SiltHit> = hits
        .into_iter()
        .map(|h| SiltHit { id: h.memory_id, text: CString::new(h.text.replace('\0', " ")).unwrap().into_raw(), score: h.score, trust: h.trust, level: h.level })
        .collect();
    out.shrink_to_fit();
    let (len, p) = (out.len(), out.as_mut_ptr());
    std::mem::forget(out);
    ok();
    Box::into_raw(Box::new(SiltHits { hits: p, len }))
}

/// # Safety
/// `hits` came from silt_recall and is not used again. NULL is allowed.
#[no_mangle]
pub unsafe extern "C" fn silt_hits_free(hits: *mut SiltHits) {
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
pub unsafe extern "C" fn silt_delete(store: *mut SiltStore, id: *const u8) -> i32 {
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
        Err(e) => fail(format!("{e:?}"), -1),
    }
}

/// # Safety
/// `store` is live.
#[no_mangle]
pub unsafe extern "C" fn silt_sleep(store: *mut SiltStore) -> i32 {
    let Some(s) = (unsafe { store.as_ref() }) else { return fail("store is NULL", -1) };
    match s.0.sleep(&Keep) {
        Ok(_) => {
            ok();
            0
        }
        Err(e) => fail(format!("{e:?}"), -1),
    }
}

/// Why the last call on this thread failed, or NULL. Valid until the next call on this thread.
#[no_mangle]
pub extern "C" fn silt_last_error() -> *const c_char {
    LAST.with(|l| l.borrow().as_ref().map_or(ptr::null(), |c| c.as_ptr()))
}
