//! The core for the web page: `lattice_weave::api` over WebAssembly memory.
//! `site/worker.mjs` is the other side. Text goes in and out as UTF-8 bytes
//! in blocks made by [`weave_alloc`]; an address and a length name one. The names
//! are ours: a plain `free` would replace the C library's in a native build.

fn give(text: String) -> u64 {
    let b = text.into_bytes().into_boxed_slice();
    let n = b.len() as u64;
    // An address has 32 bits here.
    (n << 32) | (Box::into_raw(b) as *mut u8 as usize as u64 & 0xffff_ffff)
}

/// # Safety
/// `p` and `n` name a block from [`weave_alloc`] or [`weave_call`], not taken before.
unsafe fn take(p: *mut u8, n: usize) -> Box<[u8]> {
    Box::from_raw(std::ptr::slice_from_raw_parts_mut(p, n))
}

/// A block of `n` bytes, for the page to fill.
#[no_mangle]
pub extern "C" fn weave_alloc(n: usize) -> *mut u8 {
    Box::into_raw(vec![0u8; n].into_boxed_slice()) as *mut u8
}

/// Frees an answer.
///
/// # Safety
/// As for [`take`].
#[no_mangle]
pub unsafe extern "C" fn weave_free(p: *mut u8, n: usize) {
    drop(take(p, n));
}

/// The core function named in the first block with the arguments in the second
/// (both freed). The answer's length is in the high half, its address in the
/// low one; its first letter is `=`, or `!` before what went wrong.
///
/// # Safety
/// As for [`take`].
#[no_mangle]
pub unsafe extern "C" fn weave_call(name: *mut u8, n: usize, args: *mut u8, m: usize) -> u64 {
    let (name, args) = (take(name, n), take(args, m));
    let (name, args) = (
        String::from_utf8_lossy(&name),
        String::from_utf8_lossy(&args),
    );
    give(match lattice_weave::api::call_text(&name, &args) {
        Ok(v) => format!("={v}"),
        Err(e) => format!("!{e}"),
    })
}
