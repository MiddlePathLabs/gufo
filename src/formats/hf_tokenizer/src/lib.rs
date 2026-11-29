//! Bounded Hugging Face pair encoding behind an owned C handle.
#![deny(unsafe_code)]
#![deny(clippy::undocumented_unsafe_blocks)]

use gufo_ffi::{guard, input, output};
use std::ffi::c_void;
use tokenizers::{Tokenizer, TruncationParams};

pub struct GufoHfTokenizer(Tokenizer);
type Error = Option<extern "C" fn(*mut c_void, *const u8, usize)>;
fn report(error: Error, context: *mut c_void, text: &str) {
    if let Some(callback) = error {
        callback(context, text.as_ptr(), text.len());
    }
}

/// Parses a tokenizer without accessing files or the network.
/// # Safety
/// json is readable for len bytes, out is writable; callback/context stay live.
#[allow(unsafe_code)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gufo_hf_tokenizer_load(
    json: *const u8,
    len: usize,
    out: *mut *mut GufoHfTokenizer,
    error: Error,
    context: *mut c_void,
) -> i32 {
    guard(3, || {
        if out.is_null() {
            return 3;
        }
        // SAFETY: caller provides writable out and readable json.
        unsafe {
            *out = std::ptr::null_mut();
        }
        if len > 64 * 1024 * 1024 {
            report(error, context, "tokenizer exceeds 64 MiB");
            return 1;
        }
        // SAFETY: caller guarantees the input buffer's extent.
        let Some(bytes) = (unsafe { input(json, len) }) else {
            return 3;
        };
        match Tokenizer::from_bytes(bytes) {
            Ok(mut tokenizer) => {
                tokenizer.with_padding(None);
                if let Err(e) = tokenizer.with_truncation(None) {
                    report(error, context, &e.to_string());
                    return 1;
                }
                // SAFETY: ownership transfers to the caller's writable out.
                unsafe {
                    *out = Box::into_raw(Box::new(GufoHfTokenizer(tokenizer)));
                }
                0
            }
            Err(e) => {
                report(error, context, &e.to_string());
                1
            }
        }
    })
}

/// Releases a tokenizer, accepting null.
/// # Safety
/// handle is null or a live, uniquely owned handle returned by load.
#[allow(unsafe_code)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gufo_hf_tokenizer_free(handle: *mut GufoHfTokenizer) {
    guard((), || {
        if !handle.is_null() {
            // SAFETY: caller transfers the live handle exactly once.
            drop(unsafe { Box::from_raw(handle) });
        }
    });
}

/// Encodes both strings with the checkpoint's pair template and longest-first truncation.
/// # Safety
/// handle is exclusively borrowed; inputs are readable; ids has max_tokens slots;
/// count is writable; callback/context remain valid for the call.
#[allow(unsafe_code)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gufo_hf_tokenizer_pair(
    handle: *mut GufoHfTokenizer,
    query: *const u8,
    query_len: usize,
    document: *const u8,
    document_len: usize,
    truncate: bool,
    max_tokens: usize,
    ids: *mut i64,
    count: *mut usize,
    error: Error,
    context: *mut c_void,
) -> i32 {
    guard(3, || {
        if count.is_null() {
            return 3;
        }
        // SAFETY: caller provides writable count.
        unsafe {
            *count = 0;
        }
        if !(3..=32768).contains(&max_tokens)
            || query_len > 8 * 1024 * 1024
            || document_len > 8 * 1024 * 1024
        {
            report(error, context, "pair exceeds tokenizer limits");
            return 1;
        }
        // SAFETY: caller guarantees exclusive handle access and buffer extents.
        let (Some(h), Some(q), Some(d), Some(out)) = (unsafe {
            (
                handle.as_mut(),
                input(query, query_len),
                input(document, document_len),
                output(ids, max_tokens),
            )
        }) else {
            return 3;
        };
        let (Ok(q), Ok(d)) = (std::str::from_utf8(q), std::str::from_utf8(d)) else {
            report(error, context, "pair must be UTF-8");
            return 1;
        };
        let params = truncate.then_some(TruncationParams {
            max_length: max_tokens,
            ..Default::default()
        });
        if let Err(e) = h.0.with_truncation(params) {
            report(error, context, &e.to_string());
            return 1;
        }
        match h.0.encode((q, d), true) {
            Ok(encoded) => {
                if encoded.len() > max_tokens {
                    return 2;
                }
                for (dst, &src) in out.iter_mut().zip(encoded.get_ids()) {
                    *dst = i64::from(src);
                }
                // SAFETY: caller provides writable count.
                unsafe {
                    *count = encoded.len();
                }
                0
            }
            Err(e) => {
                report(error, context, &e.to_string());
                1
            }
        }
    })
}

#[cfg(test)]
#[allow(unsafe_code)]
mod tests {
    use super::*;
    const JSON: &[u8] = br#"{"version":"1.0","truncation":null,"padding":null,"added_tokens":[],"normalizer":null,"pre_tokenizer":{"type":"Whitespace"},"post_processor":{"type":"TemplateProcessing","single":[{"SpecialToken":{"id":"<bos>","type_id":0}},{"Sequence":{"id":"A","type_id":0}},{"SpecialToken":{"id":"<eos>","type_id":0}}],"pair":[{"SpecialToken":{"id":"<bos>","type_id":0}},{"Sequence":{"id":"A","type_id":0}},{"SpecialToken":{"id":"<eos>","type_id":0}},{"Sequence":{"id":"B","type_id":0}},{"SpecialToken":{"id":"<eos>","type_id":0}}],"special_tokens":{"<bos>":{"id":"<bos>","ids":[1],"tokens":["<bos>"]},"<eos>":{"id":"<eos>","ids":[2],"tokens":["<eos>"]}}},"decoder":null,"model":{"type":"WordLevel","vocab":{"<unk>":0,"<bos>":1,"<eos>":2,"a":3,"b":4,"c":5},"unk_token":"<unk>"}}"#;

    #[test]
    fn template_truncation_and_boundary_contract() {
        let mut tokenizer = std::ptr::null_mut();
        // SAFETY: fixture inputs and output buffers live through each call;
        // the handle is used serially and freed exactly once.
        unsafe {
            assert_eq!(
                gufo_hf_tokenizer_load(
                    JSON.as_ptr(),
                    JSON.len(),
                    &mut tokenizer,
                    None,
                    std::ptr::null_mut()
                ),
                0
            );
            let mut ids = [99_i64; 16];
            let mut count = 0;
            let encode =
                |q: &[u8], d: &[u8], limit, truncate, ids: &mut [i64], count: &mut usize| {
                    gufo_hf_tokenizer_pair(
                        tokenizer,
                        q.as_ptr(),
                        q.len(),
                        d.as_ptr(),
                        d.len(),
                        truncate,
                        limit,
                        ids.as_mut_ptr(),
                        count,
                        None,
                        std::ptr::null_mut(),
                    )
                };
            assert_eq!(encode(b"a b", b"c", 16, false, &mut ids, &mut count), 0);
            assert_eq!(&ids[..count], &[1, 3, 4, 2, 5, 2]);
            assert_eq!(ids[count], 99);
            assert_eq!(
                encode(b"a a a", b"b b b", 6, false, &mut ids, &mut count),
                2
            );
            assert_eq!(count, 0);
            assert_eq!(encode(b"a a a", b"b b b", 6, true, &mut ids, &mut count), 0);
            assert_eq!(count, 6);
            assert_eq!(ids[0], 1);
            assert_eq!(ids[count - 1], 2);
            assert_eq!(encode(b"a", b"c", 16, false, &mut ids, &mut count), 0);
            assert_eq!(&ids[..count], &[1, 3, 2, 5, 2]);
            assert_eq!(encode(&[0xff], b"c", 16, false, &mut ids, &mut count), 1);
            assert_eq!(count, 0);
            assert_eq!(encode(b"a", b"b", 0, false, &mut ids, &mut count), 1);
            gufo_hf_tokenizer_free(tokenizer);
            gufo_hf_tokenizer_free(std::ptr::null_mut());
        }
    }

    #[test]
    fn invalid_load_clears_handle() {
        let mut handle = std::ptr::null_mut();
        // SAFETY: invalid inputs are readable, and handle is writable.
        unsafe {
            assert_eq!(
                gufo_hf_tokenizer_load(b"bad".as_ptr(), 3, &mut handle, None, std::ptr::null_mut()),
                1
            );
            assert!(handle.is_null());
            assert_eq!(
                gufo_hf_tokenizer_load(
                    std::ptr::null(),
                    1,
                    &mut handle,
                    None,
                    std::ptr::null_mut()
                ),
                3
            );
            assert!(handle.is_null());
        }
    }
}
