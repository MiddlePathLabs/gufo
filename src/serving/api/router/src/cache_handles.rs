//! `/v1/cache/handles`: the named checkpoints that `cache_keep` made.

use crate::app::Call;
use crate::host::{Host, Raised, bytes};
use crate::json;
use crate::reply::Answer;
use crate::text::{missing, stopped};
use crate::text_model::Stop;
use gufo_json::{Limits, Value, ValueError, parse_value};

const CLIENT: &str = "invalid_request_error";

#[allow(clippy::cast_possible_truncation)]
/// The handles and the payload bytes they pin.
pub fn list(host: &Host, _: &Call<'_>) -> Result<Answer, Raised> {
    let Some(model) = host.text() else { return Ok(missing()) };
    let (mut handles, mut listed) = (json::Json::default(), Ok((0, 0)));
    handles.array(|list| {
        listed = model.list_cache_handles(&mut |handle| {
            list.object(|item| {
                item.key("name").string(bytes(&handle.name));
                item.key("checkpoint").count(handle.checkpoint as usize);
                item.key("tokens").number(handle.tokens as f64);
                item.key("ttl_ms").number(handle.ttl_ms as f64);
            });
        });
    });
    let (pinned, budget) = match listed {
        Ok(counts) => counts,
        Err(stop) => return stopped(stop),
    };
    let handles = handles.into_bytes()?;
    json::object(|o| {
        o.key("pinned_bytes").count(pinned);
        o.key("budget_bytes").count(budget);
        o.key("handles").raw(&handles);
    })
    .map(Answer::ok)
}

/// Releases one handle, so its checkpoint competes for eviction again.
pub fn release(host: &Host, call: &Call<'_>) -> Result<Answer, Raised> {
    if host.device_lost() {
        return Ok(Answer::device_lost(host.device_lost_message()));
    }
    let Some(model) = host.text() else { return Ok(missing()) };
    let body = match parse_value(call.body, Limits::NONE) {
        Ok(body) => body,
        Err(ValueError::Rejected(reason)) => {
            let message = format!("JSON parse error: {reason}");
            return Answer::error_from(400, message.as_bytes(), CLIENT, "parse_error");
        }
        Err(_) => return Err(crate::memory::no_memory()),
    };
    let name = body.get("name").and_then(Value::as_str).filter(|name| !name.is_empty());
    let Some(name) = name else {
        let message = b"'name' must be a non-empty string";
        return Ok(Answer::error(400, message, CLIENT, "invalid_handle_name"));
    };
    match model.release_cache_handle(name) {
        Ok(()) => json::object(|o| {
            o.key("released").string(name.as_bytes());
        })
        .map(Answer::ok),
        Err(Stop::Missing) => {
            Ok(Answer::error(404, b"cache handle not found", CLIENT, "cache_handle_not_found"))
        }
        Err(stop) => stopped(stop),
    }
}
