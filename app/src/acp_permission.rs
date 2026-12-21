//! Only the two assignment tools can produce an approval button. Build the
//! entire card locally from validated arguments, never from provider prose.
use serde_json::Value;

#[derive(Clone, Debug, PartialEq)]
pub(super) struct Card {
    pub title: &'static str,
    pub details: String,
}

fn plain(call: &Value) -> bool {
    ["content", "locations"]
        .iter()
        .all(|key| call[*key].is_null() || call[*key].as_array().is_some_and(Vec::is_empty))
        && call["rawOutput"].is_null()
        && (call["status"].is_null()
            || matches!(call["status"].as_str(), Some("pending" | "in_progress")))
}

fn describe(tool: &str, arguments: &Value, scope: &[String]) -> Option<Card> {
    let args = arguments.as_object()?;
    match tool {
        "start_study" if args.keys().all(|key| key == "tiers") => {
            let tiers = if arguments["tiers"].is_null() {
                scope.iter().map(String::as_str).collect::<Vec<_>>()
            } else {
                let requested = arguments["tiers"].as_array()?;
                if requested.len() > scope.len() {
                    return None;
                }
                requested
                    .iter()
                    .map(Value::as_str)
                    .collect::<Option<Vec<_>>>()?
            };
            if tiers.is_empty()
                || tiers.iter().enumerate().any(|(index, tier)| {
                    !scope.iter().any(|s| s == tier) || tiers[..index].contains(tier)
                })
            {
                return None;
            }
            Some(Card {
                title: "Start the assigned RotQuant study?",
                details: format!(
                    "Run {} using the assigned model, backend and limits.",
                    tiers.join(", ")
                ),
            })
        }
        "study_status" if args.keys().all(|key| key == "wait_seconds") => {
            let wait = match args.get("wait_seconds") {
                None => 0,
                Some(value) => value.as_u64().filter(|n| *n <= 30)?,
            };
            Some(Card {
                title: "Share RotQuant study progress?",
                details: format!(
                    "Return status and development measurements to this agent. Wait up to {wait} seconds."
                ),
            })
        }
        _ => None,
    }
}

pub(super) fn direct(call: &Value, scope: &[String]) -> Option<Card> {
    if !plain(call) {
        return None;
    }
    let title = call["title"].as_str()?;
    let raw = &call["rawInput"];
    match call["kind"].as_str()? {
        // Codex reports the server, tool and arguments on the initial call.
        "execute" if raw["server"] == "rotquant" && raw.as_object()?.len() == 3 => {
            let tool = raw["tool"].as_str()?;
            if title.strip_prefix("mcp.rotquant.")? != tool {
                return None;
            }
            describe(tool, &raw["arguments"], scope)
        }
        // Claude Code passes the arguments directly. Require the exact
        // namespaced identity, not a bare name or a command containing it.
        "other" | "execute" => {
            let name = &call["_meta"]["claudeCode"]["toolName"];
            if !name.is_null() && name != title {
                return None;
            }
            let tool = ["mcp__rotquant__", "mcp.rotquant.", "mcp_rotquant_"]
                .into_iter()
                .find_map(|prefix| title.strip_prefix(prefix))?;
            describe(tool, raw, scope)
        }
        _ => None,
    }
}

pub(super) fn request(
    params: &Value,
    prior: Option<&Card>,
    scope: &[String],
) -> Option<(Card, String)> {
    let call = &params["toolCall"];
    let card = if params["_meta"]["is_mcp_tool_approval"] == true
        && call["kind"] == "execute"
        && call["status"] == "pending"
        && call.get("rawInput").is_none()
        && call.get("title").is_none()
        && plain(call)
    {
        // Codex correlates an otherwise empty approval to the initial MCP call.
        prior?.clone()
    } else {
        direct(call, scope)?
    };
    let options = params["options"].as_array()?;
    if options.len() > 8 {
        return None;
    }
    let mut once = None;
    let mut ids = Vec::new();
    for option in options {
        let id = option["optionId"].as_str()?;
        if id.is_empty() || id.len() > 128 || ids.contains(&id) || super::safe(id) != id {
            return None;
        }
        ids.push(id);
        match option["kind"].as_str()? {
            "allow_once" if once.is_none() => once = Some(id.to_owned()),
            "allow_always" | "reject_once" | "reject_always" => (),
            _ => return None,
        }
    }
    Some((card, once?))
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn scope() -> [String; 2] {
        ["RQ1".into(), "RQ4".into()]
    }

    #[test]
    fn only_valid_scoped_arguments_reach_the_card() {
        let start = |args| describe("start_study", &args, &scope());
        for args in [json!({}), json!({"tiers": null})] {
            assert!(start(args).unwrap().details.contains("RQ1, RQ4"));
        }
        for args in [
            json!({"tiers": ["RQ8"]}),
            json!({"tiers": ["RQ1","RQ1"]}),
            json!({"tiers": []}),
            json!({"tiers": "RQ1"}),
            json!({"tiers": ["RQ4"], "argv": []}),
            json!({"tiers": ["RQ4"], "confirm": true}),
            json!(null),
        ] {
            assert!(start(args).is_none());
        }
        for args in [
            json!({"wait_seconds":31}),
            json!({"wait_seconds":true}),
            json!({"wait_seconds":-1}),
            json!({"wait_seconds":"0"}),
            json!({"path":"extra"}),
        ] {
            assert!(describe("study_status", &args, &scope()).is_none());
        }
    }

    #[test]
    fn no_mislabeled_or_ambiguous_permissions() {
        let call = json!({"kind":"other","title":"mcp__rotquant__start_study","rawInput":{}});
        for patch in [
            json!({"title":"start_study"}),
            json!({"title":"mcp__rotquant__start_study_anyway"}),
            json!({"title":"mcp__other__start_study"}),
            json!({"rawInput":null}),
            json!({"rawInput":{"permissions":{"network":true}}}),
            json!({"_meta":{"claudeCode":{"toolName":"Bash"}}}),
            json!({"content":[{"type":"diff"}]}),
            json!({"kind":"edit"}),
            json!({"status":"completed"}),
        ] {
            let mut bad = call.clone();
            bad.as_object_mut()
                .unwrap()
                .extend(patch.as_object().unwrap().clone());
            assert!(direct(&bad, &scope()).is_none());
        }
        let once = json!({"kind":"allow_once","optionId":"grant"});
        for options in [
            json!([{"kind":"allow_always","optionId":"persistent"}]),
            json!([once, {"kind":"allow_once","optionId":"other"}]),
            json!([once, {"kind":"reject_once","optionId":"grant"}]),
        ] {
            assert!(request(&json!({"toolCall":call,"options":options}), None, &scope()).is_none());
        }
    }

    #[test]
    fn changed_or_unmarked_calls_cannot_reuse_an_old_approval() {
        let mut cached = super::super::Tool::default();
        let mut initial = json!({"sessionUpdate":"tool_call","kind":"execute","title":"mcp.rotquant.study_status",
            "rawInput":{"server":"rotquant","tool":"study_status","arguments":{}}});
        cached.update(&initial, &scope());
        assert!(cached.codex_call.is_none());
        initial["_meta"] = json!({"is_mcp_tool_call":true});
        cached.update(&initial, &scope());
        assert!(cached.codex_call.is_some());
        cached.update(
            &json!({"sessionUpdate":"tool_call_update","rawInput":{"command":"echo"}}),
            &scope(),
        );
        assert!(cached.codex_call.is_none());
        initial["rawInput"]["server"] = json!("other");
        cached.update(&initial, &scope());
        assert!(cached.codex_call.is_none());
    }
}
