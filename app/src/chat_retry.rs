//! Shared llama.cpp DRY settings for opt-in protection and retries of stopped loops.
use serde_json::{Value, json};

pub fn protect(request: &mut Value) {
    request["dry_multiplier"] = json!(0.8);
    request["dry_base"] = json!(1.75);
    request["dry_allowed_length"] = json!(5);
    request["dry_penalty_last_n"] = json!(256);
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn dry_leaves_the_prompt_and_reasoning_budget_intact() {
        let original = json!({"messages":[{"role":"user", "content":"Hello"}],"reasoning_budget":512,"seed":42});
        let mut request = original.clone();
        protect(&mut request);
        assert_eq!(request["dry_multiplier"], 0.8);
        assert_eq!(request["dry_penalty_last_n"], 256);
        for (field, value) in original.as_object().unwrap() {
            assert_eq!(request[field], *value);
        }
    }
}
