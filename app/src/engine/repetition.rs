//! Online version of scripts/ternary_behaviour.py's repeated_span. SSE has
//! text, not token IDs. Count exact Unicode characters across deltas and use
//! a stricter threshold for interrupting a live reply than for offline scoring.
use std::collections::VecDeque;

const MAX_PERIOD: usize = 192;

pub(super) struct Guard {
    tail: VecDeque<char>,
    matches: [usize; MAX_PERIOD],
}

impl Default for Guard {
    fn default() -> Self {
        Self {
            tail: VecDeque::with_capacity(MAX_PERIOD),
            matches: [0; MAX_PERIOD],
        }
    }
}

impl Guard {
    /// Returns the byte boundary just after the first confirmed loop.
    pub(super) fn push(&mut self, text: &str) -> Option<usize> {
        for (offset, ch) in text.char_indices() {
            for (i, &prior) in self.tail.iter().rev().enumerate() {
                let period = i + 1;
                let run = &mut self.matches[i];
                if ch != prior {
                    *run = 0;
                    continue;
                }
                *run += 1;
                let span = *run + period;
                let threshold = (8 * period).max(256);
                // Check each candidate at most twice per uninterrupted run.
                // Give identical lines of code twice as much room.
                if span != threshold && span != 2 * threshold {
                    continue;
                }
                let unit = self.tail.iter().rev().take(period);
                if span == threshold && unit.clone().any(|&c| c == '\n') {
                    continue;
                }
                // Ignore rules, indentation, numeric padding, and common
                // repeated byte literals such as 0xFF in generated arrays.
                let mut letters = unit.filter(|c| c.is_alphabetic());
                if let Some(first) = letters.next()
                    && let Some(second) = letters.find(|c| *c != first)
                    && letters.any(|c| c != first && c != second)
                {
                    return Some(offset + ch.len_utf8());
                }
            }
            if self.tail.len() == MAX_PERIOD {
                self.tail.pop_front();
            }
            self.tail.push_back(ch);
        }
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn repeated_imports_stop_at_the_same_boundary_for_every_chunk_size() {
        let prefix = "🐍 Python\n```python\nimport ";
        let unit = "requests, json, os, asyncio, jwt, ";
        let text = format!("{prefix}{}ignored", unit.repeat(40));
        let end = Guard::default().push(&text).unwrap();
        assert!(end >= prefix.len() + unit.len() * 7);
        assert!(end <= prefix.len() + unit.len() * 8);
        for size in [1, 3, 7, 25, 101, 511] {
            let mut guard = Guard::default();
            let mut consumed = 0;
            for chunk in text.chars().collect::<Vec<_>>().chunks(size) {
                let chunk: String = chunk.iter().collect();
                if let Some(n) = guard.push(&chunk) {
                    consumed += n;
                    break;
                }
                consumed += chunk.len();
            }
            assert_eq!(consumed, end);
        }
    }

    #[test]
    fn repeated_unicode_and_multiline_passages_are_bounded() {
        for unit in ["🐍 运行测试，", "Call the function and repeat.\n"] {
            let text = unit.repeat(100);
            let end = Guard::default().push(&text).unwrap();
            assert!(text.is_char_boundary(end));
            assert!(end >= 256 && end < text.len());
        }
    }

    #[test]
    fn ordinary_code_lists_and_delimiters_are_preserved() {
        let mut guard = Guard::default();
        for i in 0..200 {
            assert_eq!(
                guard.push(&format!("    import module_{i} as m{i}\n")),
                None
            );
        }
        for example in [
            "-".repeat(1500),
            "0xFF, ".repeat(200),
            "    print('processing the next item')\n".repeat(12),
            "requests, json, os, asyncio, jwt, ".repeat(7),
        ] {
            assert_eq!(guard.push(&example), None);
        }
    }
}
