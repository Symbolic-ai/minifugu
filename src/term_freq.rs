//! Term frequency helper.
//! [TEST] SYM-10093: test change for the deeper-tier guard.

use std::collections::HashMap;

/// Counts each lowercase term of `text`.
pub(crate) fn term_freq(text: &str) -> HashMap<String, usize> {
    let mut counts = HashMap::new();
    for term in text.split_whitespace() {
        *counts.entry(term.to_lowercase()).or_insert(0) += 1;
    }
    counts
}

/// The `n` most frequent terms, most frequent first.
pub(crate) fn top_terms(text: &str, n: usize) -> Vec<(String, usize)> {
    let mut terms: Vec<_> = term_freq(text).into_iter().collect();
    terms.sort_by(|a, b| b.1.cmp(&a.1));
    terms.truncate(n);
    terms
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn counts_terms_case_insensitively() {
        let counts = term_freq("A a b");
        assert_eq!(counts["a"], 2);
        assert_eq!(counts["b"], 1);
    }

    #[test]
    fn top_terms_orders_by_count() {
        let top = top_terms("x y y z z z", 2);
        assert_eq!(top[0], ("z".to_string(), 3));
        assert_eq!(top[1], ("y".to_string(), 2));
    }
}
