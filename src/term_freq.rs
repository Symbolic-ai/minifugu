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

/// Terms that appear exactly once in `text`, sorted.
pub(crate) fn hapax_terms(text: &str) -> Vec<String> {
    let mut once: Vec<String> = term_freq(text)
        .into_iter()
        .filter(|(_, count)| *count == 1)
        .map(|(term, _)| term)
        .collect();
    once.sort();
    once
}

/// The share of distinct terms over all terms, from 0.0 to 1.0.
pub(crate) fn type_token_ratio(text: &str) -> f64 {
    let total = text.split_whitespace().count();
    if total == 0 {
        return 0.0;
    }
    term_freq(text).len() as f64 / total as f64
}

/// Terms shared by both texts, sorted.
pub(crate) fn shared_terms(a: &str, b: &str) -> Vec<String> {
    let left = term_freq(a);
    let right = term_freq(b);
    let mut shared: Vec<String> = left
        .keys()
        .filter(|term| right.contains_key(*term))
        .cloned()
        .collect();
    shared.sort();
    shared
}

/// Jaccard similarity of the term sets of two texts.
pub(crate) fn jaccard(a: &str, b: &str) -> f64 {
    let left = term_freq(a);
    let right = term_freq(b);
    let union = left.keys().chain(right.keys()).collect::<std::collections::HashSet<_>>().len();
    if union == 0 {
        return 0.0;
    }
    shared_terms(a, b).len() as f64 / union as f64
}

#[cfg(test)]
mod more_tests {
    use super::*;

    #[test]
    fn hapax_terms_are_sorted() {
        assert_eq!(hapax_terms("b a a c"), vec!["b".to_string(), "c".to_string()]);
    }

    #[test]
    fn type_token_ratio_of_empty_text_is_zero() {
        assert_eq!(type_token_ratio(""), 0.0);
    }

    #[test]
    fn shared_terms_of_two_texts() {
        assert_eq!(shared_terms("a b c", "c d a"), vec!["a".to_string(), "c".to_string()]);
    }

    #[test]
    fn jaccard_of_identical_texts_is_one() {
        assert_eq!(jaccard("a b", "b a"), 1.0);
    }
}
