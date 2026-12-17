//! Small text statistics used for diagnostics.
//! [TEST] SYM-10093: test change for the watcher resume across a push.

/// Word and line counts for one text, from one pass.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct TextStats {
    pub words: usize,
    pub lines: usize,
    pub longest_word: usize,
}

/// Counts the words and lines of `text`.
pub(crate) fn text_stats(text: &str) -> TextStats {
    let mut words = 0;
    let mut longest_word = 0;
    for word in text.split_whitespace() {
        words += 1;
        longest_word = longest_word.max(word.len());
    }
    TextStats {
        words,
        lines: text.lines().count(),
        longest_word,
    }
}

/// The average word length, rounded down.
pub(crate) fn average_word_len(text: &str) -> usize {
    let stats = text_stats(text);
    if stats.words == 0 {
        return 0;
    }
    let total: usize = text.split_whitespace().map(str::len).sum();
    total / stats.words
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn counts_words_and_lines() {
        let stats = text_stats("one two\nthree");
        assert_eq!(stats.words, 3);
        assert_eq!(stats.lines, 2);
        assert_eq!(stats.longest_word, 5);
    }

    #[test]
    fn average_of_simple_text() {
        assert_eq!(average_word_len("ab abcd"), 3);
    }
}
