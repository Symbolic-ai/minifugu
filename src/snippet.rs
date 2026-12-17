//! Short previews of long attribute values, cut on a character boundary.

/// Return at most `max_chars` characters of `text`, with an ellipsis when the text
/// was cut. The cut prefers the last space inside the limit, so a word is not split.
#[allow(dead_code)]
pub(crate) fn preview(text: &str, max_chars: usize) -> String {
    if text.chars().count() <= max_chars {
        return text.to_string();
    }
    if max_chars == 0 {
        return String::new();
    }
    let end = text
        .char_indices()
        .nth(max_chars)
        .map(|(i, _)| i)
        .unwrap_or(text.len());
    let head = &text[..end];
    let cut = match head.rfind(' ') {
        Some(i) if i > 0 => &head[..i],
        _ => head,
    };
    format!("{}…", cut.trim_end())
}

#[cfg(test)]
mod tests {
    use super::preview;

    #[test]
    fn short_text_is_unchanged() {
        assert_eq!(preview("hello", 10), "hello");
    }

    #[test]
    fn long_text_is_cut_on_a_space() {
        assert_eq!(preview("hello brave new world", 12), "hello brave…");
    }

    #[test]
    fn a_long_word_is_cut_on_a_char_boundary() {
        assert_eq!(preview("ééééé", 3), "ééé…");
    }

    #[test]
    fn zero_limit_gives_an_empty_preview() {
        assert_eq!(preview("hello", 0), "");
    }
}
