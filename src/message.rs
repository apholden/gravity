//! Printing error messages safely: text from a scene file or the command line may contain control
//! characters or bidirectional overrides, which would change the terminal or hide what it says.

use std::fmt::Display;
use std::io::{self, Write};

/// The most characters of a message that are printed. A longer message is cut, with "..." added.
pub const MAX_MESSAGE_CHARS: usize = 2000;

/// Whether `c` is printed as an escape rather than as itself.
///
/// Newlines and tabs are kept, and so are all other characters that are not control characters
/// or bidirectional controls.
fn needs_escape(c: char) -> bool {
    if c == '\n' || c == '\t' {
        return false;
    }
    c.is_control()
        || matches!(
            c,
            '\u{061C}'
                | '\u{200E}'
                | '\u{200F}'
                | '\u{202A}'..='\u{202E}'
                | '\u{2066}'..='\u{2069}'
        )
}

/// Returns `text` as it is safe to print: each control character other than `\n` and `\t`, and
/// each bidirectional control, is replaced by a visible escape such as `\u{1b}`.
///
/// At most [`MAX_MESSAGE_CHARS`] characters of `text` are read. If there are more, the result ends
/// with "...".
pub fn printable(text: &str) -> String {
    let mut out = String::new();
    let mut chars = text.chars();
    for c in chars.by_ref().take(MAX_MESSAGE_CHARS) {
        if !needs_escape(c) {
            out.push(c);
        } else if c == '\r' {
            out.push_str("\\r");
        } else {
            out.extend(c.escape_unicode());
        }
    }
    if chars.next().is_some() {
        out.push_str("...");
    }
    out
}

/// Writes `program: message` to standard error, with the message made safe by [`printable`].
///
/// A failed write is ignored, because there is nowhere else to report it. The caller still exits
/// with its own exit code.
pub fn report(program: &str, message: impl Display) {
    let _ = writeln!(
        io::stderr(),
        "{program}: {}",
        printable(&message.to_string())
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn plain_text_and_line_breaks_are_unchanged() {
        let text = "Hello, wörld! 日本語 ß\n\tindented";
        assert_eq!(printable(text), text);
    }

    #[test]
    fn control_characters_are_escaped() {
        assert_eq!(printable("\u{1b}[31mred"), "\\u{1b}[31mred");
        assert_eq!(printable("bell\u{7}"), "bell\\u{7}");
        assert_eq!(printable("carriage\rreturn"), "carriage\\rreturn");
        assert_eq!(printable("\u{85}"), "\\u{85}");
        assert_eq!(printable("nul\0"), "nul\\u{0}");
    }

    #[test]
    fn bidirectional_controls_are_escaped() {
        assert_eq!(printable("\u{061C}"), "\\u{61c}");
        assert_eq!(printable("\u{200E}\u{200F}"), "\\u{200e}\\u{200f}");
        assert_eq!(printable("\u{202A}abc\u{202E}"), "\\u{202a}abc\\u{202e}");
        assert_eq!(printable("\u{2066}x\u{2069}"), "\\u{2066}x\\u{2069}");
    }

    #[test]
    fn long_messages_are_cut_at_the_limit_in_characters() {
        let exact = "a".repeat(MAX_MESSAGE_CHARS);
        assert_eq!(printable(&exact), exact);

        let longer = "a".repeat(MAX_MESSAGE_CHARS + 1);
        assert_eq!(printable(&longer), format!("{exact}..."));

        // Multi-byte characters count once each.
        let accents = "é".repeat(MAX_MESSAGE_CHARS + 1);
        assert_eq!(
            printable(&accents),
            format!("{}...", "é".repeat(MAX_MESSAGE_CHARS))
        );
    }

    #[test]
    fn report_does_not_panic() {
        report("gravity", "a message with an escape: \u{1b}");
    }
}
