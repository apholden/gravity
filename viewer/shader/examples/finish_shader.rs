//! Finishes the compiled shader: reads the module that `cargo gpu build` writes, adds the `Patch`
//! decorations that it lacks, and writes the result, which is committed as `viewer/src/shader.spv`.
//!
//! The tessellation control shaders write `TessLevelOuter` and `TessLevelInner`, which must be
//! decorated `Patch`. rust-gpu 0.11 cannot emit that decoration.

use std::collections::HashSet;
use std::error::Error;
use std::ffi::OsString;
use std::path::Path;

/// The first word of every SPIR-V module.
const MAGIC: u32 = 0x0723_0203;

/// The words in a SPIR-V header, before the first instruction.
const HEADER_WORDS: usize = 5;

/// The opcode of `OpDecorate`.
const OP_DECORATE: u32 = 71;

/// The decoration `BuiltIn`, which takes the built-in as its operand.
const DECORATION_BUILT_IN: u32 = 11;

/// The decoration `Patch`, which takes no operands.
const DECORATION_PATCH: u32 = 15;

/// The built-in `TessLevelOuter`.
const BUILT_IN_TESS_LEVEL_OUTER: u32 = 11;

/// The built-in `TessLevelInner`.
const BUILT_IN_TESS_LEVEL_INNER: u32 = 12;

/// Calls `visit` with each instruction after the header, in order.
///
/// Returns an error if the code has no full header, or if an instruction has a word count of zero
/// or runs past the end of the code. The error names the index of the word where the walk stopped.
fn for_each_instruction(code: &[u32], mut visit: impl FnMut(&[u32])) -> Result<(), String> {
    if code.len() < HEADER_WORDS {
        return Err(format!(
            "word {}: the header is shorter than {HEADER_WORDS} words",
            code.len()
        ));
    }
    let mut at = HEADER_WORDS;
    while at < code.len() {
        let count = (code[at] >> 16) as usize;
        if count == 0 {
            return Err(format!("word {at}: instruction has a word count of zero"));
        }
        if count > code.len() - at {
            return Err(format!(
                "word {at}: instruction of {count} words runs past the end of the module"
            ));
        }
        visit(&code[at..at + count]);
        at += count;
    }
    Ok(())
}

/// The opcode of an instruction, from its first word.
fn opcode(word: u32) -> u32 {
    word & 0xffff
}

/// The id that an `OpDecorate` of a tessellation level built-in applies to, if `words` is one.
fn tess_level_id(words: &[u32]) -> Option<u32> {
    let is_level = matches!(
        words,
        [
            _,
            _,
            DECORATION_BUILT_IN,
            BUILT_IN_TESS_LEVEL_OUTER | BUILT_IN_TESS_LEVEL_INNER
        ]
    );
    (is_level && opcode(words[0]) == OP_DECORATE).then(|| words[1])
}

/// Whether `words` is an `OpDecorate` of `Patch` on some id, and returns that id if so.
fn patch_id(words: &[u32]) -> Option<u32> {
    match words {
        [_, id, DECORATION_PATCH, ..] if opcode(words[0]) == OP_DECORATE => Some(*id),
        _ => None,
    }
}

/// Returns the words of `code` with an `OpDecorate <id> Patch` added after each `OpDecorate` of
/// a tessellation level built-in, for each id that is not already decorated `Patch`.
///
/// The module is otherwise unchanged. Applying the function again adds nothing.
///
/// Returns an error if `code` is malformed, as `for_each_instruction` reports.
fn decorate_patch_levels(code: &[u32]) -> Result<Vec<u32>, String> {
    let mut patched: HashSet<u32> = HashSet::new();
    for_each_instruction(code, |words| {
        if let Some(id) = patch_id(words) {
            patched.insert(id);
        }
    })?;

    let mut out = code[..HEADER_WORDS].to_vec();
    for_each_instruction(code, |words| {
        out.extend_from_slice(words);
        if let Some(id) = tess_level_id(words) {
            if patched.insert(id) {
                out.extend_from_slice(&[(3 << 16) | OP_DECORATE, id, DECORATION_PATCH]);
            }
        }
    })?;
    Ok(out)
}

/// Reads the words of a little-endian SPIR-V module, which is what rust-gpu writes.
fn from_bytes(bytes: &[u8]) -> Result<Vec<u32>, String> {
    let (words, rest) = bytes.as_chunks::<4>();
    let code: Vec<u32> = words.iter().map(|&word| u32::from_le_bytes(word)).collect();
    if !rest.is_empty() || code.first() != Some(&MAGIC) {
        return Err("not a little-endian SPIR-V module".to_string());
    }
    Ok(code)
}

fn to_bytes(code: &[u32]) -> Vec<u8> {
    code.iter().flat_map(|word| word.to_le_bytes()).collect()
}

fn main() -> Result<(), Box<dyn Error>> {
    // File names need not be UTF-8, so they are kept as they are and shown with `display`.
    let args: Vec<OsString> = std::env::args_os().skip(1).collect();
    let [input, output] = args.as_slice() else {
        return Err("usage: finish_shader <compiled.spv> <finished.spv>".into());
    };
    let (input, output) = (Path::new(input), Path::new(output));
    let bytes =
        std::fs::read(input).map_err(|e| format!("could not read {}: {e}", input.display()))?;
    let code = from_bytes(&bytes).map_err(|e| format!("{}: {e}", input.display()))?;
    let finished = decorate_patch_levels(&code).map_err(|e| format!("{}: {e}", input.display()))?;
    std::fs::write(output, to_bytes(&finished))
        .map_err(|e| format!("could not write {}: {e}", output.display()))?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The shader module that the viewer embeds.
    const COMMITTED: &[u8] = include_bytes!("../../src/shader.spv");

    /// A module with a valid header and the given instruction words.
    fn module(instructions: &[u32]) -> Vec<u32> {
        // The magic number, version 1.5, a generator, the bound and the reserved schema.
        let mut code = vec![0x0723_0203, 0x0001_0500, 0, 20, 0];
        code.extend_from_slice(instructions);
        code
    }

    /// `OpDecorate <id> BuiltIn <builtin>`.
    fn built_in(id: u32, builtin: u32) -> [u32; 4] {
        [(4 << 16) | OP_DECORATE, id, DECORATION_BUILT_IN, builtin]
    }

    /// `OpDecorate <id> Patch`.
    fn patch(id: u32) -> [u32; 3] {
        [(3 << 16) | OP_DECORATE, id, DECORATION_PATCH]
    }

    /// `OpDecorate <id> Location <location>`.
    fn location(id: u32, index: u32) -> [u32; 4] {
        [(4 << 16) | OP_DECORATE, id, 30, index]
    }

    #[test]
    fn adds_patch_after_each_tess_level_built_in() {
        let code = module(
            &[
                built_in(14, BUILT_IN_TESS_LEVEL_OUTER),
                location(16, 0),
                built_in(15, BUILT_IN_TESS_LEVEL_INNER),
            ]
            .concat(),
        );

        let expected = module(
            &[
                built_in(14, BUILT_IN_TESS_LEVEL_OUTER).to_vec(),
                patch(14).to_vec(),
                location(16, 0).to_vec(),
                built_in(15, BUILT_IN_TESS_LEVEL_INNER).to_vec(),
                patch(15).to_vec(),
            ]
            .concat(),
        );
        assert_eq!(decorate_patch_levels(&code), Ok(expected));
    }

    #[test]
    fn leaves_other_built_ins_and_decorations_alone() {
        // `Position` (0) is not a tessellation level, and nor is a `Location` decoration.
        let code = module(&[built_in(7, 0), location(8, 1)].concat());

        assert_eq!(decorate_patch_levels(&code), Ok(code));
    }

    #[test]
    fn does_not_patch_an_id_that_already_has_patch() {
        let code = module(
            &[
                patch(14).to_vec(),
                built_in(14, BUILT_IN_TESS_LEVEL_OUTER).to_vec(),
            ]
            .concat(),
        );

        assert_eq!(decorate_patch_levels(&code), Ok(code));
    }

    #[test]
    fn adds_one_patch_per_id_even_when_it_is_built_in_twice() {
        let code = module(
            &[
                built_in(14, BUILT_IN_TESS_LEVEL_OUTER),
                built_in(14, BUILT_IN_TESS_LEVEL_OUTER),
            ]
            .concat(),
        );

        let patched = decorate_patch_levels(&code).unwrap();
        assert_eq!(patched.iter().filter(|&&w| w == 14).count(), 3);
    }

    #[test]
    fn is_idempotent() {
        let code = module(
            &[
                built_in(14, BUILT_IN_TESS_LEVEL_OUTER),
                built_in(15, BUILT_IN_TESS_LEVEL_INNER),
            ]
            .concat(),
        );

        let once = decorate_patch_levels(&code).unwrap();
        assert_eq!(decorate_patch_levels(&once).unwrap(), once);
    }

    #[test]
    fn a_zero_word_count_is_an_error() {
        // The first instruction has word count zero, and a level follows it.
        let mut code = module(&[]);
        code.push(0);
        code.extend_from_slice(&built_in(14, BUILT_IN_TESS_LEVEL_OUTER));

        assert_eq!(
            decorate_patch_levels(&code),
            Err("word 5: instruction has a word count of zero".to_string())
        );
    }

    #[test]
    fn a_truncated_instruction_is_an_error() {
        // A `Decorate` that claims five words but has four, so the walk must stop before it.
        let mut code = module(&location(16, 0));
        code.extend_from_slice(&[(5 << 16) | OP_DECORATE, 14, DECORATION_BUILT_IN, 11]);

        assert_eq!(
            decorate_patch_levels(&code),
            Err("word 9: instruction of 5 words runs past the end of the module".to_string())
        );
    }

    #[test]
    fn a_code_without_a_full_header_is_an_error() {
        let code = vec![0x0723_0203, 0x0001_0500];

        assert_eq!(
            decorate_patch_levels(&code),
            Err("word 2: the header is shorter than 5 words".to_string())
        );
    }

    #[test]
    fn words_survive_a_round_trip_through_bytes() {
        let code = module(&patch(14));

        assert_eq!(from_bytes(&to_bytes(&code)), Ok(code));
    }

    #[test]
    fn bytes_that_are_not_little_endian_spirv_are_errors() {
        assert!(from_bytes(&[]).is_err());
        assert!(from_bytes(&[0x03, 0x02, 0x23]).is_err());
        assert!(from_bytes(&[0x07, 0x23, 0x02, 0x03]).is_err());
    }

    #[test]
    fn the_committed_shader_is_finished() {
        let code = from_bytes(COMMITTED).expect("the committed shader is SPIR-V");

        let mut levels = 0;
        for_each_instruction(&code, |words| {
            levels += usize::from(tess_level_id(words).is_some());
        })
        .expect("the committed shader is well-formed");
        assert!(levels > 0, "the shader writes tessellation levels");
        assert!(
            decorate_patch_levels(&code).unwrap() == code,
            "viewer/src/shader.spv has no Patch decorations: run the finish_shader example"
        );
    }
}
