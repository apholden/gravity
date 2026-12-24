//! Patches a SPIR-V module so that its tessellation level built-ins are `Patch` decorated.
//!
//! The tessellation control shaders write `TessLevelOuter` and `TessLevelInner`, which Vulkan
//! requires to be decorated `Patch`. rust-gpu 0.11 cannot emit that decoration, so the renderer
//! adds it to the words of the module before it creates the shader module.

use std::collections::HashSet;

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

/// Calls `visit` with each well-formed instruction after the header, in order.
///
/// Returns the index of the first word that is not part of such an instruction: the end of the
/// module, or the start of an instruction whose word count is zero or runs past the end.
fn for_each_instruction(code: &[u32], mut visit: impl FnMut(&[u32])) -> usize {
    let mut at = HEADER_WORDS.min(code.len());
    while at < code.len() {
        let count = (code[at] >> 16) as usize;
        if count == 0 || count > code.len() - at {
            break;
        }
        visit(&code[at..at + count]);
        at += count;
    }
    at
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
/// The module is otherwise unchanged. A word count of zero, or one that runs past the end of the
/// code, stops the walk, and the words from there on are copied unchanged. Applying the function
/// again adds nothing.
pub fn decorate_patch_levels(code: &[u32]) -> Vec<u32> {
    let mut patched: HashSet<u32> = HashSet::new();
    for_each_instruction(code, |words| {
        if let Some(id) = patch_id(words) {
            patched.insert(id);
        }
    });

    let mut out = code[..HEADER_WORDS.min(code.len())].to_vec();
    let end = for_each_instruction(code, |words| {
        out.extend_from_slice(words);
        if let Some(id) = tess_level_id(words) {
            if patched.insert(id) {
                out.extend_from_slice(&[(3 << 16) | OP_DECORATE, id, DECORATION_PATCH]);
            }
        }
    });
    out.extend_from_slice(&code[end..]);
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The embedded shader module, as the renderer reads it.
    const SHADER_SPV: &[u8] = include_bytes!("shader.spv");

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
        assert_eq!(decorate_patch_levels(&code), expected);
    }

    #[test]
    fn leaves_other_built_ins_and_decorations_alone() {
        // `Position` (0) is not a tessellation level, and nor is a `Location` decoration.
        let code = module(&[built_in(7, 0), location(8, 1)].concat());

        assert_eq!(decorate_patch_levels(&code), code);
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

        assert_eq!(decorate_patch_levels(&code), code);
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

        let patched = decorate_patch_levels(&code);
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

        let once = decorate_patch_levels(&code);
        assert_eq!(decorate_patch_levels(&once), once);
    }

    #[test]
    fn a_zero_word_count_stops_the_walk_and_copies_the_rest() {
        // The first instruction has word count zero, and a level follows it.
        let mut code = module(&[]);
        code.push(0);
        code.extend_from_slice(&built_in(14, BUILT_IN_TESS_LEVEL_OUTER));

        assert_eq!(decorate_patch_levels(&code), code);
    }

    #[test]
    fn a_truncated_instruction_stops_the_walk_and_copies_the_rest() {
        // A `Decorate` that claims five words but has four, so the walk must stop before it.
        let mut code = module(&[location(16, 0)].concat());
        code.extend_from_slice(&[(5 << 16) | OP_DECORATE, 14, DECORATION_BUILT_IN, 11]);

        assert_eq!(decorate_patch_levels(&code), code);
    }

    #[test]
    fn a_code_without_a_full_header_is_copied() {
        let code = vec![0x0723_0203, 0x0001_0500];

        assert_eq!(decorate_patch_levels(&code), code);
    }

    #[test]
    fn the_embedded_shader_has_patch_on_its_tess_levels() {
        let code = ash::util::read_spv(&mut std::io::Cursor::new(SHADER_SPV))
            .expect("the embedded shader is valid SPIR-V");

        let mut levels = Vec::new();
        for_each_instruction(&code, |words| {
            if let Some(id) = tess_level_id(words) {
                levels.push(id);
            }
        });
        assert!(!levels.is_empty(), "the shader writes tessellation levels");

        let decorated = decorate_patch_levels(&code);
        let mut patched = Vec::new();
        for_each_instruction(&decorated, |words| {
            if let Some(id) = patch_id(words) {
                patched.push(id);
            }
        });
        for id in levels {
            assert!(patched.contains(&id), "id {id} has no Patch decoration");
        }
    }
}
