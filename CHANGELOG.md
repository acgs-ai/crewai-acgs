# Changelog

All notable changes to this project are documented in this file.
The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and the project uses
[Semantic Versioning](https://semver.org/). Entries for new releases are generated with `cz bump`.

## [Unreleased]

### Security

- A control character inside a tool name, an argument name or an argument value could hide a rule keyword.
  Python treats several of them as whitespace (vertical tab, form feed, U+001C to U+001F, NEL), so inside a
  word they split the word in two: `del<VT>ete` did not match a `delete` keyword and the call was allowed.
  Removing the character is not enough either: in `del<ESC>[0mete`, the visible rest of the escape sequence
  stays inside the word.
- **Behaviour change:** a tool call is now denied if its tool name, any argument name or any argument value,
  at any nesting depth, contains a control character (category Cc, except tab, newline and carriage return),
  whether or not a rule keyword matches. This also denies text with a single form feed or a raw terminal
  colour code. Pass your own `tool_call_formatter` if your tools legitimately receive such values.
- Checking whether an argument value is a single identifier no longer takes exponential time on crafted
  values.

Not covered:

- Tab, newline and carriage return, and whitespace characters that are not control characters, such as
  no-break space, U+2028 or ideographic space. They are always read as word separators, like an ordinary
  space, so `del<CR>ete` and `del<NBSP>ete` do not match a `delete` keyword.
- Any other invisible character. Only control characters are handled here. Zero-width space and similar
  characters are not removed by acgs-lite 3.x, and characters such as the Hangul filler (U+3164) are not
  removed by any supported acgs-lite version.
- Values and argument names that are not strings, mappings or sequences (for example `bytes`, sets or
  dataclass instances). They are rendered with `str()`, which may escape control characters.

## 0.2.0 (2026-11-20)

### Added

- Offline `examples/deny_and_audit.py`: one allowed and one denied CrewAI tool call, with an application audit trail.
- Regression coverage for JSON-native arguments and bytes/bytearray formatting against acgs-lite 4.0.0.

### Changed

- The locked test environment resolves acgs-lite 4.0.0; the CI `test-min` job keeps testing the 3.0.1 floor.
  Runtime support remains `acgs-lite>=3.0.1,<5` and default compatibility behavior is unchanged.
- Document the compatibility matrix and acgs-lite 4.x production signing and JSON-only payload requirements.

## 0.1.0 (2026-10-20)

### Added

- `ACGSToolCallHook`, which registers CrewAI `PRE_TOOL_CALL` and `POST_TOOL_CALL` hooks that check each tool call
  against an ACGS constitution. Denied calls raise `HookAborted`; the agent receives the ACGS reason as the tool
  result.
- `on_review` (`"deny"`, `"human_input"` or a callable) for calls that only match review rules.
- Fail-closed handling: any error while evaluating or reviewing a call denies it.
- `format_tool_call`, the documented text representation of a tool call that ACGS rules are evaluated against.
