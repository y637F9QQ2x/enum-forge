# Enum Forge

Turn the constants a variable is switched on, compared with, bit-tested against or
assigned into an enumeration, and retype the variable with it, in one step.

Right-click `arg1` in `switch (arg1)` and Enum Forge collects `case 0`, `case 1`,
`case 5`, `if (arg1 == 7)` and `if (rax_1 != 9)` (where `rax_1` is a copy of `arg1`),
decides that these are sequential values, proposes

```c
/* Forged by Enum Forge from arg1 in dispatch */
enum dispatch_arg1_t : uint32_t
{
    DISPATCH_ARG1_0x0 = 0x0, /* switch case */
    DISPATCH_ARG1_0x1 = 0x1, /* switch case */
    DISPATCH_ARG1_0x5 = 0x5, /* switch case */
    DISPATCH_ARG1_0x7 = 0x7, /* comparison */
    DISPATCH_ARG1_0x9 = 0x9, /* comparison */
};
```

in a preview where you can rename everything, and on OK defines the type and gives it to
`arg1`. The decompiler then shows `case DISPATCH_ARG1_0x5:` and you rename the members
as you learn what they mean.

## Why

At the time of writing, Binary Ninja has no built-in command that turns the constants a
variable is checked against into an enumeration: you read the `switch` and the
comparisons, type the enumeration by hand and retype the variable. The idea of a
"Create Enum From Variable" command comes from the Binary Ninja team, in the feature
request
[Vector35/binaryninja-api#3497](https://github.com/Vector35/binaryninja-api/issues/3497).
Enum Forge is one small, independent attempt at that workflow as an extension; see
[Prior art](#prior-art) for the work it builds on.

## Installation

Clone or copy this repository into your Binary Ninja user plugins folder
(**Plugins > Open Plugin Folder...**) and restart Binary Ninja:

```
git clone https://github.com/y637F9QQ2x/enum-forge
```

The folder name does not matter. There are no dependencies beyond the Python standard
library and Binary Ninja's Python 3 (3.10 or newer); Binary Ninja build 10601 or newer
is required.

## Usage

Both commands are listed under **Plugins > Enum Forge**, in the right-click menu and in
the command palette.

| Command | Where | What it does |
| --- | --- | --- |
| Forge Enum from Variable... | High Level IL (right-click a variable, or a `switch`, `case` or comparison line) | Forges an enumeration for the variable under the cursor; without one, for the variable the line is about. |
| Forge Enum for Variable... | Any view of a function | Forges an enumeration for the variable under the cursor; without one, lists the function's variables, the ones compared with the most distinct constants first. |

**Which variable.** With Binary Ninja's UI, the variable token under the cursor always
wins. Otherwise Forge Enum from Variable uses the line: on a `switch` line its variable,
on a `case` line the variable of the switch it belongs to, on any other line the
variables compared or tested there, and failing that every variable the line uses. When
a line names several variables, a list shows how many distinct constants each one is
compared with, to help you pick the right one.

In the other views of a function (disassembly, Medium Level IL, Pseudo C, linear), use
Forge Enum for Variable...: it also takes the variable under the cursor when there is one.
With the UI, the function's High Level IL (generated first when it does not exist yet),
the file's types and the constants the variable is compared with are read in a
background task that can be cancelled; the list of variables opens while the task waits
for your choice, and the preview once the task has finished.

## How the values are collected

Enum Forge reads the function's High Level IL in SSA form and records, for the variable:

| IL | recorded | kind |
| --- | --- | --- |
| `switch (x)` with `case K:` | every case value | switch case |
| `x == K`, `x != K` (either way round) | `K` | comparison |
| `x & K` where `K` keeps at most half of the bits, or is a low run of ones (`0x1ffff`) | `K` | bit test |
| `x & K` where `K` keeps more than half of the bits (`x & 0xfffffffb`) | the cleared bits (`4`) | bit clear |
| `(x & M) == K` | `M`, and `K` when it is a pattern inside `M` | bit test |
| `(x & 0xff) == K`, `(x & 0xffff) == K` (a truncation mask) | `K`, as for `x.b == K` | comparison |
| bit test instruction on bit `n` | `1 << n` | bit test |
| `x \| K` | `K` | bit set |
| `x = K` | `K` | assignment |

Zero-extensions, sign-extensions and low-part casts around `x` or `K` are looked through.

**Copies are followed** (setting below): `y = x`, `int32_t y = x` and phi functions
connect SSA versions, and constants compared with a connected version count for `x`.
Because this works on SSA versions, a copy that is later reused for something unrelated
does not leak the constants of its later versions into the enumeration, unless a phi
function joins them. Every version of the variable itself counts, together with the
variables copied into or out of it.

**Ignored on purpose**: truncation masks (`x & 0xff`, `x & 0xffff`, `x & 0xffffffff`,
or a mask with every bit of the operand), `x & 0`, `x | 0` and `x | -1`, and bit indices
outside the operand. The preview lists what was ignored and why. Relational comparisons
(`x < 10`) add no values, but they vote on signedness.

## Flags or sequential values

* **Bit flags** when the variable is used with bit masks (bit tests, sets or clears)
  and every other observed value is a single bit or a union of the tested masks
  (`x == 5` next to `x & 1` and `x & 4`). When unrelated discrete values appear as
  well, the more frequent kind of evidence wins, and switch cases count first.
* **Sequential values** when the values are switch cases: a switch picks one value. This
  holds even for cases that are single bits: `switch (size) { case 1: case 2: case 4:
  case 8: case 0x10: }` is a size, not a flag word.
* Values only compared or assigned one by one are flags when they are at least three
  distinct single bits spread sparsely (`0x10`, `0x20`, `0x40`), and sequential
  otherwise (`1`, `2`, `3`, or arbitrary values such as `7`, `0x51`, `0x100`).

The preview says which rule decided, and the kind can be changed there.

In a flags enumeration, a value that is only compared or assigned and is a combination of
single-bit members (`x == 5` next to `x & 1` and `x & 4`) is not made a member of its
own; the preview lists it as `0x5 = PREFIX_FLAG_0 | PREFIX_FLAG_2`. Multi-bit values used
as masks (`x & 0x30`) stay members (`PREFIX_MASK_0x30`).

## Width and signedness

The enumeration has the width of the variable (1, 2, 4 or 8 bytes), so retyping changes
nothing else about it. A variable of another width (a 16-byte structure, say) is refused.
A variable without a type takes the most common operand size of the observations, or 4
bytes. Values that do not fit the width are left out and listed.

Bit flags are unsigned. Sequential values are signed when they include small negative
numbers (`-1`, `-2`); otherwise the variable's own signedness is kept, then signed or
unsigned comparisons decide, then unsigned is used. Large values with the top bit set
(`0x80000000`, `0xdeadbeef`) read best unsigned unless the variable is signed. A 1- or
2-byte variable of an unsigned type always stays unsigned: in a `uint8_t` opcode,
`0xc3`, `0xe8` and `0xff` are not `-61`, `-24` and `-1`.

## Member names

Members are named after a prefix and their value:

| Kind | Value | Name |
| --- | --- | --- |
| sequential | `0x10` | `PREFIX_0x10` |
| sequential, signed | `-1` (down to `-0x10000`) | `PREFIX_NEG_0x1` |
| sequential, signed | `0x80004005` (far below zero as an `int32_t`) | `PREFIX_0x80004005` |
| flags | `0` | `PREFIX_NONE` |
| flags | a single bit (`0x10`, bit 4) | `PREFIX_FLAG_4` |
| flags | several bits (`0x30`) | `PREFIX_MASK_0x30` |

The prefix is the one you give (in the preview, or for every enumeration in the setting
below), or is derived from the variable: a name you chose (`msgType`) gives `MSG_TYPE`;
an automatic name (`arg2`, `arg_8`, `var_1c`, `rax_1`, `x8`) is combined with the
function name (`PARSE_PACKET_ARG2`, `PARSE_PACKET_ARG_8`). For C++ functions the
unqualified, demangled name is used:
`arg1` of `wil::details::HrToNtStatus` (or of its mangled symbol
`?HrToNtStatus@details@wil@@YAJJ@Z`) gives `HR_TO_NT_STATUS_ARG1`. The enumeration is
named the same way in lower case with a `_t` suffix (`msg_type_t`, `parse_packet_arg2_t`),
with a number added when a type of that name already exists (`parse_packet_arg2_2_t`).

A member name that is already used, in the enumeration or by a member of another
enumeration in the file, gets the first free `_2`, `_3`, ... suffix.

## The preview

The preview shows the variable, the evidence (`6 observations of 6 values: 4 switch
cases, 2 comparisons`), the decisions and why they were made, followed by:

* **Enumeration name** and **Member prefix**;
* **Kind**: detect automatically, sequential values or bit flags;
* **Count constant assignments** and **Retype the variable as the enumeration**;
* the C text of the proposed enumeration, with the evidence of every member as a comment.

Changing an option and pressing OK shows the preview again with the new proposal, so
nothing is applied that you have not seen. Editing the C text (renaming members,
changing values, changing the underlying type) and pressing OK applies the text exactly
as written. The text may use `//` and `/* */` comments, implicit values, the underlying
types `uint8_t` to `int64_t`, plain C types (`unsigned char`, `short`, `int`,
`long long`) and `BYTE`, `WORD`, `DWORD`, `QWORD`, a qualified name after `enum`
(`enum Foo::Color`), and values written as decimal, `0x`,
`0b`, `0o` or C octal literals, earlier member names, parentheses and `| ^ & << >> + -
* / % ~`. Text that cannot be read is shown again with the problem and its line;
changing an option instead starts over from a fresh proposal.

## Existing enumerations

When the variable already has an enumeration type (directly, or through a typedef such as
`FILE_INFORMATION_CLASS` for `enum _FILE_INFORMATION_CLASS`, in which case the variable
keeps its typedef), the preview starts with that enumeration's name, and the observed
values are **added to it**: every existing member
keeps its name and value (the names you gave stay exactly as they are), values that
already have a member are not added again, and new members are appended (with a suffix
when their name is taken). The same happens when you type the name of an existing
enumeration, including a namespaced one such as `Foo::Color` (C++ types imported from
debug information); a new enumeration always gets a plain C name. The preview lists
what is kept, added, renamed or left out because it does not fit the existing width; when
none of the values fits, the enumeration is not used. A type of that name that is not an
enumeration is refused.

Editing the C text of the enumeration the preview shows replaces it with the text as
written. Edited text that names a *different* existing enumeration would wipe out that
enumeration's members, so the preview comes back once with a warning, and only a second
OK with the same text replaces it.

## Undo

Defining or extending the enumeration and retyping the variable are one undo step. If
anything fails on the way, nothing is changed.

## Settings

| Setting | Title | Default | Effect |
| --- | --- | --- | --- |
| `enum_forge.showPreview` | Show Preview Before Applying | on | Shows the preview. Without it, the proposal is applied at once and written to the log. |
| `enum_forge.memberPrefix` | Member Name Prefix | empty | The prefix of every generated member name; empty derives it from the variable. |
| `enum_forge.followCopies` | Follow Variable Copies | on | Counts the constants compared with copies of the variable and SSA versions joined to it by phi functions. |
| `enum_forge.includeAssignments` | Count Constant Assignments | on | Counts constants assigned to the variable as values. The preview can change this for one enumeration, and counts them anyway (and says so) when the variable is never compared with a constant. |
| `enum_forge.retypeVariable` | Retype the Variable | on | Gives the variable the enumeration as its type. The preview can change this for one enumeration. |

Results go to the log and, with the UI, to the status bar of the main window; failures
also open a message box. Without a UI (scripts, headless runs) the proposal is applied
without a preview.

## Limitations

* Local variables and parameters only: data variables (globals) and structure fields
  are not collected.
* Switches on expressions (`switch (x & 3)`, `switch (x - 1)`) and range checks are
  not read as values of `x`.
* Members are generated from values; meaningful names are yours to give.
* Work is capped so that a very large function cannot stall Binary Ninja. A cap that is
  reached is noted in the preview and in the log, and counts then read "at least N":
  * at most 250,000 IL nodes are read per function (reported as "the function is very
    large; only part of it was read", without the number);
  * at most 256 copies (SSA versions or variables) of the variable are followed;
  * at most 100,000 observations are collected for one variable;
  * the variable list offers at most 256 variables (the prompt then says
    "showing 256 of N");
  * more than 1024 distinct values are refused, as they do not look like an
    enumeration;
  * edited C text may hold at most 4096 members and 512 Ki characters.

## Prior art

Enum Forge builds on ideas that others had first. Many thanks to their authors for
sharing them openly:

- [Vector35/binaryninja-api#3497](https://github.com/Vector35/binaryninja-api/issues/3497),
  opened by xusheng6, where plafosse of the Binary Ninja team suggested a "Create Enum
  From Variable" command: scan the IL for the constants a variable is compared with and
  the switches that use it, and create placeholder members to rename. Enum Forge is
  modelled on that suggestion.
- [ida_enums_helper](https://github.com/milankovo/ida_enums_helper) by milankovo (MIT)
  is an IDA Pro plugin for the Hex-Rays decompiler with a similar workflow: it gathers
  the constants that a variable, and the variables it is copied to or from, are
  assigned, compared with or switched on, lets you name the new members in one editable
  list, and retypes the variables. It inspired this extension, and it also handles
  global variables and structure fields, which Enum Forge does not.
- [auto-enum](https://github.com/junron/auto-enum) by junron (MIT), for IDA and Binary
  Ninja, takes a complementary approach: it applies known enumerations to the arguments
  of standard library and API functions.

Enum Forge is a modest helper that covers only part of this ground, and it is not meant
to replace any of these projects. No code from these projects is used; this
implementation follows the public Binary Ninja Python API documentation for High Level
IL and types. Enum Forge is not affiliated with or endorsed by Vector 35, Hex-Rays, or
the authors of ida_enums_helper and auto-enum.

## Development

The algorithms live in `enum_forge/core/` and use only the Python standard library:
collecting observations from IL trees (`extract`), clustering, the flags or sequential
decision (`classify`), width and signedness (`layout`), naming, C text rendering and
parsing (`cenum`), merging into existing enumerations (`merge`) and the pipeline that
ties them together (`forge`). `enum_forge/bn_adapter.py` converts Binary Ninja's HLIL
and types for the core and applies the result, `enum_forge/ui_bridge.py` reads the
variable under the cursor (importing `binaryninjaui` only when a UI exists), and
`enum_forge/plugin.py` registers the settings and commands and runs the preview.

```
python -m pytest tests/
python -m coverage run -m pytest tests/ && python -m coverage report
```

The tests run against fake `binaryninja` and `binaryninjaui` modules in
`tests/fake_binaryninja/`, which model High Level IL (including SSA form), variables,
function symbols (raw and demangled names), enumeration types keyed by qualified names
the way the core keys them, and undo actions. `tests/test_api_conformance.py` compares the
fake's signatures, fields and enum values, and the plugin's calls and the IL operand
names it reads, with the Python sources of an installed Binary Ninja when one is found
(see the variable below to check a specific installation); otherwise it is skipped, as
it is on CI. The core keeps 100% line and branch coverage, and its parsers and planners
are fuzzed with fixed seeds.

| Variable | Effect |
| --- | --- |
| `BN_API_PATH` | directory containing the `binaryninja` package for `tests/test_api_conformance.py` |
| `ENUM_FORGE_PERF` | set to run the wall-clock budget assertions |

## License

Two parts of this repository rely on material that Vector 35 publishes, with thanks;
neither is part of the plugin itself:

* `.github/workflows/release.yml` is the release workflow of
  [Vector35/sample_plugin](https://github.com/Vector35/sample_plugin) (MIT License),
  copied unmodified as its header invites. Its notice is in `.github/PROVENANCE.md`.
* The stand-ins in `tests/fake_binaryninja/` were written for these tests and contain no
  code of Binary Ninja, but they repeat the names, signatures and enumeration values of
  the Binary Ninja Python API
  ([Vector35/binaryninja-api](https://github.com/Vector35/binaryninja-api), MIT License,
  Copyright (c) 2015-2026 Vector 35 Inc) so that the tests can run without Binary Ninja.
  Their notice is in `tests/fake_binaryninja/PROVENANCE.md`.

MIT, see [LICENSE](LICENSE).
