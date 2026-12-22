from __future__ import annotations

import dataclasses

import binaryninja as bn
import binaryninjaui as ui
import pytest
from hlil_builder import HLIL
from scenarios import dispatch

from enum_forge import bn_adapter as adapter
from enum_forge import plugin
from enum_forge.core.extract import Collection
from enum_forge.core.iltree import POLL_INTERVAL

NAME = "Enumeration name:"
PREFIX = "Member prefix:"
KIND = "Kind:"
ASSIGN = "Count constant assignments"
TEXT = "Enumeration (edit names or values; the text is applied as shown):"


@pytest.fixture(autouse=True)
def settings():
    plugin._register_settings()
    yield bn.Settings()


def retype_prompt(name="arg1"):
    return f"Retype {name} as the enumeration"


def last_form():
    return bn.forms[-1]


def field(form, prompt):
    for item in form["fields"]:
        if getattr(item, "prompt", None) == prompt:
            return item
    raise KeyError(prompt)


def labels(form):
    return [item for item in form["fields"] if isinstance(item, str)]


def edit(transform):
    """A form answer that edits the C text with ``transform``."""

    def answer(fields):
        text = next(item for item in fields if getattr(item, "prompt", None) == TEXT)
        return {TEXT: transform(text.default)}

    return answer


# ------------------------------------------------------------------ preview


def test_preview_then_apply_from_a_switch_line():
    program = dispatch()
    ui.show(program.bv, function=program.func)  # a UI window, no variable under the cursor
    bn.queue_answers("get_form_input", True)
    plugin.forge_from_line(program.bv, program.statements[0])
    form = last_form()
    assert form["title"] == "Enum Forge: Forge Enum"
    assert labels(form)[:4] == [
        "Variable: arg1 (uint32_t) in dispatch",
        "Evidence: 6 observations of 6 values (4 switch cases, 2 comparisons).",
        "Kind: sequential (the values are 4 switch cases).",
        "Layout: 4 bytes, unsigned (the variable is 4 bytes wide; keeps the variable's unsigned type).",
    ]
    assert "Copies followed: 1 other variable." in labels(form)
    assert None in form["fields"]
    assert field(form, NAME).default == "dispatch_arg1_t" and field(form, PREFIX).default == "DISPATCH_ARG1"
    assert field(form, KIND).choices == ["Detect automatically (sequential values)", "Sequential values", "Bit flags"]
    assert field(form, KIND).default == 0 and field(form, ASSIGN).default is True and field(form, retype_prompt()).default
    assert field(form, TEXT).default.startswith("/* Forged by Enum Forge from arg1 in dispatch */\nenum dispatch_arg1_t : uint32_t")
    assert str(program.cmd.type) == "enum dispatch_arg1_t"
    assert bn.logs("info", "arg1 in dispatch: created dispatch_arg1_t with 6 members; arg1 is now dispatch_arg1_t")
    assert ui.status_messages[-1][0] == "Enum Forge: arg1 in dispatch: created dispatch_arg1_t with 6 members; arg1 is now dispatch_arg1_t"
    assert program.bv.undo_depth == 1 and not bn.message_boxes


def test_cancelling_the_preview_changes_nothing():
    program = dispatch()
    bn.queue_answers("get_form_input", False)
    plugin.forge_from_line(program.bv, program.statements[0])
    assert program.bv.get_type_by_name("dispatch_arg1_t") is None and not bn.message_boxes and not bn.logs("warn")


def test_changing_options_shows_the_preview_again():
    program = dispatch()
    bn.queue_answers("get_form_input", {PREFIX: "CMD", NAME: "command_t"}, True)
    plugin.forge_from_line(program.bv, program.statements[0])
    first, second = bn.forms
    assert "CMD_0x5 = 0x5," in field(second, TEXT).default
    assert field(second, NAME).default == "command_t" and field(second, PREFIX).default == "CMD"
    assert "The preview was updated for the new options." in labels(second)
    members = program.bv.get_type_by_name("command_t").members
    assert [m.name for m in members][:2] == ["CMD_0x0", "CMD_0x1"]


def test_the_kind_and_assignment_options():
    program = dispatch()
    bn.queue_answers("get_form_input", {KIND: 2, ASSIGN: False}, True)
    plugin.forge_from_line(program.bv, program.statements[0])
    second = bn.forms[1]
    assert field(second, KIND).default == 2 and field(second, ASSIGN).default is False
    assert "DISPATCH_ARG1_NONE = 0x0," in field(second, TEXT).default
    assert "Kind: flags (chosen instead of the detected sequential values)." in labels(second)
    names = [m.name for m in program.bv.get_type_by_name("dispatch_arg1_t").members]
    assert names[:3] == ["DISPATCH_ARG1_NONE", "DISPATCH_ARG1_FLAG_0", "DISPATCH_ARG1_FLAG_1"]


def test_an_option_that_cannot_be_used_is_explained():
    program = dispatch()
    program.bv.define_user_type("HANDLE", bn.Type.int(8))
    bn.queue_answers("get_form_input", {NAME: "HANDLE"}, True)
    plugin.forge_from_line(program.bv, program.statements[0])
    second = bn.forms[1]
    assert any(line.startswith("Not changed: a type named HANDLE already exists") for line in labels(second))
    assert field(second, NAME).default == "dispatch_arg1_t"
    assert program.bv.get_type_by_name("dispatch_arg1_t") is not None


def test_edited_text_is_applied_as_written():
    program = dispatch()
    bn.queue_answers("get_form_input", edit(lambda text: text.replace("DISPATCH_ARG1_0x0", "CMD_PING")))
    plugin.forge_from_line(program.bv, program.statements[0])
    members = program.bv.get_type_by_name("dispatch_arg1_t").members
    assert members[0].name == "CMD_PING" and len(bn.forms) == 1


def test_unreadable_edited_text_is_shown_again():
    program = dispatch()
    broken = edit(lambda text: text.replace("= 0x5,", "= 0x5 +,"))
    fixed = edit(lambda text: text.replace("= 0x5 +,", "= 0x6,"))
    bn.queue_answers("get_form_input", broken, fixed)
    plugin.forge_from_line(program.bv, program.statements[0])
    second = bn.forms[1]
    assert "= 0x5 +," in field(second, TEXT).default
    assert any(line.startswith("The edited text cannot be applied: line ") for line in labels(second))
    values = [m.value for m in program.bv.get_type_by_name("dispatch_arg1_t").members]
    assert 6 in values and 5 not in values


def test_unreadable_text_is_not_silently_replaced_by_the_proposal():
    program = dispatch()
    broken = edit(lambda text: text.replace("};", "} junk;"))
    bn.queue_answers("get_form_input", broken, True, False)
    plugin.forge_from_line(program.bv, program.statements[0])
    assert len(bn.forms) == 3 and program.bv.get_type_by_name("dispatch_arg1_t") is None


def test_changing_an_option_after_unreadable_text_starts_again():
    program = dispatch()
    broken = edit(lambda text: text.replace("};", "} junk;"))
    bn.queue_answers("get_form_input", broken, {PREFIX: "NEW"}, True)
    plugin.forge_from_line(program.bv, program.statements[0])
    assert field(bn.forms[2], TEXT).default.count("NEW_") == 6
    assert program.bv.get_type_by_name("dispatch_arg1_t") is not None


def test_an_option_change_that_fails_keeps_the_edited_text():
    program = dispatch()
    program.bv.define_user_type("HANDLE", bn.Type.int(8))
    broken = edit(lambda text: text.replace("};", "} junk;"))
    bn.queue_answers("get_form_input", broken, {NAME: "HANDLE"}, False)
    plugin.forge_from_line(program.bv, program.statements[0])
    third = bn.forms[2]
    assert "} junk;" in field(third, TEXT).default
    assert any(line.startswith("Not changed: a type named HANDLE") for line in labels(third))


def test_the_preview_gives_up_eventually():
    program = dispatch()
    broken = edit(lambda text: "enum broken {")
    bn.queue_answers("get_form_input", *([broken] * plugin.MAX_REVIEW_ROUNDS))
    plugin.forge_from_line(program.bv, program.statements[0])
    assert bn.message_boxes[-1]["text"] == "the preview was shown too many times without a decision"


def test_retype_can_be_turned_off_in_the_preview():
    program = dispatch()
    bn.queue_answers("get_form_input", {retype_prompt(): False})
    plugin.forge_from_line(program.bv, program.statements[0])
    assert str(program.cmd.type) == "uint32_t" and program.bv.get_type_by_name("dispatch_arg1_t") is not None
    assert bn.logs("info", "created dispatch_arg1_t with 6 members")[-1].endswith("6 members")


def test_form_results_given_as_bytes_are_decoded():
    program = dispatch()

    def as_bytes(fields):
        for item in fields:
            if getattr(item, "prompt", None) == NAME:
                item._accept = lambda value: value  # the core may hand back raw bytes
        return {NAME: "caf\xe9_t".encode("utf-8")}

    bn.queue_answers("get_form_input", as_bytes, True)
    plugin.forge_from_line(program.bv, program.statements[0])
    assert field(bn.forms[1], NAME).default == "caf__t"  # decoded, then made an identifier
    assert program.bv.get_type_by_name("caf__t") is not None


def test_merging_into_the_enumeration_the_variable_already_has():
    program = dispatch()
    program.bv.define_user_type("cmd_t", bn.Type.enumeration(members=[("CMD_IDLE", 0), ("CMD_GO", 5)], width=4))
    program.func.create_user_var(program.cmd, bn.Type.named_type_from_registered_type(program.bv, "cmd_t"), "arg1")
    bn.queue_answers("get_form_input", True)
    plugin.forge_from_line(program.bv, program.statements[0])
    form = last_form()
    assert field(form, NAME).default == "cmd_t"
    assert "Note: cmd_t already exists with 2 members: 4 new members are appended and no existing member is renamed." in labels(form)
    names = [m.name for m in program.bv.get_type_by_name("cmd_t").members]
    assert names[:2] == ["CMD_IDLE", "CMD_GO"] and len(names) == 6
    assert bn.logs("info", "added 4 members to cmd_t")
    assert bn.logs("info", "cmd_t: cmd_t already exists with 2 members")


def test_replacing_an_enumeration_with_edited_text():
    program = dispatch()
    program.bv.define_user_type("cmd_t", bn.Type.enumeration(members=[("OLD", 0)], width=4))
    bn.queue_answers("get_form_input", edit(lambda text: "enum cmd_t : uint32_t { FRESH = 3 };"), True)
    plugin.forge_from_line(program.bv, program.statements[0])
    second = bn.forms[1]  # cmd_t is not the enumeration the preview proposed: OK once more replaces it
    assert field(second, TEXT).default == "enum cmd_t : uint32_t { FRESH = 3 };"
    assert (
        "cmd_t already exists with 1 member and is not the enumeration this preview proposed: press OK again to "
        "replace all of its members with the text, or change the name."
    ) in labels(second)
    assert [m.name for m in program.bv.get_type_by_name("cmd_t").members] == ["FRESH"]
    assert bn.logs("info", "redefined cmd_t with 1 member; arg1 is now cmd_t")


def test_another_enumeration_is_not_replaced_without_the_second_ok():
    program = dispatch()
    program.bv.define_user_type("cmd_t", bn.Type.enumeration(members=[("USER_NAMED", 0), ("ALSO_MINE", 1)], width=4))
    bn.queue_answers("get_form_input", edit(lambda text: text.replace("dispatch_arg1_t", "cmd_t")), False)
    plugin.forge_from_line(program.bv, program.statements[0])
    assert len(bn.forms) == 2 and any(line.startswith("cmd_t already exists with 2 members") for line in labels(bn.forms[1]))
    assert [m.name for m in program.bv.get_type_by_name("cmd_t").members] == ["USER_NAMED", "ALSO_MINE"]
    assert str(program.cmd.type) == "uint32_t" and program.bv.get_type_by_name("dispatch_arg1_t") is None


def test_a_changed_text_after_the_warning_is_checked_again():
    program = dispatch()
    program.bv.define_user_type("cmd_t", bn.Type.enumeration(members=[("OLD", 0)], width=4))
    program.bv.define_user_type("other_t", bn.Type.enumeration(members=[("KEEP", 0)], width=4))
    bn.queue_answers(
        "get_form_input",
        edit(lambda text: "enum cmd_t { A = 1 };"),
        edit(lambda text: "enum other_t { B = 2 };"),  # a different enumeration: warned again
        edit(lambda text: "enum fresh_t { C = 3 };"),  # a new name needs no confirmation
    )
    plugin.forge_from_line(program.bv, program.statements[0])
    assert len(bn.forms) == 3
    assert any(line.startswith("other_t already exists with 1 member") for line in labels(bn.forms[2]))
    assert [m.name for m in program.bv.get_type_by_name("cmd_t").members] == ["OLD"]
    assert [m.name for m in program.bv.get_type_by_name("other_t").members] == ["KEEP"]
    assert [m.name for m in program.bv.get_type_by_name("fresh_t").members] == ["C"]


def test_editing_the_text_of_the_merged_enumeration_needs_no_second_ok():
    program = dispatch()
    program.bv.define_user_type("cmd_t", bn.Type.enumeration(members=[("CMD_IDLE", 0), ("CMD_GO", 5)], width=4))
    program.func.create_user_var(program.cmd, bn.Type.named_type_from_registered_type(program.bv, "cmd_t"), "arg1")
    bn.queue_answers("get_form_input", edit(lambda text: text.replace("DISPATCH_ARG1_0x7", "CMD_SEVEN")))
    plugin.forge_from_line(program.bv, program.statements[0])
    assert len(bn.forms) == 1
    names = [m.name for m in program.bv.get_type_by_name("cmd_t").members]
    assert names[:2] == ["CMD_IDLE", "CMD_GO"] and "CMD_SEVEN" in names
    assert bn.logs("info", "redefined cmd_t with 6 members")


def test_merging_into_a_namespaced_enumeration_through_the_preview():
    program = dispatch()
    name = bn.QualifiedName(["Foo", "Color"])
    program.bv.define_user_type(name, bn.Type.enumeration(members=[("RED", 0), ("GREEN", 1)], width=4))
    program.func.create_user_var(program.cmd, bn.Type.named_type_from_registered_type(program.bv, name), "arg1")
    bn.queue_answers("get_form_input", True)
    plugin.forge_from_line(program.bv, program.statements[0])
    form = last_form()
    assert field(form, NAME).default == "Foo::Color"
    assert field(form, TEXT).default.splitlines()[1] == "enum Foo::Color : uint32_t"
    members = [m.name for m in program.bv.get_type_by_name(name).members]
    assert members[:2] == ["RED", "GREEN"] and len(members) == 6
    assert len(program.bv.types) == 1 and bn.logs("info", "added 4 members to Foo::Color")


# --------------------------------------------------------- without preview


def test_without_the_preview_the_proposal_is_applied_and_logged(settings):
    settings.set_bool(plugin.SETTING_PREVIEW, False)
    settings.set_string(plugin.SETTING_PREFIX, "OP")
    program = dispatch()
    plugin.forge_from_line(program.bv, program.statements[0])
    assert not bn.forms
    assert [m.name for m in program.bv.get_type_by_name("dispatch_arg1_t").members][0] == "OP_0x0"
    assert bn.logs("info", "arg1 in dispatch: Evidence: 6 observations")
    assert bn.logs("info", "enum dispatch_arg1_t : uint32_t")


def test_settings_for_assignments_copies_and_retyping(settings):
    settings.set_bool(plugin.SETTING_PREVIEW, False)
    settings.set_bool(plugin.SETTING_ASSIGNMENTS, False)
    settings.set_bool(plugin.SETTING_FOLLOW_COPIES, False)
    settings.set_bool(plugin.SETTING_RETYPE, False)
    program = dispatch()
    plugin.forge_from_line(program.bv, program.statements[0])
    values = [m.value for m in program.bv.get_type_by_name("dispatch_arg1_t").members]
    assert values == [0, 1, 2, 5, 7]  # rax_1 != 9 is not counted without following copies
    assert str(program.cmd.type) == "uint32_t"


def test_a_variable_with_only_assignments_needs_the_assignment_setting(settings):
    settings.set_bool(plugin.SETTING_PREVIEW, False)
    settings.set_bool(plugin.SETTING_ASSIGNMENTS, False)
    program = dispatch()
    ui.show(program.bv, local_var=bn.CoreVariable(0, 0, -0x14))
    plugin.forge_for_function(program.bv, program.func)
    assert bn.message_boxes[-1]["text"] == "the variable is only assigned constants; count assignments to use them"


def test_the_preview_counts_assignments_when_nothing_else_was_found(settings):
    settings.set_bool(plugin.SETTING_ASSIGNMENTS, False)
    program = dispatch()
    ui.show(program.bv, local_var=bn.CoreVariable(0, 0, -0x14))
    bn.queue_answers("get_form_input", True)
    plugin.forge_for_function(program.bv, program.func)
    form = last_form()
    assert "Constant assignments are counted because the variable is not compared with any constant." in labels(form)
    assert field(form, ASSIGN).default is True
    assert [m.name for m in program.bv.get_type_by_name("count_t").members] == ["COUNT_0x0"]  # "count" is no automatic name


def test_other_planning_failures_open_no_preview():
    program = dispatch(cmd_type=bn.Type.pointer(None, bn.Type.int(1), width=16))
    plugin.forge_from_line(program.bv, program.statements[0])
    assert not bn.forms
    assert bn.message_boxes[-1]["text"] == "the variable is 16 bytes wide; an enumeration must be 1, 2, 4 or 8 bytes"


def test_headless_runs_apply_directly():
    bn.set_ui_enabled(False)
    program = dispatch(ready=False)
    plugin.forge_from_line(program.bv, program.statements[0])
    assert not bn.forms and not bn.BackgroundTaskThread.started
    assert program.bv.get_type_by_name("dispatch_arg1_t") is not None and not ui.status_messages


def test_headless_runs_ask_the_choice_and_apply_directly():
    bn.set_ui_enabled(False)
    program = dispatch()
    bn.queue_answers("get_choice_input", 1)
    plugin.forge_for_function(program.bv, program.func)
    assert not bn.BackgroundTaskThread.started and not bn.main_thread_calls and not bn.forms
    assert str(program.flags.type) == "enum flags_t"


def test_headless_failures_are_logged_without_dialogs():
    bn.set_ui_enabled(False)
    program = dispatch()
    plugin.forge_for_function(program.bv, program.func)  # several candidates, no answer: cancelled
    h = HLIL(program.func)
    h.install(h.block(h.ret()))
    plugin.forge_for_function(program.bv, program.func)
    assert bn.logs("warn", "Forge Enum for Variable: no variable of dispatch") and not bn.message_boxes


# -------------------------------------------------------- function command


def test_function_command_uses_the_cursor_variable():
    program = dispatch()
    ui.show(program.bv, function=program.func, local_var=bn.CoreVariable(0, 0, -0x18))
    bn.queue_answers("get_form_input", True)
    plugin.forge_for_function(program.bv, program.func)
    assert not [call for call in bn.interaction_calls if call[0] == "get_choice_input"]
    assert [m.name for m in program.bv.get_type_by_name("flags_t").members] == ["FLAGS_FLAG_0", "FLAGS_FLAG_2", "FLAGS_FLAG_4"]
    assert str(program.flags.type) == "enum flags_t"


def test_function_command_lists_the_candidates():
    program = dispatch()
    bn.queue_answers("get_choice_input", 0)
    bn.queue_answers("get_form_input", True)
    plugin.forge_for_function(program.bv, program.func)
    name, (prompt, title, choices) = [call for call in bn.interaction_calls if call[0] == "get_choice_input"][0]
    assert title == "Enum Forge" and prompt == "Forge an enumeration from which variable of dispatch?"
    assert choices[0] == "arg1 (uint32_t): 5 values; switch case x4, comparison"
    assert str(program.cmd.type) == "enum dispatch_arg1_t"


def test_choice_labels_are_latin_1_safe():
    program = dispatch()
    program.func._var_names[program.cmd._identity] = "δelta"
    bn.queue_answers("get_choice_input", None)
    plugin.forge_for_function(program.bv, program.func)
    _, (_, _, choices) = [call for call in bn.interaction_calls if call[0] == "get_choice_input"][0]
    assert choices[0].startswith("?elta (uint32_t)")
    assert not bn.message_boxes  # dismissing the list is not an error


def test_the_cursor_of_another_function_is_ignored():
    program = dispatch()
    elsewhere = program.bv.add_function(0x402000, name="elsewhere")
    ui.show(program.bv, function=elsewhere, local_var=bn.CoreVariable(0, 0, -0x18))
    bn.queue_answers("get_choice_input", 0)
    bn.queue_answers("get_form_input", True)
    plugin.forge_for_function(program.bv, program.func)
    assert [call for call in bn.interaction_calls if call[0] == "get_choice_input"]
    assert str(program.cmd.type) == "enum dispatch_arg1_t" and str(program.flags.type) == "uint32_t"


def test_the_cursor_of_another_view_is_ignored():
    program = dispatch()
    ui.show(object(), local_var=bn.CoreVariable(0, 0, -0x18))
    bn.queue_answers("get_choice_input", 0)
    bn.queue_answers("get_form_input", True)
    plugin.forge_for_function(program.bv, program.func)
    assert str(program.cmd.type) == "enum dispatch_arg1_t"


# ------------------------------------------------------- background HLIL


GENERATING = "Enum Forge: generating the High Level IL of dispatch"
READING = "Enum Forge: reading the High Level IL of dispatch"
CHOOSING = "Enum Forge: choosing a variable of dispatch"


def collecting(name):
    return f"Enum Forge: collecting the evidence for {name} in dispatch"


def test_missing_hlil_is_generated_in_a_background_task():
    program = dispatch(ready=False)
    bn.queue_answers("get_choice_input", 1)
    bn.queue_answers("get_form_input", True)
    plugin.forge_for_function(program.bv, program.func)
    (task,) = bn.BackgroundTaskThread.started
    assert task.progress_texts == [GENERATING, GENERATING, READING, CHOOSING, collecting("flags")]
    assert task.can_cancel is True and task.finished and not task.cancelled
    assert len(bn.main_thread_calls) == 2 and program.func.hlil_requests >= 1  # the choice, then the preview
    assert str(program.flags.type) == "enum flags_t"


def test_the_evidence_is_read_in_a_cancellable_task_that_ends_before_the_preview():
    program = dispatch()  # High Level IL ready: the reading still runs in the task
    finished_at_preview = []

    def answer(fields):
        finished_at_preview.append([task.finished for task in bn.BackgroundTaskThread.started])
        return True

    bn.queue_answers("get_form_input", answer)
    plugin.forge_from_line(program.bv, program.statements[0])
    (task,) = bn.BackgroundTaskThread.started
    assert task.can_cancel is True and finished_at_preview == [[True]]
    assert task.progress_texts[-2:] == [READING, collecting("arg1")]  # no choice needed on a switch line
    assert len(bn.main_thread_calls) == 1  # the preview only
    assert str(program.cmd.type) == "enum dispatch_arg1_t" and not bn.message_boxes


def _record_main_thread(monkeypatch):
    """Run main-thread callbacks as the fake does, recording in the returned list whether one is running."""
    running = []

    def execute_and_wait(func):
        bn.main_thread_calls.append(func)
        running.append(True)
        try:
            func()
        finally:
            running.pop()

    monkeypatch.setattr(bn, "execute_on_main_thread_and_wait", execute_and_wait)
    return running


def test_only_the_prompts_run_on_the_main_thread(monkeypatch):
    """The whole-function evidence walk stays in the cancellable task, also after a choice of variable."""
    program = dispatch()
    on_main = _record_main_thread(monkeypatch)
    events = []
    collect = adapter.collect_observations

    def collecting_observations(*args, **kwargs):
        task = bn.BackgroundTaskThread.started[0]
        events.append(("collect", bool(on_main), task.finished, task.progress, callable(kwargs.get("should_stop"))))
        return collect(*args, **kwargs)

    def choose(prompt, title, choices):
        task = bn.BackgroundTaskThread.started[0]
        events.append(("choice", bool(on_main), task.finished, task.progress))
        return 0

    def preview(fields):
        events.append(("preview", bool(on_main), bn.BackgroundTaskThread.started[0].finished))
        return True

    monkeypatch.setattr(adapter, "collect_observations", collecting_observations)
    monkeypatch.setattr(bn, "get_choice_input", choose)
    bn.queue_answers("get_form_input", preview)
    plugin.forge_for_function(program.bv, program.func)
    assert events == [
        ("choice", True, False, CHOOSING),  # the task waits for the choice, still cancellable
        ("collect", False, False, collecting("arg1"), True),  # in the task, polling for a cancel
        ("preview", True, True),  # the task has left the status bar
    ]
    assert len(bn.main_thread_calls) == 2  # the choice and the preview are separate main-thread calls
    assert str(program.cmd.type) == "enum dispatch_arg1_t" and not bn.message_boxes


def test_the_evidence_for_a_variable_of_a_line_is_collected_in_the_task(monkeypatch):
    program = dispatch()
    on_main = _record_main_thread(monkeypatch)
    collected_on_main = []
    collect = adapter.collect_observations

    def collecting_observations(*args, **kwargs):
        collected_on_main.append(bool(on_main))
        return collect(*args, **kwargs)

    monkeypatch.setattr(adapter, "collect_observations", collecting_observations)
    bn.queue_answers("get_form_input", True)
    plugin.forge_from_line(program.bv, program.statements[0])
    assert collected_on_main == [False] and len(bn.main_thread_calls) == 1
    assert str(program.cmd.type) == "enum dispatch_arg1_t"


def test_a_cancel_while_the_list_is_open_collects_no_evidence(monkeypatch):
    program = dispatch()
    collected = []
    monkeypatch.setattr(adapter, "collect_observations", lambda *args, **kwargs: collected.append(args))

    def choose(prompt, title, choices):
        bn.BackgroundTaskThread.started[-1].cancel()  # Cancel pressed in the status bar meanwhile
        return 0

    monkeypatch.setattr(bn, "get_choice_input", choose)
    plugin.forge_for_function(program.bv, program.func)
    (task,) = bn.BackgroundTaskThread.started
    assert task.cancelled and task.finished and not collected
    assert not bn.forms and not bn.message_boxes and len(bn.main_thread_calls) == 1
    assert program.bv.undo_depth == 0 and not bn.logs("warn") and not bn.logs("error")


def test_dismissing_the_list_ends_the_task_quietly(monkeypatch):
    program = dispatch()
    collected = []
    monkeypatch.setattr(adapter, "collect_observations", lambda *args, **kwargs: collected.append(args))
    bn.queue_answers("get_choice_input", None)
    plugin.forge_for_function(program.bv, program.func)
    (task,) = bn.BackgroundTaskThread.started
    assert task.finished and not collected and not bn.forms and not bn.message_boxes and not bn.logs("warn")


def test_collecting_the_evidence_stops_at_a_cancel(monkeypatch):
    program = dispatch()
    h = HLIL(program.func)
    h.install(h.block(*[h.cmp_e(h.var(program.cmd), h.const(n)) for n in range(4 * POLL_INTERVAL)]))
    collect = adapter.collect_observations
    results = []

    def cancel_then_collect(*args, **kwargs):
        bn.BackgroundTaskThread.started[-1].cancel()  # Cancel pressed as the walk starts
        result = collect(*args, **kwargs)
        results.append(result)
        return result

    monkeypatch.setattr(adapter, "collect_observations", cancel_then_collect)
    bn.queue_answers("get_choice_input", 0)
    bn.queue_answers("get_form_input", True)
    plugin.forge_for_function(program.bv, program.func)
    (result,) = results
    assert result.truncated and 0 < len(result.observations) < POLL_INTERVAL  # the walk ended at its first poll
    assert not bn.forms and not bn.message_boxes and not bn.logs("warn") and not bn.logs("error")
    assert len(bn.main_thread_calls) == 1  # the choice only: no preview
    assert program.bv.get_type_by_name("dispatch_arg1_t") is None and str(program.cmd.type) == "uint32_t"


def test_a_cancel_that_empties_the_evidence_is_not_reported(monkeypatch):
    program = dispatch()

    def cancelled_walk(*args, **kwargs):
        bn.BackgroundTaskThread.started[-1].cancel()
        assert kwargs["should_stop"]() is True  # the task's check sees the cancel
        return Collection(args[1], (), frozenset(), truncated=True)  # nothing read before the stop

    monkeypatch.setattr(adapter, "collect_observations", cancelled_walk)
    bn.queue_answers("get_form_input", True)
    plugin.forge_from_line(program.bv, program.statements[0])
    assert not bn.message_boxes and not bn.logs("warn") and not bn.forms and not bn.main_thread_calls


def test_a_task_cancelled_after_generating_the_hlil_changes_nothing(monkeypatch):
    program = dispatch(ready=False)
    generate = adapter.hlil_of

    def generate_then_cancel(func, **kwargs):
        hlil = generate(func, **kwargs)
        bn.BackgroundTaskThread.started[-1].cancel()  # the user presses Cancel meanwhile
        return hlil

    monkeypatch.setattr(adapter, "hlil_of", generate_then_cancel)
    bn.queue_answers("get_choice_input", 1)
    bn.queue_answers("get_form_input", True)
    plugin.forge_for_function(program.bv, program.func)
    (task,) = bn.BackgroundTaskThread.started
    assert task.cancelled and task.finished and READING not in task.progress_texts
    assert not bn.forms and not bn.message_boxes and not bn.main_thread_calls
    assert not [call for call in bn.interaction_calls if call[0] == "get_choice_input"]
    assert program.bv.get_type_by_name("flags_t") is None and str(program.flags.type) == "uint32_t"
    assert program.bv.undo_depth == 0 and not bn.logs("warn") and not bn.logs("error")


def test_a_cancel_while_reading_is_not_reported_even_when_the_cut_reading_fails(monkeypatch):
    program = dispatch()

    def failing_reading(func, choose, cursor_var=None, *, should_stop=None):
        bn.BackgroundTaskThread.started[-1].cancel()
        assert should_stop() is True  # the task's check sees the cancel
        raise adapter.ActionError("no variable of dispatch is switched on")  # what a cut-short tree may give

    monkeypatch.setattr(adapter, "function_target", failing_reading)
    plugin.forge_for_function(program.bv, program.func)
    assert not bn.message_boxes and not bn.logs("warn") and not bn.main_thread_calls and not bn.forms


def test_a_reading_that_completes_after_a_cancel_shows_nothing(monkeypatch):
    program = dispatch()

    def completed_reading(func, choose, cursor_var=None, *, should_stop=None):
        bn.BackgroundTaskThread.started[-1].cancel()
        return program.cmd, adapter.function_tree(func, should_stop=should_stop)

    monkeypatch.setattr(adapter, "function_target", completed_reading)
    bn.queue_answers("get_form_input", True)
    plugin.forge_for_function(program.bv, program.func)
    assert not bn.message_boxes and not bn.main_thread_calls and not bn.forms
    assert program.bv.get_type_by_name("dispatch_arg1_t") is None and str(program.cmd.type) == "uint32_t"


def test_a_reading_that_fails_without_a_cancel_is_reported(monkeypatch):
    program = dispatch()

    def failing_reading(func, choose, cursor_var=None, *, should_stop=None):
        assert should_stop() is False
        raise adapter.ActionError("the High Level IL of dispatch cannot be read")

    monkeypatch.setattr(adapter, "function_target", failing_reading)
    plugin.forge_for_function(program.bv, program.func)
    assert bn.message_boxes[-1]["text"] == "the High Level IL of dispatch cannot be read"
    assert bn.BackgroundTaskThread.started[0].finished and not bn.main_thread_calls


def test_hlil_that_cannot_be_generated_is_reported():
    program = dispatch(ready=False)
    program.func._hlil = None
    plugin.forge_for_function(program.bv, program.func)
    assert bn.message_boxes[-1]["text"] == "the High Level IL of dispatch cannot be generated"
    assert bn.BackgroundTaskThread.started[0].finished


def test_an_unreachable_main_thread_is_reported():
    program = dispatch(ready=False)
    bn.fail_main_thread(RuntimeError("shutting down"))
    plugin.forge_for_function(program.bv, program.func)
    assert bn.message_boxes[-1]["text"] == "the main thread could not be reached: shutting down"


def test_a_main_thread_that_does_not_run_the_command_is_reported(monkeypatch):
    program = dispatch(ready=False)
    monkeypatch.setattr(bn, "execute_on_main_thread_and_wait", lambda func: None)
    plugin.forge_for_function(program.bv, program.func)
    assert bn.message_boxes[-1]["text"] == "the main thread did not run the command"


def test_main_thread_results_are_handed_back():
    assert plugin._on_main_thread(lambda: 42) == 42
    with pytest.raises(KeyError):
        plugin._on_main_thread(lambda: {}["missing"])


# ------------------------------------------------------------------- errors


def test_lines_outside_functions_are_refused():
    plugin.forge_from_line(object(), object())
    assert bn.message_boxes[-1]["title"] == "Enum Forge: Forge Enum from Variable"
    assert bn.message_boxes[-1]["text"] == "the line does not belong to a function"
    assert bn.logs("warn", "Forge Enum from Variable: the line does not belong to a function")


def test_unexpected_failures_are_logged_with_a_traceback(monkeypatch):
    program = dispatch()

    def boom(*args, **kwargs):
        raise ZeroDivisionError("boom")

    monkeypatch.setattr(adapter, "line_target", boom)
    plugin.forge_from_line(program.bv, program.statements[0])
    assert bn.logs("error", "Forge Enum from Variable failed unexpectedly:\nTraceback")
    assert bn.message_boxes[-1]["text"] == "Forge Enum from Variable failed unexpectedly: boom"


def test_a_failing_message_box_is_logged(monkeypatch):
    def refuse(*args, **kwargs):
        raise RuntimeError("no dialogs")

    monkeypatch.setattr(bn, "show_message_box", refuse)
    plugin.forge_from_line(object(), object())
    assert bn.logs("error", "could not show a message box")


def test_validity_callbacks():
    program = dispatch()
    assert plugin._valid_line(program.bv, program.statements[0]) is True
    assert plugin._valid_line(program.bv, object()) is False and plugin._valid_line(None, program.statements[0]) is False
    assert plugin._valid_function(program.bv, program.func) is True
    assert plugin._valid_function(program.bv, None) is False and plugin._valid_function(program.bv, object()) is False

    class Exploding:
        @property
        def function(self):
            raise RuntimeError("core")

    assert plugin._valid_line(program.bv, Exploding()) is False


def test_settings_readers_fall_back(monkeypatch):
    class Broken:
        def get_bool(self, key):
            raise RuntimeError("no settings")

        def get_string(self, key):
            raise RuntimeError("no settings")

    monkeypatch.setattr(bn, "Settings", Broken)
    assert plugin._setting_bool("x", True) is True and plugin._setting_string("x", "d") == "d"

    class Odd:
        def get_string(self, key):
            return 7

    monkeypatch.setattr(bn, "Settings", Odd)
    assert plugin._setting_string("x", "d") == "d"


def test_ui_check_survives_a_broken_core(monkeypatch):
    def broken():
        raise RuntimeError("core")

    monkeypatch.setattr(bn, "core_ui_enabled", broken)
    assert plugin._ui_enabled() is False


def test_result_descriptions():
    assert plugin._describe_result(adapter.ApplyResult("e", "append", 3, 1, False, "v")) == "added 1 member to e"
    assert plugin._describe_result(adapter.ApplyResult("e", "replace", 1, 1, True, "v")) == "redefined e with 1 member; v is now e"
    assert plugin._describe_result(adapter.ApplyResult("e", "create", 2, 2, False, "v")) == "created e with 2 members"


# ------------------------------------------------------------- truncation


def _truncated_evidence(monkeypatch):
    collect = adapter.collect_observations

    def cut(*args, **kwargs):
        return dataclasses.replace(collect(*args, **kwargs), truncated=True)

    monkeypatch.setattr(adapter, "collect_observations", cut)
    read_types = adapter.view_types
    monkeypatch.setattr(adapter, "view_types", lambda *a, **k: dataclasses.replace(read_types(*a, **k), truncated=True))


def test_a_truncated_reading_is_logged_at_warn_level_with_the_preview(monkeypatch):
    _truncated_evidence(monkeypatch)
    program = dispatch()
    bn.queue_answers("get_form_input", True)
    plugin.forge_from_line(program.bv, program.statements[0])
    assert bn.logs("warn", "arg1 in dispatch: Note: the function is very large; only part of it was read.")
    assert bn.logs("warn", "arg1 in dispatch: Note: the file has very many types")
    form_labels = labels(last_form())
    assert "Note: the function is very large; only part of it was read." in form_labels  # still in the form
    assert form_labels[1].startswith("Evidence: at least 6 observations of at least 6 values")


def test_a_truncated_reading_is_logged_at_warn_level_without_the_preview(monkeypatch, settings):
    settings.set_bool(plugin.SETTING_PREVIEW, False)
    _truncated_evidence(monkeypatch)
    program = dispatch()
    plugin.forge_from_line(program.bv, program.statements[0])
    assert not bn.forms
    assert len(bn.logs("warn", "arg1 in dispatch: Note: the function is very large")) == 1
    assert bn.logs("info", "arg1 in dispatch: Evidence: at least 6 observations of at least 6 values")
