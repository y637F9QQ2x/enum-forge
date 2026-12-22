"""Binary Ninja registration for Enum Forge: settings, the Forge Enum commands and the preview.

Two commands start the same flow:

* **Forge Enum from Variable...** is an HLIL instruction command: right-click a
  variable (or a ``switch``, ``case`` or comparison line) in High Level IL.
* **Forge Enum for Variable...** is a function command, available in every view of a
  function: it uses the variable under the cursor, or lists the function's variables
  ranked by how many constants they are compared with.

The flow collects the evidence (see :mod:`.core.extract`), shows the proposed
enumeration in a preview where the name, prefix and kind can be changed and the C
text edited, and applies it (defining or extending the enumeration and retyping the
variable) as one undo step.  With Binary Ninja's UI, the evidence (the function's High
Level IL, generated first when needed, the file's types and the constants the variable
is compared with) is read in a background task that can be cancelled.  Only the prompts
run on the main thread: the choice of variable, while the task waits for it, and the
preview, after the task has ended.  Without a UI everything runs at once.  Results and
failures go to the log and the status bar; failures also open a message box.
"""

from __future__ import annotations

import functools
import json
import traceback
from dataclasses import dataclass
from typing import Any, Callable, Optional, Sequence

import binaryninja as bn

from . import bn_adapter as adapter
from . import ui_bridge
from .core.errors import EnumForgeError, ParseError, PlanError
from .core.forge import AUTO, MODE_APPEND, MODE_REPLACE, Decision, Proposal
from .core.review import (
    STEP_APPLY,
    STEP_REFRESH,
    ReviewOptions,
    kind_choice_index,
    kind_choice_labels,
    kind_from_choice,
    normalize_text,
    review_step,
    text_of,
)

__all__ = ["register"]

TITLE = "Enum Forge"
MENU = "Enum Forge\\"
SETTINGS_GROUP = "enum_forge"
SETTING_PREVIEW = "enum_forge.showPreview"
SETTING_PREFIX = "enum_forge.memberPrefix"
SETTING_FOLLOW_COPIES = "enum_forge.followCopies"
SETTING_ASSIGNMENTS = "enum_forge.includeAssignments"
SETTING_RETYPE = "enum_forge.retypeVariable"
MAX_REVIEW_ROUNDS = 16
"""How often the preview is shown again (after option changes or unreadable text) before giving up."""

_IGNORED_SCOPES = ["SettingsProjectScope", "SettingsResourceScope"]

SETTINGS: tuple = (
    (
        SETTING_PREVIEW,
        {
            "title": "Show Preview Before Applying",
            "type": "boolean",
            "default": True,
            "description": "Show the proposed enumeration (name, member prefix, kind and C text, all editable) before "
            "it is applied. Without the preview, the proposal is applied at once and logged.",
            "ignore": _IGNORED_SCOPES,
        },
    ),
    (
        SETTING_PREFIX,
        {
            "title": "Member Name Prefix",
            "type": "string",
            "default": "",
            "description": "Prefix of the generated member names (PREFIX_0x10, PREFIX_FLAG_4). Leave empty to derive "
            "it from the variable name (and the function name for automatic names such as arg1 or var_18).",
            "ignore": _IGNORED_SCOPES,
        },
    ),
    (
        SETTING_FOLLOW_COPIES,
        {
            "title": "Follow Variable Copies",
            "type": "boolean",
            "default": True,
            "description": "Also count the constants compared with copies of the variable (y = x) and with the SSA "
            "versions joined to it by phi functions.",
            "ignore": _IGNORED_SCOPES,
        },
    ),
    (
        SETTING_ASSIGNMENTS,
        {
            "title": "Count Constant Assignments",
            "type": "boolean",
            "default": True,
            "description": "Count the constants assigned to the variable (x = 3) as values of the enumeration, "
            "besides switch cases, comparisons and bit tests. The preview can change this for one enumeration.",
            "ignore": _IGNORED_SCOPES,
        },
    ),
    (
        SETTING_RETYPE,
        {
            "title": "Retype the Variable",
            "type": "boolean",
            "default": True,
            "description": "Give the variable the new enumeration as its type. The preview can change this for one "
            "enumeration.",
            "ignore": _IGNORED_SCOPES,
        },
    ),
)

_REGISTERED = False


# ------------------------------------------------------------------- helpers


def _ui_enabled() -> bool:
    try:
        return bool(bn.core_ui_enabled())
    except Exception:
        return False


def _message_box(title: str, text: str, icon: Any = None) -> None:
    if not _ui_enabled():
        return
    try:
        bn.show_message_box(
            f"{TITLE}: {title}",
            text,
            bn.MessageBoxButtonSet.OKButtonSet,
            icon if icon is not None else bn.MessageBoxIcon.ErrorIcon,
        )
    except Exception:
        adapter.log_error(f"could not show a message box:\n{traceback.format_exc()}")


def _report(text: str) -> None:
    """A result: logged, and shown in the status bar."""
    adapter.log_info(text)
    ui_bridge.show_status(text)


def _label(text: str) -> str:
    # Choice fields and choice prompts encode every label with the 'charmap' codec (Latin-1).
    return text.encode("latin-1", errors="replace").decode("latin-1")


def _choose(prompt: str, labels: Sequence[str]) -> Optional[int]:
    return bn.get_choice_input(_label(prompt), TITLE, [_label(label) for label in labels])


def _setting_bool(key: str, default: bool) -> bool:
    try:
        return bool(bn.Settings().get_bool(key))
    except Exception:
        return default


def _setting_string(key: str, default: str) -> str:
    try:
        value = bn.Settings().get_string(key)
    except Exception:
        return default
    return value if isinstance(value, str) else default


def _guarded(title: str, func: Callable[..., None], *args: Any) -> None:
    """Run ``func``: a dismissed prompt ends it silently; failures are logged and shown."""
    try:
        func(*args)
    except adapter.Cancelled:
        return
    except EnumForgeError as exc:
        adapter.log_warn(f"{title}: {exc}")
        ui_bridge.show_status(f"{title}: {exc}")
        _message_box(title, str(exc))
    except Exception as exc:
        adapter.log_error(f"{title} failed unexpectedly:\n{traceback.format_exc()}")
        ui_bridge.show_status(f"{title} failed unexpectedly: {exc}")
        _message_box(title, f"{title} failed unexpectedly: {exc}")


def _command(title: str) -> Callable[[Callable[..., None]], Callable[..., None]]:
    def decorate(func: Callable[..., None]) -> Callable[..., None]:
        @functools.wraps(func)
        def wrapper(*args: Any) -> None:
            _guarded(title, func, *args)

        return wrapper

    return decorate


def _guard(predicate: Callable[..., bool]) -> Callable[..., bool]:
    """``is_valid`` callbacks must never raise."""

    @functools.wraps(predicate)
    def wrapper(*args: Any) -> bool:
        try:
            return bool(predicate(*args))
        except Exception:
            return False

    return wrapper


def _on_main_thread(func: Callable[[], Any]) -> Any:
    """Run ``func`` on the main thread from a background task and hand back its result or exception."""
    outcome: dict = {}

    def call() -> None:
        try:
            outcome["value"] = func()
        except BaseException as exc:  # handed back to the task, which reports it
            outcome["error"] = exc

    try:
        bn.execute_on_main_thread_and_wait(call)
    except Exception as exc:
        raise adapter.ActionError(f"the main thread could not be reached: {exc}") from None
    if "error" in outcome:
        raise outcome["error"]
    if "value" not in outcome:
        raise adapter.ActionError("the main thread did not run the command")
    return outcome["value"]


StopCheck = Optional[Callable[[], bool]]


@dataclass(frozen=True)
class _Reading:
    """What was read before the evidence: the function's tree, the file's types and the variable.

    ``target`` is the variable, or an :class:`~.bn_adapter.Choice` still to be asked on
    the main thread.  The evidence for the variable is collected afterwards
    (:meth:`session`) because it walks the whole function: a background task does it
    once the choice is made.
    """

    bv: Any
    func: Any
    target: Any
    tree: Any
    types: Any
    follow_copies: bool

    def choice(self) -> Optional[adapter.Choice]:
        """The choice of variable still to be asked, or None when the variable is known."""
        return self.target if isinstance(self.target, adapter.Choice) else None

    def variable(self) -> Any:
        """The variable; a choice is asked here (call it on the main thread)."""
        choice = self.choice()
        return choice.pick(_choose) if choice is not None else self.target

    def session(self, var: Any, should_stop: StopCheck) -> adapter.ForgeSession:
        """Collect the evidence for ``var``; ``should_stop`` can end the walk early."""
        return adapter.start_session(
            self.bv,
            self.func,
            var,
            self.tree,
            follow_copies=self.follow_copies,
            types=self.types,
            should_stop=should_stop,
        )


Prepare = Callable[[StopCheck], _Reading]
"""``prepare(should_stop)`` reads the function and the file's types, and names the variable (or the choice)."""


class _ForgeTask(bn.BackgroundTaskThread):
    """Reads the evidence in a cancellable background task; only the prompts run on the main thread.

    The task generates the function's High Level IL when needed, then reads it (the
    function's tree, the candidates and the file's types) while polling for a cancel.
    When the variable is still to be chosen, the list is shown on the main thread while
    the task waits; the evidence for the variable (a walk of the whole function) is then
    collected in the task, again polling for a cancel.  The task leaves the status bar
    before the preview, which runs on the main thread together with the change itself.
    """

    def __init__(self, func: Any, title: str, prepare: Prepare) -> None:
        name = adapter.function_name(func)
        super().__init__(f"{TITLE}: generating the High Level IL of {name}", True)
        self.func = func
        self.function = name
        self.title = title
        self.prepare = prepare

    def run(self) -> None:
        try:
            _guarded(self.title, self._work)
        finally:
            self.finish()  # idempotent: _work finishes the task before the preview

    def _stop_requested(self) -> bool:
        return bool(self.cancelled)

    def _check_cancelled(self) -> None:
        if self.cancelled:
            raise adapter.Cancelled()

    def _cancellable(self, read: Callable[[], Any]) -> Any:
        """``read()``, a reading that polls for a cancel: after a cancel it ends the task quietly."""
        try:
            result = read()
        except EnumForgeError:
            self._check_cancelled()  # a reading cut short by the cancel is no failure to report
            raise
        self._check_cancelled()
        return result

    def _work(self) -> None:
        self.progress = f"{TITLE}: generating the High Level IL of {self.function}"
        if adapter.hlil_of(self.func) is None:
            raise adapter.ActionError(f"the High Level IL of {self.function} cannot be generated")
        self._check_cancelled()
        self.progress = f"{TITLE}: reading the High Level IL of {self.function}"
        reading: _Reading = self._cancellable(lambda: self.prepare(self._stop_requested))
        var = reading.target
        if reading.choice() is not None:
            self.progress = f"{TITLE}: choosing a variable of {self.function}"
            var = _on_main_thread(reading.variable)  # only the prompt runs on the main thread
            self._check_cancelled()
        self.progress = f"{TITLE}: collecting the evidence for {adapter.variable_name(var)} in {self.function}"
        session = self._cancellable(lambda: reading.session(var, self._stop_requested))
        self.finish()  # leave the status bar before the preview
        _on_main_thread(functools.partial(_forge, session))


def _run(func: Any, title: str, prepare: Prepare) -> None:
    """Read the evidence in a cancellable background task with a UI; without one, right here."""
    if not _ui_enabled():
        reading = prepare(None)
        _forge(reading.session(reading.variable(), None))
        return
    _ForgeTask(func, title, prepare).start()


def _prepared(bv: Any, func: Any, var: Any, tree: Any, should_stop: StopCheck) -> _Reading:
    """Read the file's types; the evidence is collected once the variable is known (see :class:`_Reading`).

    ``var`` is a variable, or an :class:`~.bn_adapter.Choice` to ask on the main thread.
    """
    follow = _follow_copies()
    types = adapter.view_types(bv, should_stop=should_stop)
    return _Reading(bv, func, var, tree, types, follow)


# ------------------------------------------------------------------- preview


def _form_lines(session: adapter.ForgeSession, proposal: Proposal, note: str) -> list:
    info = session.info
    lines = [f"Variable: {info.name} ({info.type_text}) in {session.function}"]
    lines.extend(proposal.summary())
    lines.extend(session.context_notes())
    if note:
        lines.append(note)
    return lines


def _propose(session: adapter.ForgeSession, options: ReviewOptions) -> Proposal:
    return session.propose(
        enum_name=options.enum_name,
        prefix=options.prefix,
        kind=options.kind,
        include_assignments=options.include_assignments,
    )


def _shown_options(proposal: Proposal, options: ReviewOptions) -> ReviewOptions:
    """The options as the form shows them: with the name and prefix the proposal actually used."""
    return ReviewOptions(proposal.name, proposal.plan.prefix, options.kind, options.include_assignments)


def _replace_warning(session: adapter.ForgeSession, decision: Decision) -> str:
    """Why edited text that redefines an enumeration other than the one shown needs a second OK."""
    existing = session.types.enums.get(decision.name)
    count = len(existing.members) if existing is not None else 0
    return (
        f"{decision.name} already exists with {count} member{'s' if count != 1 else ''} and is not the enumeration "
        "this preview proposed: press OK again to replace all of its members with the text, or change the name."
    )


def _review(session: adapter.ForgeSession, prefix: str, include_assignments: bool, retype: bool) -> Optional[Decision]:
    """Show the preview until the user applies a proposal or edited text, or cancels (None)."""
    requested = ReviewOptions(session.default_enum_name(), prefix, AUTO, include_assignments)
    note = ""
    try:
        proposal = _propose(session, requested)
    except PlanError:
        if include_assignments:
            raise
        # Only assignments were found: count them, so the preview (and its checkbox) can open.
        requested = ReviewOptions(requested.enum_name, prefix, AUTO, True)
        proposal = _propose(session, requested)
        note = "Constant assignments are counted because the variable is not compared with any constant."
    shown = _shown_options(proposal, requested)
    text = proposal.c_text(session.header())
    user_text = False
    confirmed = ""  # the edited text (normalized) whose replacement of another enumeration was warned about
    for _ in range(MAX_REVIEW_ROUNDS):
        name_field = bn.TextLineField("Enumeration name:", shown.enum_name)
        prefix_field = bn.TextLineField("Member prefix:", shown.prefix)
        kind_field = bn.ChoiceField(
            "Kind:",
            [_label(label) for label in kind_choice_labels(proposal.plan.detected.kind)],
            kind_choice_index(shown.kind),
        )
        assign_field = bn.CheckboxField("Count constant assignments", shown.include_assignments)
        retype_field = bn.CheckboxField(f"Retype {session.info.name} as the enumeration", retype)
        text_field = bn.MultilineTextField("Enumeration (edit names or values; the text is applied as shown):", text)
        fields = _form_lines(session, proposal, note) + [
            None,
            name_field,
            prefix_field,
            kind_field,
            assign_field,
            retype_field,
            text_field,
        ]
        if not bn.get_form_input(fields, f"{TITLE}: Forge Enum"):
            return None
        answer = ReviewOptions(
            text_of(name_field.result),
            text_of(prefix_field.result),
            kind_from_choice(kind_field.result),
            bool(assign_field.result),
        )
        returned = text_of(text_field.result)
        retype = bool(retype_field.result)
        step = review_step(shown, text, answer, returned)
        if step == STEP_APPLY and not user_text:
            return proposal.decision(retype=retype)
        if step == STEP_REFRESH:
            try:
                proposal = _propose(session, answer)
            except PlanError as exc:
                note = f"Not changed: {exc}."
                continue
            shown = _shown_options(proposal, answer)
            text = proposal.c_text(session.header())
            user_text = False
            confirmed = ""
            note = "The preview was updated for the new options."
            continue
        try:
            decision = session.decision_from_text(
                returned,
                fallback_name=answer.enum_name.strip() or proposal.name,
                width=proposal.width,
                signed=proposal.signed,
                retype=retype,
            )
        except (ParseError, PlanError) as exc:
            text = returned
            user_text = True
            note = f"The edited text cannot be applied: {exc}. Correct it, or change an option to start again."
            continue
        if decision.mode == MODE_REPLACE and decision.name != proposal.name and confirmed != normalize_text(returned):
            # Redefining the enumeration the preview showed is what editing its text means;
            # wiping out another existing one (and the member names given to it) needs a second OK.
            confirmed = normalize_text(returned)
            text = returned
            user_text = True
            note = _replace_warning(session, decision)
            continue
        return decision
    raise adapter.ActionError("the preview was shown too many times without a decision")


def _describe_result(result: adapter.ApplyResult) -> str:
    if result.mode == MODE_APPEND:
        change = f"added {result.added} member{'s' if result.added != 1 else ''} to {result.name}"
    elif result.mode == MODE_REPLACE:
        change = f"redefined {result.name} with {result.members} member{'s' if result.members != 1 else ''}"
    else:
        change = f"created {result.name} with {result.members} member{'s' if result.members != 1 else ''}"
    retyped = f"; {result.variable} is now {result.name}" if result.retyped else ""
    return f"{change}{retyped}"


def _forge(session: adapter.ForgeSession) -> None:
    prefix = _setting_string(SETTING_PREFIX, "")
    include = _setting_bool(SETTING_ASSIGNMENTS, True)
    retype = _setting_bool(SETTING_RETYPE, True)
    for note in session.truncation_notes():
        adapter.log_warn(f"{session.info.name} in {session.function}: {note}")
    if _setting_bool(SETTING_PREVIEW, True) and _ui_enabled():
        decision = _review(session, prefix, include, retype)
        if decision is None:
            raise adapter.Cancelled()
    else:
        proposal = session.propose(enum_name=session.default_enum_name(), prefix=prefix, include_assignments=include)
        for line in proposal.summary() + session.context_notes():
            adapter.log_info(f"{session.info.name} in {session.function}: {line}")
        adapter.log_info(proposal.c_text(session.header()))
        decision = proposal.decision(retype=retype)
    result = adapter.apply_decision(session, decision)
    for note in decision.notes:
        adapter.log_info(f"{decision.name}: {note}")
    _report(f"{session.info.name} in {session.function}: {_describe_result(result)}")


def _follow_copies() -> bool:
    return _setting_bool(SETTING_FOLLOW_COPIES, True)


# ------------------------------------------------------------------ commands


@_command("Forge Enum from Variable")
def forge_from_line(bv: Any, instr: Any) -> None:
    func = getattr(getattr(instr, "function", None), "source_function", None)
    if func is None:
        raise adapter.ActionError("the line does not belong to a function")
    cursor = ui_bridge.cursor_variable(bv, func)

    def prepare(should_stop: StopCheck) -> _Reading:
        _, var, tree = adapter.line_target(instr, None, cursor, should_stop=should_stop)
        return _prepared(bv, func, var, tree, should_stop)

    _run(func, "Forge Enum from Variable", prepare)


@_command("Forge Enum for Variable")
def forge_for_function(bv: Any, func: Any) -> None:
    cursor = ui_bridge.cursor_variable(bv, func)

    def prepare(should_stop: StopCheck) -> _Reading:
        var, tree = adapter.function_target(func, None, cursor, should_stop=should_stop)
        return _prepared(bv, func, var, tree, should_stop)

    _run(func, "Forge Enum for Variable", prepare)


# ------------------------------------------------------------------ validity


@_guard
def _valid_line(bv: Any, instr: Any) -> bool:
    return bv is not None and getattr(getattr(instr, "function", None), "source_function", None) is not None


@_guard
def _valid_function(bv: Any, func: Any) -> bool:
    return bv is not None and func is not None and isinstance(getattr(func, "start", None), int)


# -------------------------------------------------------------- registration

COMMANDS: tuple = (
    (
        "hlil_instruction",
        MENU + "Forge Enum from Variable...",
        "Create an enumeration from the constants the variable under the cursor (or the switch on this line) is "
        "compared with, and retype the variable",
        forge_from_line,
        _valid_line,
    ),
    (
        "function",
        MENU + "Forge Enum for Variable...",
        "Choose a variable of this function and create an enumeration from the constants it is switched on, compared "
        "with, bit-tested against or assigned",
        forge_for_function,
        _valid_function,
    ),
)

_REGISTRARS = {
    "hlil_instruction": "register_for_high_level_il_instruction",
    "function": "register_for_function",
}


def _register_settings() -> None:
    settings = bn.Settings()
    settings.register_group(SETTINGS_GROUP, TITLE)
    for key, properties in SETTINGS:
        if not settings.register_setting(key, json.dumps(properties)):
            adapter.log_warn(f"could not register the setting {key}")


def register() -> bool:
    """Register the settings and commands once; later calls do nothing and return False."""
    global _REGISTERED
    if _REGISTERED:
        return False
    _REGISTERED = True
    _register_settings()
    for kind, name, description, action, is_valid in COMMANDS:
        getattr(bn.PluginCommand, _REGISTRARS[kind])(name, description, action, is_valid)
    return True
