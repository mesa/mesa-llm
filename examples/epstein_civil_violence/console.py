"""Optional runtime display of finalized Civil Violence phase records."""

import json
import warnings
from contextlib import suppress
from copy import deepcopy

from rich.console import Console
from rich.text import Text
from rich.tree import Tree


def _value(value):
    if isinstance(value, str):
        return value if value else '""'
    return json.dumps(value, ensure_ascii=False)


def _label(name, value=None):
    text = Text(name, style="bold cyan")
    if value is not None:
        text.append(" " + _value(value), style="default")
    return text


def _observation(tree, supplied):
    observation = tree.add(_label("[Observation]", "compact [...]"))
    if supplied is None:
        observation.add(Text("not available"))
        return
    own = supplied["self_state"]
    summary = f"self @ {_value(own['position'])}"
    if own.get("state") is not None:
        summary += f": {_value(own['state'])}"
    observation.add(Text(summary))
    for name in ("grievance", "risk_aversion", "arrest_probability"):
        if name in own:
            observation.add(_label(f"{name}:", _value(own[name])))
    if own.get("jail_sentence_left", 0):
        observation.add(_label("jail_sentence_left:", own["jail_sentence_left"]))
    nearby = observation.add(_label("neighbors:"))
    for other in supplied["local_state"].values():
        summary = (
            f"{other['role']} {other['agent_unique_id']} @ {_value(other['position'])}"
        )
        if other.get("state") is not None:
            summary += f": {_value(other['state'])}"
        if other.get("jail_sentence_left", 0):
            summary += f"; jail_left={other['jail_sentence_left']}"
        nearby.add(Text(summary))
    if not supplied["local_state"]:
        nearby.add(Text("none"))
    observation.add(Text("[...] Full observation in phase record."))


class PhaseConsole:
    """Print each finalized phase once, using only the supplied record.

    Inject a Rich Console to choose its stream, width, colors, and recording.
    The default console records emitted output for native text and SVG export.
    """

    def __init__(self, console: Console | None = None):
        self.console = (
            console if console is not None else Console(record=True, width=80)
        )

    def __call__(self, record, *, step, role, agent_id):
        """Emit a literal-text tree; no requests, observations, or effects are made."""
        phase = record["phase"].title()
        tree = Tree(
            Text(f"Step {step} | {role} {agent_id} | [{phase}]", style="bold"),
            guide_style="dim",
        )
        _observation(tree, record.get("observation"))

        offers = record.get("offered_choices", [])
        if record["phase"] == "movement" and offers:
            offers = "; ".join(
                f"{item['destination_id']} -> {_value(item['position'])}"
                for item in offers
            )
        tree.add(_label("[Offers]", offers))
        if record.get("role_result") is not None:
            tree.add(_label("[Preceding role result]", record["role_result"]))

        choice = record.get("validated_choice")
        decision = tree.add(_label("[Decision]"))
        if choice is None:
            decision.add(
                Text(
                    "not requested (skipped)"
                    if record["status"] == "skipped"
                    else "no validated choice"
                )
            )
            if record.get("raw_response") is not None:
                decision.add(_label("raw response:", record["raw_response"]))
        else:
            decision.add(_label(choice["name"], choice["arguments"]))
            if choice.get("rationale") is not None:
                decision.add(_label("[Rationale]", choice["rationale"]))

        result = tree.add(_label("[Result]", record["status"]))
        if record.get("execution_result") is not None:
            result.add(Text(_value(record["execution_result"])))
        if record.get("reason") is not None:
            result.add(_label("reason:", record["reason"]))
        if record.get("error") is not None:
            result.add(_label("error:", record["error"]))
        if record["status"] != "skipped":
            result.add(
                _label("action_committed:", record.get("action_committed", False))
            )
        self.console.print(tree)


def emit_phase(sink, record, *, step, role, agent_id):
    """Keep ordinary output errors outside scientific phase failure handling."""
    if sink is None:
        return
    try:
        sink(deepcopy(record), step=step, role=role, agent_id=agent_id)
    except Exception as error:
        # Even warning-as-error settings or a broken warning stream must not
        # replace the phase's original exception or change its completed effects.
        with suppress(Exception):
            warnings.warn(
                f"Civil Violence console display failed ({type(error).__name__}: {error}); "
                "phase records and simulation effects are unchanged.",
                RuntimeWarning,
                stacklevel=2,
            )
