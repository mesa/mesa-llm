"""Local observations and synchronous role-then-movement decisions."""

import json
import math
from contextvars import ContextVar
from copy import deepcopy
from dataclasses import asdict
from enum import Enum

from mesa.discrete_space import CellAgent

from mesa_llm.actions import ActionChoice
from mesa_llm.llm_agent import LLMAgent
from mesa_llm.memory.st_memory import ShortTermMemory
from mesa_llm.reasoning.react import ReActReasoning

if __package__:
    from .console import emit_phase
    from .response_format import (
        build_response_format,
        constrain_action_schemas,
        validate_phase_choice,
    )
else:
    from console import emit_phase
    from response_format import (
        build_response_format,
        constrain_action_schemas,
        validate_phase_choice,
    )

_PHASE_CONTEXT = ContextVar("civil_violence_phase_context", default=None)

CITIZEN_SYSTEM_PROMPT = (
    "You are a citizen in a country experiencing civil violence. "
    "First choose QUIET or ACTIVE, including your current state. Consider your "
    "own hardship, grievance, risk aversion, estimated arrest probability, and "
    "the visible public situation. The condition grievance - risk_aversion * "
    "arrest_probability > threshold is context, not a binding rule. "
    "After that choice, a separate movement request may offer empty destinations "
    "and an explicit stay option. Use only the choices offered in the current phase."
)
COP_SYSTEM_PROMPT = (
    "You are a cop in a country experiencing civil violence. Your role is to "
    "arrest active citizens. When offered eligible citizen IDs, choose exactly "
    "one to arrest. After the role stage, a separate movement request may offer "
    "empty destinations and an explicit stay option. Use only the choices "
    "offered in the current phase."
)


class CitizenState(Enum):
    QUIET = 1
    ACTIVE = 2
    ARRESTED = 3


def neighborhood_cells(agent):
    """Reference-radius cells, without the observer's cell or wrapped duplicates."""
    if agent.cell is None:
        return []
    return [
        cell
        for cell in agent.cell.get_neighborhood(radius=agent.vision)
        if cell is not agent.cell
    ]


def visible_neighbors(agent):
    """Public neighbors in the reference grid's iteration order."""
    return [other for cell in neighborhood_cells(agent) for other in cell.agents]


def empty_destination_cells(agent):
    """All empty cells within vision; no path or adjacent-step restriction."""
    return [cell for cell in neighborhood_cells(agent) if cell.is_empty]


def public_state(agent):
    """Copy observable identity, cell coordinates, behavior, and detention."""
    return {
        "role": "Citizen" if isinstance(agent, Citizen) else "Cop",
        "agent_unique_id": agent.unique_id,
        "position": tuple(agent.cell.coordinate) if agent.cell is not None else None,
        "state": agent.state.name if isinstance(agent, Citizen) else None,
        "jail_sentence_left": getattr(agent, "jail_sentence_left", None),
    }


class CivilViolenceAgent(LLMAgent, CellAgent):
    """Phase-local context and evidence; records never enter agent observations."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.phase_records = []
        build_kwargs = self.llm._build_completion_kwargs

        def capture_request(*args, **kwargs):
            payload = build_kwargs(*args, **kwargs)
            context = self._phase_context()
            if context is not None:
                context["record"]["transmitted_request"] = deepcopy(payload)
            return payload

        # Capture the exact completion arguments before the backend invokes it.
        self.llm._build_completion_kwargs = capture_request

    @property
    def pos(self):
        return self.cell.coordinate if self.cell is not None else None

    @pos.setter
    def pos(self, value):
        # Mesa.Agent assigns None during construction; cells own all later moves.
        if value is not None:
            raise ValueError("Use move_to(cell) for a CellAgent position.")

    def _phase_context(self):
        context = _PHASE_CONTEXT.get()
        return context if context is not None and context["agent"] is self else None

    @property
    def current_phase_context(self):
        """A copy of the active local offer, available at the completion boundary."""
        context = self._phase_context()
        if context is None:
            return None
        return deepcopy(
            {
                key: context[key]
                for key in ("phase", "eligible_ids", "candidates", "observation")
            }
        )

    def movement_candidates(self):
        """Stable request-local IDs mapped to complete coordinates, without draws."""
        positions = sorted(cell.coordinate for cell in empty_destination_cells(self))
        return {
            f"destination_{index}": position for index, position in enumerate(positions)
        }

    def _build_observation(self):
        own = public_state(self)
        own.update(location=own["position"], vision=self.vision)
        if isinstance(self, Citizen):
            for name in (
                "hardship",
                "risk_aversion",
                "regime_legitimacy",
                "grievance",
                "threshold",
                "arrest_prob_constant",
                "arrest_probability",
            ):
                own[name] = getattr(self, name)
        else:
            own["max_jail_term"] = self.max_jail_term
        local = {
            f"{public_state(other)['role']} {other.unique_id}": public_state(other)
            for other in visible_neighbors(self)
        }
        return own, local

    def _start_activation(self):
        self.phase_records = []
        activation = self.model._activation_record
        if activation is not None:
            activation["phases"] = self.phase_records

    def _new_phase_record(self, phase):
        record = {
            "phase": phase,
            "status": "started",
            "observation": None,
            "offered_choices": [],
            "transmitted_request": None,
            "response_format": None,
            "raw_response": None,
            "validated_choice": None,
            "execution_result": None,
            "action_committed": False,
            "before": self.model.snapshot(),
        }
        self.phase_records.append(record)
        return record

    def _display_phase(self, record):
        emit_phase(
            getattr(self.model, "console_display", None),
            record,
            step=self.model.steps,
            role="Citizen" if isinstance(self, Citizen) else "Cop",
            agent_id=self.unique_id,
        )

    def _skip_phase(self, phase, reason, operation=None):
        record = self._new_phase_record(phase)
        try:
            record["observation"] = json.loads(json.dumps(asdict(self.generate_obs())))
            if operation is not None:
                operation()
            record.update(status="skipped", reason=reason, execution_result=reason)
            return reason
        except Exception as error:
            record.update(status="failed", error=f"{type(error).__name__}: {error}")
            raise
        finally:
            record["after"] = self.model.snapshot()
            self._display_phase(record)

    def _run_phase(self, phase, *, eligible_ids=(), candidates=None, role_result=None):
        record = self._new_phase_record(phase)
        context = {
            "agent": self,
            "phase": phase,
            "eligible_ids": tuple(eligible_ids),
            "candidates": dict(candidates or {}),
            "observation": None,
            "record": record,
        }
        token = _PHASE_CONTEXT.set(context)
        try:
            observation = json.loads(json.dumps(asdict(self.generate_obs())))
            context["observation"] = deepcopy(observation)
            record["observation"] = observation
            if phase == "movement":
                actions = ["move_to_candidate"]
                offers = [
                    {"destination_id": key, "position": position}
                    for key, position in context["candidates"].items()
                ]
                offers.append({"destination_id": "stay", "position": tuple(self.pos)})
                instruction = (
                    "Movement phase: choose one offered destination ID or stay. "
                    "Each destination is empty and within your current vision. "
                    "Stay leaves your position unchanged."
                )
            elif isinstance(self, Citizen):
                actions = ["change_state"]
                offers = ["QUIET", "ACTIVE"]
                instruction = "Role phase: choose QUIET or ACTIVE, even if it is your current state."
            else:
                actions = ["arrest_citizen"]
                offers = list(eligible_ids)
                instruction = "Role phase: select exactly one eligible integer citizen ID to arrest."
            record["offered_choices"] = deepcopy(offers)
            record["role_result"] = role_result
            prompt = [
                instruction,
                f"OBSERVATION:\n{json.dumps(observation)}",
                f"OFFERED CHOICES:\n{json.dumps(offers)}",
            ]
            if phase == "movement":
                prompt.append(f"PRECEDING ROLE RESULT:\n{json.dumps(role_result)}")
            record.update(prompt=deepcopy(prompt), system_prompt=self.system_prompt)
            result = self.act(prompt=prompt, actions=actions)
            record["status"] = "completed"
            return result.result
        except Exception as error:
            record.update(status="failed", error=f"{type(error).__name__}: {error}")
            raise
        finally:
            _PHASE_CONTEXT.reset(token)
            record["after"] = self.model.snapshot()
            self._display_phase(record)

    def _build_action_choice_prompt(self, prompt, action_schemas):
        context = self._phase_context()
        if context is None:
            raise RuntimeError("Action selection requires an active phase.")
        domains = {
            "eligible_ids": context["eligible_ids"],
            "destination_ids": tuple(context["candidates"]),
        }
        schemas = constrain_action_schemas(action_schemas, **domains)
        supplied = super()._build_action_choice_prompt(prompt, schemas)
        context["record"]["decision_prompt"] = deepcopy(supplied)
        context["response_format"] = json.dumps(
            build_response_format(schemas, **domains)
        )
        context["record"]["response_format"] = json.loads(context["response_format"])
        return supplied

    def _action_choice_response_format(self):
        context = self._phase_context()
        if context is None or "response_format" not in context:
            raise RuntimeError("No response format for this phase.")
        return json.loads(context["response_format"])

    def _validate_phase_choice(self, choice):
        context = self._phase_context()
        if context is None:
            raise RuntimeError("Execution requires an active phase.")
        validate_phase_choice(
            choice,
            phase=context["phase"],
            role="Citizen" if isinstance(self, Citizen) else "Cop",
            eligible_ids=context["eligible_ids"],
            destination_ids=tuple(context["candidates"]),
        )

    def _parse_action_choice_response(self, response):
        context = self._phase_context()
        if context is not None:
            record = context["record"]
            record["raw_response"] = deepcopy(response.choices[0].message.content)
            if hasattr(response, "model_dump"):
                record["response_body"] = response.model_dump(mode="json")
        choice = super()._parse_action_choice_response(response)
        self._validate_phase_choice(choice)
        if context is not None:
            context["record"]["validated_choice"] = deepcopy(choice.model_dump())
        return choice

    def execute_action(self, action_choice, *args, **kwargs):
        choice = (
            ActionChoice(**action_choice)
            if isinstance(action_choice, dict)
            else action_choice
        )
        self._validate_phase_choice(choice)
        self._phase_context()["record"]["validated_choice"] = deepcopy(
            choice.model_dump()
        )
        return super().execute_action(choice, *args, **kwargs)

    def _record_successful_action_event(self, action, result):
        record = self._phase_context()["record"]
        record.update(execution_result=deepcopy(result), action_committed=True)
        super()._record_successful_action_event(action, result)

    def _movement_stage(self, role_result):
        if not self.model.movement:
            return self._skip_phase("movement", "movement_disabled")
        candidates = self.movement_candidates()
        if not candidates:
            return self._skip_phase("movement", "forced_stay")
        return self._run_phase(
            "movement", candidates=candidates, role_result=role_result
        )

    async def astep(self):
        raise RuntimeError("Civil Violence activations are synchronous; call step().")


class Citizen(CivilViolenceAgent):
    """Choose state, then movement; positive detention ends the whole activation."""

    def __init__(
        self,
        model,
        llm_model,
        system_prompt,
        vision,
        internal_state,
        step_prompt,
        arrest_prob_constant=2.3,
        regime_legitimacy=0.8,
        threshold=0.1,
        api_base=None,
    ):
        super().__init__(
            model=model,
            reasoning=ReActReasoning,
            llm_model=llm_model,
            system_prompt=CITIZEN_SYSTEM_PROMPT,
            vision=vision,
            internal_state=internal_state,
            step_prompt=step_prompt,
            api_base=api_base,
            actions=["change_state", "move_to_candidate"],
        )
        self.hardship = self.random.random()
        self.risk_aversion = self.random.random()
        self.regime_legitimacy = regime_legitimacy
        self.state = CitizenState.QUIET
        self.jail_sentence_left = 0
        self.grievance = self.hardship * (1 - regime_legitimacy)
        self.arrest_prob_constant = arrest_prob_constant
        self.arrest_probability = None
        self.threshold = threshold
        self.memory = ShortTermMemory(agent=self, display=False)

    def update_estimated_arrest_probability(self):
        neighbors = visible_neighbors(self)
        cops = sum(isinstance(other, Cop) for other in neighbors)
        actives = 1 + sum(
            isinstance(other, Citizen) and other.state is CitizenState.ACTIVE
            for other in neighbors
        )
        self.arrest_probability = 1 - math.exp(
            -self.arrest_prob_constant * round(cops / actives)
        )

    def _serve_jail_step(self):
        self.jail_sentence_left -= 1

    def step(self):
        self._start_activation()
        if self.jail_sentence_left > 0:
            self._skip_phase("role", "detention", operation=self._serve_jail_step)
            self._skip_phase("movement", "detention")
            return
        self.update_estimated_arrest_probability()
        role_result = self._run_phase("role")
        self._movement_stage(role_result)


class Cop(CivilViolenceAgent):
    """Arrest an eligible active citizen when present, then choose movement."""

    def __init__(
        self,
        model,
        llm_model,
        system_prompt,
        vision,
        internal_state,
        step_prompt,
        max_jail_term=1000,
        api_base=None,
    ):
        super().__init__(
            model=model,
            reasoning=ReActReasoning,
            llm_model=llm_model,
            system_prompt=COP_SYSTEM_PROMPT,
            vision=vision,
            internal_state=internal_state,
            step_prompt=step_prompt,
            api_base=api_base,
            actions=["arrest_citizen", "move_to_candidate"],
        )
        self.max_jail_term = max_jail_term
        self.memory = ShortTermMemory(agent=self, display=False)

    def _eligible_active_citizen_ids(self, observation=None):
        return sorted(
            other.unique_id
            for other in visible_neighbors(self)
            if isinstance(other, Citizen)
            and other.state is CitizenState.ACTIVE
            and other.jail_sentence_left <= 0
        )

    def step(self):
        self._start_activation()
        eligible_ids = self._eligible_active_citizen_ids()
        role_result = (
            self._run_phase("role", eligible_ids=eligible_ids)
            if eligible_ids
            else self._skip_phase("role", "no_target")
        )
        self._movement_stage(role_result)
