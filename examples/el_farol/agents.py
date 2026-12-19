"""Private nonbinding forecasts followed by binding attendance choices."""

from __future__ import annotations

import json
from copy import deepcopy
from dataclasses import asdict, dataclass
from typing import TYPE_CHECKING

from examples.el_farol.actions import attend, stay_away
from examples.el_farol.configuration import forecast_context_text
from examples.el_farol.planning import (
    ElFarolReasoning,
    _invalid_constant,
    _unique_object,
)
from mesa_llm.actions import ActionChoice
from mesa_llm.llm_agent import LLMAgent
from mesa_llm.memory.st_memory import ShortTermMemory
from mesa_llm.reasoning.reasoning import Observation

if TYPE_CHECKING:
    from examples.el_farol.model import AttendanceRecord, ElFarolModel


ACTION_NAMES = ("attend", "stay_away")


@dataclass(frozen=True)
class Feedback:
    """One completed personal outcome; forecast error is actual minus forecast."""

    round: int
    agent_id: int
    forecast: int | float
    choice: str
    attendance: int
    crowded: bool
    outcome: str
    forecast_error: int | float


@dataclass(frozen=True)
class DecisionRecord:
    """Raw request evidence and validated fields, never copied into memory."""

    round: int
    agent_id: int
    public_history: tuple[AttendanceRecord, ...]
    forecast: int | float
    choice: str
    rationale: str | None
    planning_prompt: str
    planning_system_prompt: str
    planning_text: str
    decoded_plan: str
    selection_prompt: str
    selection_text: str | None
    forecast_threshold_choice: str
    differs_from_forecast_rule: bool
    forecast_out_of_population_range: bool

    def action_choice(self) -> ActionChoice:
        return ActionChoice(name=self.choice, arguments={}, rationale=self.rationale)


class ElFarolAgent(LLMAgent):
    """An agent whose requests never enumerate peers or pending decisions."""

    def __init__(self, model: ElFarolModel, llm_model: str, api_base: str | None):
        super().__init__(
            model=model,
            reasoning=ElFarolReasoning,
            llm_model=llm_model,
            api_base=api_base,
            tools=[],
            actions=[attend, stay_away],
            system_prompt=(
                "You participate in repeated El Farol attendance decisions. "
                "Prefer attending an uncrowded bar over staying away, and staying "
                "away over attending a crowded bar. Attendance A<=C is uncrowded; "
                "A>C is crowded. There is no admission cap; everyone may attend. "
                "Only completed public attendance and your own completed experience "
                "are available; other agents' current plans and choices are unknown."
            ),
        )
        self.memory = ShortTermMemory(
            agent=self, n=model.personal_memory_size, display=False
        )
        self.selection_text: str | None = None

    @property
    def experience(self) -> tuple[Feedback, ...]:
        return tuple(
            Feedback(**entry.content["feedback"])
            for entry in self.memory.short_term_memory
        )

    def generate_obs(self) -> Observation:
        return self._observation(
            self.model.completed_rounds + 1, self.model.public_history
        )

    def _observation(
        self, round_number: int, public_history: tuple[AttendanceRecord, ...]
    ) -> Observation:
        return Observation(
            step=round_number,
            self_state={
                "agent_id": self.unique_id,
                "own_completed_memory": (
                    [
                        {"round": entry.step, **deepcopy(entry.content)}
                        for entry in self.memory.short_term_memory
                    ]
                    if self.model.use_personal_memory
                    else []
                ),
            },
            local_state={
                "population_size": self.model.population_size,
                "crowding_threshold": self.model.crowding_threshold,
                "completed_public_history": [asdict(item) for item in public_history],
                "boundary": "attendance <= threshold: uncrowded; attendance > threshold: crowded",
                "synthetic_history": "round indices <= 0 are synthetic prehistory",
            },
        )

    def _action_choice_response_format(self) -> dict:
        # A fresh, closed schema for each call needs no mutable schema context.
        return {
            "type": "json_schema",
            "json_schema": {
                "name": "el_farol_attendance",
                "strict": True,
                "schema": {
                    "type": "object",
                    "properties": {
                        "name": {"type": "string", "enum": list(ACTION_NAMES)},
                        "arguments": {
                            "type": "object",
                            "properties": {},
                            "additionalProperties": False,
                        },
                        "rationale": {"type": ["string", "null"]},
                    },
                    "required": ["name", "arguments"],
                    "additionalProperties": False,
                },
            },
        }

    def _parse_action_choice_response(self, response):
        self.selection_text = response.choices[0].message.content
        return super()._parse_action_choice_response(response)

    def _action_choice_from_content(self, content):
        if isinstance(content, str):
            content = json.loads(
                content,
                object_pairs_hook=_unique_object,
                parse_constant=_invalid_constant,
            )
        if isinstance(content, dict) and (
            not {"name", "arguments"} <= set(content)
            or set(content) - {"name", "arguments", "rationale"}
        ):
            raise ValueError(
                "Selection requires only name, arguments and optional rationale"
            )
        return super()._action_choice_from_content(content)

    def decide(
        self, round_number: int, public_history: tuple[AttendanceRecord, ...]
    ) -> DecisionRecord:
        """Gather two validated responses without executing an action."""
        observation = self._observation(round_number, public_history)
        self.selection_text = None
        planning_prompt = (
            f"Plan for round {round_number}. Return one JSON object with only "
            "plan and forecast_total_attendance. In plan, give a brief basis "
            "tied to completed attendance and your own experience. "
            "forecast_total_attendance is your expected TOTAL attendance, "
            "expressed as a finite JSON number. "
            "Fractional expectations are valid. Use no Markdown or surrounding "
            "text. This is an expectation, not a commitment. A separate "
            "action-selection request follows."
        )
        planning_system_prompt = self.reasoning.get_cot_system_prompt(observation)
        self.plan(prompt=planning_prompt, obs=observation, tools=[], tool_calls="none")
        planning_result = self.reasoning.planning_result
        decoded_plan = planning_result["plan"]
        forecast = planning_result["forecast_total_attendance"]
        selection_prompt = (
            f"Round {round_number}. Your validated forecast of TOTAL attendance "
            f"is {forecast_context_text(forecast)}. Crowding threshold C={self.model.crowding_threshold}: "
            "A<=C is uncrowded; A>C is crowded. Use the actual plan and forecast "
            "below as context, not a mandatory threshold policy. Choose attend "
            "or stay_away, with arguments {}. Your choice stands even when it "
            "differs from the forecast threshold heuristic.\n"
            f"COMPLETED CONTEXT:\n{observation}\n"
            f"VALIDATED FIRST PLAN:\n{decoded_plan}"
        )
        choice = self.choose_action(prompt=selection_prompt, actions=list(ACTION_NAMES))
        if choice.name not in ACTION_NAMES or choice.arguments != {}:
            raise ValueError("El Farol requires attend or stay_away with no arguments")
        heuristic = (
            "attend" if forecast <= self.model.crowding_threshold else "stay_away"
        )
        return DecisionRecord(
            round=round_number,
            agent_id=self.unique_id,
            public_history=public_history,
            forecast=forecast,
            choice=choice.name,
            rationale=choice.rationale,
            planning_prompt=planning_prompt,
            planning_system_prompt=planning_system_prompt,
            planning_text=self.reasoning.planning_text,
            decoded_plan=decoded_plan,
            selection_prompt=selection_prompt,
            selection_text=self.selection_text,
            forecast_threshold_choice=heuristic,
            differs_from_forecast_rule=choice.name != heuristic,
            forecast_out_of_population_range=not 0
            <= forecast
            <= self.model.population_size,
        )

    def stage_feedback(self, feedback: Feedback) -> None:
        self.memory.add_to_memory(type="feedback", content=asdict(feedback))
