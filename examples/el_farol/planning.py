"""Two-request El Farol planning: one validated response, no executor."""

from __future__ import annotations

import json
import math

from mesa_llm.reasoning.cot import CoTReasoning
from mesa_llm.reasoning.reasoning import _UNSET, Observation, Plan, ToolSelection


def _unique_object(pairs: list[tuple]) -> dict:
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Duplicate planning field: {key}")
        result[key] = value
    return result


def _invalid_constant(value: str):
    raise ValueError(f"Planning response contains a nonfinite number: {value}")


def parse_planning_response(text: str, population_size: int | None = None) -> dict:
    """Decode one complete object without repairing or inferring its fields."""
    if not isinstance(text, str):
        raise ValueError("Planning response must be a JSON object in text")
    result = json.loads(
        text, object_pairs_hook=_unique_object, parse_constant=_invalid_constant
    )
    if not isinstance(result, dict) or set(result) != {
        "plan",
        "forecast_total_attendance",
    }:
        raise ValueError(
            "Planning response requires only plan and forecast_total_attendance"
        )
    if not isinstance(result["plan"], str) or not result["plan"].strip():
        raise ValueError("Planning response requires a nonempty plan string")
    forecast = result["forecast_total_attendance"]
    if type(forecast) not in (int, float):
        raise ValueError("Forecast must be a JSON number")
    if type(forecast) is float and not math.isfinite(forecast):
        raise ValueError("Forecast must be finite")
    return result


class ElFarolReasoning(CoTReasoning):
    """Specialize the supported planning interface without an executor request."""

    def __init__(self, agent):
        super().__init__(agent)
        self.planning_result: dict | None = None
        self.planning_text: str | None = None

    def get_cot_system_prompt(self, obs: Observation) -> str:
        return (
            "You are an autonomous agent planning an El Farol decision. "
            "Return exactly one JSON object with only plan and "
            "forecast_total_attendance. The plan is a nonempty string explaining "
            "how the supplied completed observation and personal experience inform "
            "your expectation or proposed behavior. The forecast is a JSON number "
            "for expected TOTAL attendance, not a commitment. Fractional "
            "expectations are allowed. Do not add Markdown or surrounding text. "
            "A separate request will choose attendance.\n\n"
            f"# Agent Persona\n{self.agent.system_prompt}\n\n"
            f"# Current Completed Context\n{obs}\n"
        )

    def plan(
        self,
        prompt: str | None = None,
        obs: Observation | None = None,
        ttl: int = 1,
        tools: ToolSelection | object = _UNSET,
        tool_calls: str | None = "none",
        selected_tools: ToolSelection | object = _UNSET,
    ) -> Plan:
        self.planning_result = None
        self.planning_text = None
        if prompt is None:
            prompt = self.agent.step_prompt
        if prompt is None:
            raise ValueError("No planning prompt supplied")
        if obs is None:
            obs = self.agent.generate_obs()
        tools = self._resolve_tools_argument(tools, selected_tools)
        if self._get_tools_schema(tools) or tool_calls not in (None, "none"):
            raise ValueError("El Farol planning exposes no tools")
        # Both requests use the framework's one-attempt transport context.
        with self.agent.llm._one_shot_completion():
            response = self.agent.llm.generate(
                prompt=prompt,
                system_prompt=self.get_cot_system_prompt(obs),
                tool_schema=[],
                tool_choice="none",
                response_format={
                    "type": "json_schema",
                    "json_schema": {
                        "name": "el_farol_planning",
                        "strict": True,
                        "schema": {
                            "type": "object",
                            "properties": {
                                "plan": {"type": "string", "minLength": 1},
                                "forecast_total_attendance": {
                                    "type": "number",
                                },
                            },
                            "required": ["plan", "forecast_total_attendance"],
                            "additionalProperties": False,
                        },
                    },
                },
            )
        message = response.choices[0].message
        self.planning_text = message.content
        self.planning_result = parse_planning_response(
            self.planning_text, self.agent.model.population_size
        )
        self.agent.memory.add_to_memory(type="plan", content=dict(self.planning_result))
        self.agent._step_display_data["plan_content"] = self.planning_text
        return Plan(step=obs.step, llm_plan=message, ttl=ttl, tools=[])
