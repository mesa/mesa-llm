"""Opt-in capture of raw exchanges and separately validated two-stage results."""

from __future__ import annotations

from contextlib import ExitStack, contextmanager
from copy import deepcopy
from dataclasses import asdict
from functools import wraps
from itertools import count
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from examples.el_farol.agents import ElFarolAgent
    from examples.el_farol.model import ElFarolModel
    from mesa_llm.recording.simulation_recorder import SimulationRecorder


def _error_content(error: Exception) -> dict:
    return {"type": type(error).__name__, "message": str(error)}


@contextmanager
def _capture_agent(agent: ElFarolAgent, recorder: SimulationRecorder, request_orders):
    llm = agent.llm
    generate = llm.generate
    build_kwargs = llm._build_completion_kwargs
    choose_action = agent.choose_action
    plan = agent.reasoning.plan
    calls_by_round = {}
    metadata = {}
    exchange = None

    @wraps(build_kwargs)
    def observed_kwargs(*args, **kwargs):
        nonlocal exchange
        completion_kwargs = build_kwargs(*args, **kwargs)
        if exchange is not None:
            exchange["status"] = "retried_without_response"
        metadata["request_order"] = next(request_orders)
        response_format = completion_kwargs.get("response_format")
        if isinstance(response_format, type):
            response_format = response_format.model_json_schema()
        exchange = {
            "messages": deepcopy(completion_kwargs["messages"]),
            "response_format": deepcopy(response_format),
            "raw_response": None,
            "status": "pending",
            "error": None,
        }
        recorder.record_event(
            "llm_exchange",
            content=exchange,
            agent_id=agent.unique_id,
            metadata=metadata.copy(),
        )
        return completion_kwargs

    @wraps(generate)
    def observed_generate(*args, **kwargs):
        nonlocal metadata, exchange
        round_number = agent.model.completed_rounds + 1
        call_order = calls_by_round.get(round_number, 0) + 1
        calls_by_round[round_number] = call_order
        stages = ("planning", "action_selection")
        metadata = {
            "round": round_number,
            "activation_order": tuple(agent.model.agents).index(agent) + 1,
            "call_stage": stages[call_order - 1] if call_order <= 2 else "unknown",
            "call_order": call_order,
        }
        exchange = None
        try:
            response = generate(*args, **kwargs)
        except Exception as error:
            if exchange is not None:
                exchange.update(status="failed", error=_error_content(error))
            else:
                recorder.record_event(
                    "llm_call_failure",
                    content={"error": _error_content(error)},
                    agent_id=agent.unique_id,
                    metadata=metadata.copy(),
                )
            raise
        if exchange is not None:
            exchange.update(
                status="returned", raw_response=response.model_dump(mode="json")
            )
        return response

    @wraps(plan)
    def observed_plan(*args, **kwargs):
        try:
            result = plan(*args, **kwargs)
        except Exception as error:
            recorder.record_event(
                "planning_result",
                content={"result": None, "error": _error_content(error)},
                agent_id=agent.unique_id,
                metadata=metadata.copy(),
            )
            raise
        recorder.record_event(
            "planning_result",
            content={
                "result": deepcopy(agent.reasoning.planning_result),
                "error": None,
                "forecast_out_of_population_range": not 0
                <= agent.reasoning.planning_result["forecast_total_attendance"]
                <= agent.model.population_size,
            },
            agent_id=agent.unique_id,
            metadata=metadata.copy(),
        )
        return result

    @wraps(choose_action)
    def observed_choice(*args, **kwargs):
        try:
            choice = choose_action(*args, **kwargs)
        except Exception as error:
            recorder.record_event(
                "action_selection",
                content={"choice": None, "error": _error_content(error)},
                agent_id=agent.unique_id,
                metadata=metadata.copy(),
            )
            raise
        recorder.record_event(
            "action_selection",
            content={"choice": choice.model_dump(mode="json"), "error": None},
            agent_id=agent.unique_id,
            metadata=metadata.copy(),
        )
        return choice

    # Instance hooks leave the provider function and framework classes unchanged.
    with ExitStack() as cleanup:
        for obj, name, value in (
            (llm, "_build_completion_kwargs", observed_kwargs),
            (llm, "generate", observed_generate),
            (agent, "choose_action", observed_choice),
            (agent.reasoning, "plan", observed_plan),
            (agent, "recorder", recorder),
        ):
            if name in vars(obj):
                cleanup.callback(setattr, obj, name, vars(obj)[name])
            else:
                cleanup.callback(vars(obj).pop, name)
            setattr(obj, name, value)
        yield


@contextmanager
def capture_exchanges(
    model: ElFarolModel,
    recorder: SimulationRecorder,
    *,
    evidence_kind: str = "unspecified",
):
    """Observe calls during sequential rounds without changing their inputs.

    Messages are captured at ModuleLLM's completion-argument boundary. Responses
    are the objects returned by LiteLLM, not provider wire payloads. Both stages
    disable retries. Set evidence_kind="scripted/offline" for fixture evidence.
    Use the existing action recorder callback for committed action results.
    """
    if recorder.model is not model:
        raise ValueError("The recorder must belong to this model")
    recorder.simulation_metadata["exchange_capture"] = {
        "evidence_kind": evidence_kind,
        "request_boundary": "ModuleLLM._build_completion_kwargs",
        "response_boundary": "ModuleLLM.generate return (LiteLLM response)",
        "provider_wire_payloads": False,
        "provider_internal_retries_visible": False,
    }
    request_orders = count(1 + len(recorder.get_events_by_type("llm_exchange")))
    with ExitStack() as cleanup:
        for agent in model.agents:
            cleanup.enter_context(_capture_agent(agent, recorder, request_orders))
        yield recorder


def export_recording(
    model: ElFarolModel, recorder: SimulationRecorder, filename: str = "recording.json"
):
    """Save completed outcomes and diagnostic failure state without inference.

    The caller supplies source revision, file hashes, and live-run metadata in
    ``recorder.simulation_metadata``. A snapshot is not a target-duration claim.
    """
    if recorder.model is not model:
        raise ValueError("The recorder must belong to this model")
    recorder.record_model_event(
        "el_farol_snapshot",
        {
            "round_history": [asdict(item) for item in model.round_history],
            "attendance_series": [asdict(item) for item in model.attendance_series],
            "commitments": model.commitments,
            "completed_rounds": model.completed_rounds,
            "failed_round": model.failed_round,
            "failure": model.failure,
            "status": "failed" if model.failure is not None else "checkpoint",
        },
    )
    return recorder.save(filename)
