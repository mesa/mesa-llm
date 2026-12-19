"""Completed-round orchestration for the two-request El Farol example."""

from __future__ import annotations

import logging
import threading
from collections.abc import Sequence
from dataclasses import dataclass

from mesa import Model
from mesa.datacollection import DataCollector

from examples.el_farol.agents import (
    ACTION_NAMES,
    DecisionRecord,
    ElFarolAgent,
    Feedback,
)
from examples.el_farol.configuration import (
    positive_integer,
    synthetic_history,
    validate_configuration,
    validate_history,
    validate_seed,
)

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class AttendanceRecord:
    round: int
    attendance: int
    synthetic: bool


@dataclass(frozen=True)
class RoundOutcome:
    round: int
    attendance: int
    crowded: bool
    decisions: tuple[DecisionRecord, ...]
    feedback: tuple[Feedback, ...]


class ElFarolModel(Model):
    """Validate all choices before commitments; publish only completed rounds.

    Mesa's steps counter counts attempts. completed_rounds counts outcomes.
    An error stops the instance; Reset constructs a new run without replay.
    """

    def __init__(
        self,
        *,
        population_size: int = 50,
        crowding_threshold: int | None = None,
        memory_size: int = 10,
        personal_memory_size: int = 10,
        use_personal_memory: bool = True,
        numpy_seed: int = 42,
        mesa_seed: int = 42,
        initial_history: Sequence[int] | None = None,
        llm_model: str = "ollama_chat/llama3.2:3b",
        api_base: str | None = None,
    ):
        crowding_threshold = validate_configuration(
            population_size, crowding_threshold, memory_size
        )
        positive_integer("personal_memory_size", personal_memory_size)
        if type(use_personal_memory) is not bool:
            raise ValueError("use_personal_memory must be a Boolean")
        validate_seed("numpy_seed", numpy_seed)
        validate_seed("mesa_seed", mesa_seed)
        history = (
            synthetic_history(population_size, memory_size, numpy_seed)
            if initial_history is None
            else validate_history(initial_history, population_size, memory_size)
        )
        if (
            not isinstance(llm_model, str)
            or "/" not in llm_model
            or not all(llm_model.split("/", 1))
        ):
            raise ValueError("llm_model must have provider/model format")
        super().__init__(rng=mesa_seed)
        self.population_size = population_size
        self.crowding_threshold = crowding_threshold
        self.memory_size = memory_size
        self.public_history_size = 2 * memory_size
        self.personal_memory_size = personal_memory_size
        self.use_personal_memory = use_personal_memory
        self.numpy_seed = numpy_seed
        self.mesa_seed = mesa_seed
        self.llm_model = llm_model
        self.api_base = api_base
        self.initial_history = history
        self.completed_rounds = 0
        self.last_attendance: int | None = None
        self._round_history: list[RoundOutcome] = []
        self._in_round = False
        self.execution_lock = threading.Lock()
        self.failed_round: int | None = None
        self.failure: str | None = None
        self._commitments: dict[int, str] = {}
        self._approved_choices: dict[int, str] = {}
        self.datacollector = DataCollector(
            model_reporters={
                "CompletedRound": "completed_rounds",
                "Attendance": "last_attendance",
                "Threshold": "crowding_threshold",
            }
        )
        # History and all scientific configuration precede provider construction.
        self._participants = tuple(
            ElFarolAgent(self, llm_model=llm_model, api_base=api_base)
            for _ in range(population_size)
        )

    @property
    def round_history(self) -> tuple[RoundOutcome, ...]:
        """Completed-only researcher evidence, never supplied wholesale to agents."""
        return tuple(self._round_history)

    @property
    def attendance_series(self) -> tuple[AttendanceRecord, ...]:
        """Full public series with synthetic and completed observations labeled."""
        prehistory = tuple(
            AttendanceRecord(index, attendance, True)
            for index, attendance in enumerate(
                self.initial_history, start=1 - len(self.initial_history)
            )
        )
        return prehistory + tuple(
            AttendanceRecord(outcome.round, outcome.attendance, False)
            for outcome in self._round_history
        )

    @property
    def public_history(self) -> tuple[AttendanceRecord, ...]:
        """Immutable last-2m completed observations shared by all participants."""
        return self.attendance_series[-self.public_history_size :]

    @property
    def commitments(self) -> dict[int, str]:
        """Diagnostic copy of the latest attempt; never supplied in a request."""
        return dict(self._commitments)

    def commit(self, agent: ElFarolAgent, choice: str) -> dict:
        """Accept one approved choice during the commitment phase."""
        if (
            not self.running
            or not self._in_round
            or not self._approved_choices
            or agent not in self._participants
        ):
            raise RuntimeError("Commitments require a fully validated round")
        if choice != self._approved_choices.get(agent.unique_id):
            raise ValueError("Commitment differs from the previously validated choice")
        if agent.unique_id in self._commitments:
            raise RuntimeError("Agent already committed in this round")
        self._commitments[agent.unique_id] = choice
        return {"round": self.completed_rounds + 1, "choice": choice}

    def step(self) -> None:
        """Publish a round only after commitments, feedback and memory succeed."""
        if not self.running:
            return
        if not self.execution_lock.acquire(blocking=False):
            raise RuntimeError("An El Farol round is already in progress")
        self._in_round = True
        round_number = self.completed_rounds + 1
        self._commitments = {}
        previous_memories = [
            tuple(agent.memory.short_term_memory) for agent in self._participants
        ]
        try:
            outcome = self._complete_round(round_number)
            self._round_history.append(outcome)
            self.completed_rounds = round_number
            self.last_attendance = outcome.attendance
            self.datacollector.collect(self)
        except Exception as error:
            if self.completed_rounds == round_number:
                message = (
                    f"Output collection failed after completed round {round_number}"
                )
            else:
                self.failed_round = round_number
                message = f"Round {round_number} failed"
                # No partial completed personal entries, even on finalization failure.
                for agent, previous in zip(
                    self._participants, previous_memories, strict=True
                ):
                    agent.memory.short_term_memory.clear()
                    agent.memory.short_term_memory.extend(previous)
                    agent.memory.step_content = {}
                    agent.memory._current_step_entry = None
                    agent.memory._reset_step_event_order()
            self.failure = f"{message}: {type(error).__name__}: {error}"
            self.running = False
            logger.exception("%s", self.failure)
        finally:
            self._approved_choices = {}
            self._in_round = False
            self.execution_lock.release()

    def _complete_round(self, round_number: int) -> RoundOutcome:
        if tuple(self.agents) != self._participants:
            raise ValueError("El Farol requires its original fixed population")
        snapshot = self.public_history
        for agent in self._participants:
            agent.memory.process_step(pre_step=True)
        decisions = tuple(
            agent.decide(round_number, snapshot) for agent in self._participants
        )
        for agent, decision in zip(self._participants, decisions, strict=True):
            if decision.agent_id != agent.unique_id or decision.round != round_number:
                raise ValueError("Decision does not belong to this agent and round")
            agent._action_manager.validate(
                agent, decision.action_choice(), actions=list(ACTION_NAMES)
            )
        self._approved_choices = {
            decision.agent_id: decision.choice for decision in decisions
        }
        for agent, decision in zip(self._participants, decisions, strict=True):
            agent.execute_action(decision.action_choice(), actions=list(ACTION_NAMES))
        self._approved_choices = {}
        if len(self._commitments) != self.population_size:
            raise RuntimeError("A completed round requires one commitment per agent")
        attendance = sum(choice == "attend" for choice in self._commitments.values())
        crowded = attendance > self.crowding_threshold
        feedback = tuple(
            Feedback(
                round=round_number,
                agent_id=decision.agent_id,
                forecast=decision.forecast,
                choice=decision.choice,
                attendance=attendance,
                crowded=crowded,
                outcome=(
                    "stayed_away"
                    if decision.choice == "stay_away"
                    else "attended_crowded"
                    if crowded
                    else "attended_uncrowded"
                ),
                forecast_error=attendance - decision.forecast,
            )
            for decision in decisions
        )
        for agent, item in zip(self._participants, feedback, strict=True):
            agent.stage_feedback(item)
        for agent in self._participants:
            agent.memory.process_step()
            # Mesa counts attempted steps, including rejected concurrent calls.
            agent.memory.short_term_memory[-1].step = round_number
        return RoundOutcome(round_number, attendance, crowded, decisions, feedback)
