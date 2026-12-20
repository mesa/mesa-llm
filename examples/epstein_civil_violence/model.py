"""Capacity-one Civil Violence mechanics with sequential LLM decisions."""

import logging
import threading
from copy import deepcopy

import numpy as np
from mesa.datacollection import DataCollector
from mesa.discrete_space import OrthogonalVonNeumannGrid
from mesa.model import Model

from mesa_llm.recording.simulation_recorder import SimulationRecorder

if __package__:
    from . import actions
    from .agents import Citizen, CitizenState, Cop, public_state
    from .initialization import fixed_layout, validate_parameters
else:
    import actions  # noqa: F401
    from agents import Citizen, CitizenState, Cop, public_state
    from initialization import fixed_layout, validate_parameters

logger = logging.getLogger(__name__)


class EpsteinModel(Model):
    """Complete each agent's role and movement before activating the next agent.

    Mesa's steps counts attempts. Completed steps, snapshots, and collection
    describe whole-population boundaries. Failed steps preserve partial effects.
    """

    citizen_class = Citizen
    cop_class = Cop

    def __init__(
        self,
        initial_cops: int = 4,
        initial_citizens: int = 34,
        width: int = 8,
        height: int = 6,
        llm_model: str = "ollama_chat/llama3.2:3b",
        vision: int = 1,
        api_base: str | None = None,
        seed=42,
        *,
        threshold: float = 0.1,
        regime_legitimacy: float = 0.8,
        arrest_prob_constant: float = 2.3,
        max_jail_term: int = 1000,
        movement: bool = True,
        console_display=None,
    ):
        configuration = {
            "initial_citizens": initial_citizens,
            "initial_cops": initial_cops,
            "width": width,
            "height": height,
            "vision": vision,
            "seed": seed,
            "regime_legitimacy": regime_legitimacy,
            "threshold": threshold,
            "arrest_prob_constant": arrest_prob_constant,
            "max_jail_term": max_jail_term,
            "movement": movement,
        }
        validate_parameters(**configuration)
        super().__init__(rng=seed)
        # Match the protected fixed-count adapter's Python and NumPy streams.
        self._seed = int(
            np.random.SeedSequence(seed).generate_state(1, dtype=np.uint32)[0]
        )
        self.random.seed(self._seed)
        self.execution_lock = threading.RLock()
        self._step_in_progress = False
        self.console_display = console_display
        self.threshold = threshold
        self.width, self.height = width, height
        self.vision = vision
        self.movement = movement
        self.max_jail_term = max_jail_term
        self.grid = OrthogonalVonNeumannGrid(
            (width, height), capacity=1, torus=True, random=self.random
        )
        for cell in self.grid.all_cells:
            # Mesa 3.5.0 passes capacity as Cell.position; match the adapter fix.
            cell.capacity = self.grid.capacity
            cell.position = None
        cells = {cell.coordinate: cell for cell in self.grid.all_cells}

        self.completed_steps = 0
        self.activation_order = None
        self._activation_record = None
        self.activation_records = []
        self.failure = None
        self.failed_step = None
        self.datacollector = DataCollector(
            model_reporters={
                state.name.lower(): (
                    lambda model, state=state: sum(
                        isinstance(agent, Citizen) and agent.state is state
                        for agent in model.agents
                    )
                )
                for state in CitizenState
            },
            agent_reporters={
                "jail_sentence": lambda agent: getattr(
                    agent, "jail_sentence_left", None
                ),
                "arrest_probability": lambda agent: getattr(
                    agent, "arrest_probability", None
                ),
            },
        )
        for role, position in fixed_layout(
            self.random,
            width=width,
            height=height,
            initial_citizens=initial_citizens,
            initial_cops=initial_cops,
        ):
            citizen = role == "citizen"
            parameters = (
                {
                    "threshold": threshold,
                    "regime_legitimacy": regime_legitimacy,
                    "arrest_prob_constant": arrest_prob_constant,
                }
                if citizen
                else {"max_jail_term": max_jail_term}
            )
            agent = (self.citizen_class if citizen else self.cop_class)(
                self,
                llm_model=llm_model,
                system_prompt="",
                vision=vision,
                internal_state=None,
                api_base=api_base,
                step_prompt=None,
                **parameters,
            )
            agent.move_to(cells[position])

        self.recorder = SimulationRecorder(model=self, output_dir="recordings")
        self.recorder.simulation_metadata["configuration"] = {
            **configuration,
            "llm_model": llm_model,
            "api_base": api_base,
            "policy": "llm_role_then_movement",
            "initialization_mode": "fixed",
            "python_random_seed": self._seed,
        }
        for agent in self.agents:
            agent.recorder = self.recorder
        self.snapshots = [self.snapshot()]
        self.recorder.record_model_event(
            "initial_snapshot", deepcopy(self.snapshots[0])
        )
        self.datacollector.collect(self)

    def snapshot(self):
        """Copy current public spatial state and counts, never private traits."""
        agents = [public_state(agent) for agent in self.agents]
        positions = [agent["position"] for agent in agents]
        if len(positions) != len(set(positions)) or any(
            len(cell.agents) > 1 for cell in self.grid.all_cells
        ):
            raise RuntimeError("Capacity-one occupancy invariant violated.")
        return {
            "step": self.steps,
            "completed_steps": self.completed_steps,
            "agents": agents,
            "counts": {
                state.name.lower(): sum(item["state"] == state.name for item in agents)
                for state in CitizenState
            },
        }

    def _wrapped_step(self):
        """Protect Mesa's attempted-step counter as well as agent activation."""
        if not self.execution_lock.acquire(blocking=False):
            return
        try:
            if self._step_in_progress or not self.running:
                return
            self._step_in_progress = True
            try:
                super()._wrapped_step()
            finally:
                self._step_in_progress = False
        finally:
            self.execution_lock.release()

    def activate_agent(self, agent):
        """Serialize individual activations with shared-model population steps."""
        with self.execution_lock:
            return self._activate_one(agent)

    def _activate_one(self, agent):
        """Execute and record one activation; collection stays at step boundaries."""
        if agent.model is not self or agent not in self.agents:
            raise ValueError("The agent must belong to this model.")
        if self._activation_record is not None:
            raise RuntimeError("Agent activations cannot be interleaved.")
        record = {
            "step": self.steps,
            "activation_order": self.activation_order,
            "agent_id": agent.unique_id,
            "role": public_state(agent)["role"],
            "kind": "detention"
            if getattr(agent, "jail_sentence_left", 0) > 0
            else "decision",
            "before": self.snapshot(),
            "phases": [],
            "status": "started",
        }
        self.activation_records.append(record)
        self._activation_record = record
        try:
            agent.step()
            record["status"] = "completed"
        except Exception as error:
            record.update(status="failed", error=f"{type(error).__name__}: {error}")
            raise
        finally:
            self._activation_record = None
            record["after"] = self.snapshot()

    def _activate(self, agent):
        return self.activate_agent(agent)

    def step(self):
        """Shuffle once, activate sequentially, then publish a completed snapshot."""
        if not self.running:
            return
        completed_before = self.completed_steps
        try:
            self.recorder.record_model_event("step_start", {"step": self.steps})
            for order, agent in enumerate(self.agents.shuffle(), start=1):
                self.activation_order = order
                self.activate_agent(agent)
                self.recorder.record_event(
                    "activation",
                    deepcopy(self.activation_records[-1]),
                    agent_id=agent.unique_id,
                )
            self.completed_steps += 1
            self.snapshots.append(self.snapshot())
            self.recorder.record_model_event("step_end", deepcopy(self.snapshots[-1]))
            self.datacollector.collect(self)
        except Exception as error:
            self.running = False
            if self.completed_steps == completed_before:
                self.failed_step = self.steps
                message = f"Step {self.steps} failed"
            else:
                message = f"Output failed after completed step {self.steps}"
            self.failure = f"{message}: {type(error).__name__}: {error}"
            logger.exception("%s", self.failure)
            try:
                self.recorder.record_model_event(
                    "failure",
                    {
                        "error": self.failure,
                        "snapshot": self.snapshot(),
                        "activation": deepcopy(self.activation_records[-1])
                        if self.activation_records
                        else None,
                    },
                )
            except Exception:
                logger.exception(
                    "Could not write failure event; model records remain available"
                )
        finally:
            self.activation_order = None

    def save_recording(self, filename=None, format="json"):
        """Explicitly save completed and failed evidence using the supplied recorder."""
        self.recorder.simulation_metadata.update(
            completed_steps=self.completed_steps,
            failure=self.failure,
        )
        return self.recorder.save(filename=filename, format=format)


if __name__ == "__main__":
    model = EpsteinModel()
    try:
        model.step()
    finally:
        print(model.save_recording())
    if model.failure:
        raise SystemExit(model.failure)
