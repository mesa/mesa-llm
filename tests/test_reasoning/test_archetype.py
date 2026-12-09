"""Unit tests for ArchetypeReasoning. No external LLM service required.

Run in the Mesa-LLM repository with: pytest -q tests/test_reasoning/test_archetype.py
"""

import asyncio
import random
import time
from concurrent.futures import ThreadPoolExecutor
from threading import Event, Lock
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from mesa_llm.reasoning.archetype import (
    ArchetypeReasoning,
    parse_action,
)


def response(content):
    return SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content=content))]
    )


class FakeActions:
    names = ("buy", "contact_partner", "wait")

    def available_actions(self, agent):
        return self.names

    def validate(self, agent, action):
        if action.name not in self.names or action.arguments:
            raise ValueError("Invalid action")
        return action


class FakeLLM:
    active_model = "mock-model"

    def __init__(self, outputs=None, delay=0):
        self.outputs = iter(outputs) if outputs is not None else None
        self.calls = 0
        self.delay = delay

    def generate(self, **kwargs):
        self.calls += 1
        return response(next(self.outputs) if self.outputs else "buy")

    async def agenerate(self, **kwargs):
        if self.delay:
            await asyncio.sleep(self.delay)
        return self.generate(**kwargs)


class FakeModel:
    def __init__(self, seed=42):
        self.steps = 1
        self.random = random.Random(seed)
        self.agents = []


class FakeAgent:
    def __init__(self, model, reasoning_cls, group, llm, system_prompt="system"):
        self.model = model
        self.group = group
        self.llm = llm
        self.system_prompt = system_prompt
        self.step_prompt = "Choose an action"
        self._action_manager = FakeActions()
        self.memory = SimpleNamespace(add_to_memory=Mock())
        self.reasoning = reasoning_cls(agent=self)
        self.obs_calls = 0
        model.agents.append(self)

    def generate_obs(self):
        self.obs_calls += 1
        return SimpleNamespace(step=self.model.steps)


def setup(ngroups=2, per_group=3, n=3, outputs=None, display="off", **kwargs):
    model = FakeModel()
    llm = FakeLLM(outputs)
    reasoning_cls = ArchetypeReasoning.configure(
        n=n,
        key_fn=lambda agent, obs: agent.group,
        display=display,
        **kwargs,
    )
    agents = [
        FakeAgent(model, reasoning_cls, group, llm)
        for group in range(ngroups)
        for _ in range(per_group)
    ]
    return model, llm, agents


@pytest.mark.parametrize(
    "text,expected",
    [
        ("buy", "buy"),
        ("BUY", "buy"),
        ("`contact_partner`", "contact_partner"),
        ("I'll choose to `contact_partner`.", "contact_partner"),
        ('{"action":"wait"}', "wait"),
        ("<think>buy</think>wait", "wait"),
        ("buy or wait", None),
        ("contact_partner and wait", None),
        ("unknown_action", None),
        ("", None),
    ],
)
def test_parse_action(text, expected):
    assert parse_action(response(text), FakeActions.names) == expected


def test_shared_llm_calls_and_frozen_plans():
    model, llm, agents = setup(ngroups=2, per_group=8, n=3)
    plans = [agent.reasoning.plan() for agent in agents]
    assert llm.calls == 6  # two groups, three samples each
    assert len(agents[0].reasoning.manager._groups) == 2
    assert len(agents[0].reasoning.manager._plans) == 16
    assert all(a.obs_calls == 1 for a in agents)
    assert agents[0].reasoning.plan() is plans[0]
    assert llm.calls == 6


def test_probability_estimation():
    _, llm, agents = setup(
        ngroups=1, per_group=5, n=4, outputs=["buy", "buy", "wait", "contact_partner"]
    )
    plans = [a.reasoning.plan() for a in agents]
    assert llm.calls == 4
    assert all(
        p.probabilities
        == {
            "buy": 0.5,
            "contact_partner": 0.25,
            "wait": 0.25,
        }
        for p in plans
    )


def test_independent_sampling_shared_distribution():
    _, _, agents = setup(ngroups=1, per_group=100, n=2, outputs=["buy", "wait"])
    plans = [a.reasoning.plan() for a in agents]
    assert all(p.probabilities == plans[0].probabilities for p in plans)
    assert {p.action.name for p in plans} == {"buy", "wait"}


def test_next_step_reestimates_and_snapshots_again():
    model, llm, agents = setup(n=2)
    old = [a.reasoning.plan() for a in agents]
    model.steps += 1
    new = [a.reasoning.plan() for a in agents]
    assert llm.calls == 8
    assert all(a.obs_calls == 2 for a in agents)
    assert all(a is not b for a, b in zip(old, new))


def test_group_membership_changes_next_step():
    model, llm, agents = setup(n=2)
    agents[0].reasoning.plan()
    agents[0].group = 99
    assert agents[0].reasoning.plan().archetype_key == 0  # frozen this step
    model.steps += 1
    assert agents[0].reasoning.plan().archetype_key == 99
    assert len(agents[0].reasoning.manager._groups) == 3
    assert llm.calls == 10  # previous two groups, then three


def test_invalid_reply_retried():
    _, llm, agents = setup(
        ngroups=1, n=2, outputs=["bad", "buy", "wait"], max_retries=1
    )
    plan = agents[0].reasoning.plan()
    assert llm.calls == 3
    assert plan.probabilities == {"buy": 0.5, "contact_partner": 0.0, "wait": 0.5}
    assert agents[0].reasoning.manager.invalid_responses == 1


def test_failed_estimation_does_not_publish_partial_plans():
    _, llm, agents = setup(
        ngroups=2, n=1, outputs=["buy", "bad", "bad", "wait", "buy"], max_retries=1
    )
    manager = agents[0].reasoning.manager
    with pytest.raises(ValueError, match="Invalid LLM action"):
        agents[0].reasoning.plan()
    assert manager.step is None
    assert manager._plans == {}
    # Retry the full step after bad responses, not just one agent.
    assert agents[0].reasoning.plan().action.name == "wait"
    assert llm.calls == 5
    assert len(manager._plans) == len(agents)


def test_detailed_display_records_group_statistics():
    _, _, agents = setup(ngroups=1, per_group=2, n=1, display="detailed")
    a = agents[0]
    a.reasoning.plan()
    a.reasoning.plan()
    assert a.memory.add_to_memory.call_count == 1
    metadata = a.memory.add_to_memory.call_args.kwargs["content"]
    assert metadata["total_agents"] == 2
    assert metadata["group_size"] == 2
    assert metadata["total_archetypes"] == 1


def test_configuration_validation():
    for val in (0, -1, True, 1.5):
        with pytest.raises(ValueError):
            ArchetypeReasoning.configure(key_fn=lambda a, o: 1, n=val)
    with pytest.raises(ValueError):
        ArchetypeReasoning.configure(key_fn=lambda a, o: 1, max_retries=-1)


def test_invalid_unhashable_key():
    model = FakeModel()
    config = ArchetypeReasoning.configure(key_fn=lambda a, o: ["list"], display="off")
    agent = FakeAgent(model, config, "unused", FakeLLM())
    with pytest.raises(ValueError, match="hashable"):
        agent.reasoning.plan()



def test_sync_threaded_preparation_runs_once():
    """Concurrent sync plans must reuse one frozen batch per timestep."""
    _, llm, agents = setup(ngroups=1, per_group=2, n=1)
    first_request_started = Event()
    release_first_request = Event()
    counter_lock = Lock()

    def blocking_generate(**kwargs):
        with counter_lock:
            llm.calls += 1
            attempt = llm.calls
        first_request_started.set()
        if not release_first_request.wait(timeout=5):
            raise TimeoutError("Blocked LLM request was not released")
        return response("buy" if attempt == 1 else "wait")

    llm.generate = blocking_generate

    def second_plan(started):
        started.set()
        return agents[1].reasoning.plan()

    with ThreadPoolExecutor(max_workers=2) as pool:
        first = pool.submit(agents[0].reasoning.plan)
        try:
            assert first_request_started.wait(timeout=5)
            second_started = Event()
            second = pool.submit(second_plan, second_started)
            assert second_started.wait(timeout=5)
            # Keep the first request blocked while the second worker starts.
            time.sleep(0.05)
        finally:
            release_first_request.set()
        first_plan = first.result(timeout=5)
        second_plan_result = second.result(timeout=5)

    manager = agents[0].reasoning.manager
    assert llm.calls == 1
    assert first_plan is manager.get_plan(agents[0])
    assert second_plan_result is manager.get_plan(agents[1])
    assert first_plan.probabilities == second_plan_result.probabilities
    assert agents[0].obs_calls == agents[1].obs_calls == 1


def test_lazy_manager_creation_is_thread_safe(monkeypatch):
    """Two workers must not create distinct managers for one model/class."""
    import mesa_llm.reasoning.archetype as archetype_module

    _, _, agents = setup(ngroups=1, per_group=2, n=1)
    original_init = archetype_module.ArchetypeManager.__init__
    first_constructor_started = Event()
    release_first_constructor = Event()
    counter_lock = Lock()
    constructor_calls = 0

    def slow_init(self, *args, **kwargs):
        nonlocal constructor_calls
        with counter_lock:
            constructor_calls += 1
            first = constructor_calls == 1
        if first:
            first_constructor_started.set()
            if not release_first_constructor.wait(timeout=5):
                raise TimeoutError("Manager constructor was not released")
        original_init(self, *args, **kwargs)

    monkeypatch.setattr(archetype_module.ArchetypeManager, "__init__", slow_init)

    def read_manager(started):
        started.set()
        return agents[1].reasoning.manager

    with ThreadPoolExecutor(max_workers=2) as pool:
        first = pool.submit(lambda: agents[0].reasoning.manager)
        try:
            assert first_constructor_started.wait(timeout=5)
            second_started = Event()
            second = pool.submit(read_manager, second_started)
            assert second_started.wait(timeout=5)
            time.sleep(0.05)
        finally:
            release_first_constructor.set()
        first_manager = first.result(timeout=5)
        second_manager = second.result(timeout=5)

    assert constructor_calls == 1
    assert first_manager is second_manager


def test_async_concurrent_callers_share_preparation():
    async def run():
        model, llm, agents = setup(ngroups=2, per_group=10, n=4)
        llm.delay = 0.001
        plans = await asyncio.gather(*(agent.reasoning.aplan() for agent in agents))
        assert llm.calls == 8
        assert len(plans) == 20
        assert all(a.obs_calls == 1 for a in agents)
        return agents[0].reasoning.manager

    manager = asyncio.run(run())
    assert manager.step == 1


def test_async_retry():
    async def run():
        _, llm, agents = setup(ngroups=1, n=1, outputs=["wrong", "wait"], max_retries=1)
        plan = await agents[0].reasoning.aplan()
        assert plan.action.name == "wait"
        assert llm.calls == 2

    asyncio.run(run())


def test_sync_async_mix_is_rejected():
    _, _, agents = setup(ngroups=1, n=1)
    agents[0].reasoning.plan()
    with pytest.raises(RuntimeError, match="Cannot mix"):
        asyncio.run(agents[0].reasoning.aplan())
