"""Experimental snapshot-staged archetype reasoning for Mesa-LLM.

The first archetype plan in a Mesa timestep snapshots all participating agents,
queries the LLM ``n`` valid times per distinct decision group, and independently
samples one registered zero-argument action per agent. The frozen decisions are
reused throughout that timestep. Membership changes appear at the next step.

This module expects a fork of LLMAgent whose apply_plan/aapply_plan dispatches
ArchetypePlan to execute_action/aexecute_action (see the companion patch).
"""

from __future__ import annotations

import asyncio
import json
import re
import threading
from collections import Counter
from collections.abc import Callable, Hashable
from dataclasses import dataclass, field
from types import SimpleNamespace
from typing import Any

from mesa_llm.actions.action_manager import ActionChoice
from mesa_llm.reasoning.reasoning import (
    _UNSET,
    Observation,
    Plan,
    Reasoning,
)

# Protect lazy model-level manager creation across worker threads.
_MANAGER_CREATION_LOCK = threading.Lock()


@dataclass
class ArchetypePlan(Plan):
    action: ActionChoice | None = None
    probabilities: dict[str, float] = field(default_factory=dict)
    archetype_key: Hashable | None = None
    _applied: bool = False


@dataclass
class _Group:
    identity: tuple
    key: Hashable
    context: str
    names: tuple[str, ...]
    representative: Any
    members: list[tuple[Any, Observation]] = field(default_factory=list)
    probabilities: dict[str, float] = field(default_factory=dict)
    invalid_responses: int = 0


def parse_action(response: Any, names: tuple[str, ...]) -> str | None:
    """Accept an unambiguous action reference; never guess between two actions."""
    try:
        raw = response.choices[0].message.content
    except (AttributeError, IndexError, TypeError):
        return None
    if not isinstance(raw, str) or not raw.strip():
        return None
    text = re.sub(r"<think\b[^>]*>.*?</think\s*>", "", raw, flags=re.I | re.S).strip()
    # Exact raw name, optionally wrapped in punctuation / markdown quotes.
    bare = text.strip("`\"' .!\n\t\r").casefold()
    exact = [name for name in names if name.casefold() == bare]
    if len(exact) == 1:
        return exact[0]
    # JSON response with an action field.
    try:
        payload = json.loads(text)
    except (TypeError, ValueError):
        payload = None
    if isinstance(payload, dict) and isinstance(payload.get("action"), str):
        action = payload["action"].strip()
        for name in names:
            if name.casefold() == action.casefold():
                return name
        return None
    # A sentence such as "I'll choose to `contact_partner`." is okay only if
    # it mentions exactly one *distinct* valid action identifier.
    found = [
        name
        for name in names
        if re.search(rf"(?<![\w]){re.escape(name)}(?![\w])", text, flags=re.I)
    ]
    return found[0] if len(found) == 1 else None


class ArchetypeManager:
    """One estimator per model and configured ArchetypeReasoning subclass."""

    def __init__(self, n: int, display: str, max_concurrency: int, max_retries: int):
        self.n = n
        self.display = display
        self.max_concurrency = max_concurrency
        self.max_retries = max_retries
        self._prepared_step: int | None = None
        self._plans: dict[Any, ArchetypePlan] = {}
        self._groups: dict[tuple, _Group] = {}
        self._agent_group: dict[Any, tuple] = {}
        self._previous_membership: dict[Any, tuple] = {}
        self._noted: set[Any] = set()
        self.llm_calls = 0  # actual requests attempted (includes retries)
        self.invalid_responses = 0
        self._sync_lock = threading.RLock()
        self._lock: asyncio.Lock | None = None
        self._lock_loop: asyncio.AbstractEventLoop | None = None
        self._mode: str | None = None  # reject mixed sync/async use in same step

    @property
    def lock(self) -> asyncio.Lock:
        """Return a lock scoped to the current event loop."""
        loop = asyncio.get_running_loop()

        if self._lock_loop is not loop:
            if self._lock is not None and self._lock.locked():
                raise RuntimeError(
                    "Archetype preparation is active in another event loop"
                )

            self._lock = asyncio.Lock()
            self._lock_loop = loop

        return self._lock

    @property
    def step(self):
        return self._prepared_step

    def _stage(self, agents: list) -> dict[tuple, _Group]:
        """Collect all frozen observations before any LLM call or action."""
        groups: dict[tuple, _Group] = {}
        for agent in agents:
            obs = agent.generate_obs()
            key, context, names = agent.reasoning._inputs(obs, None)
            model_name = getattr(
                agent.llm, "active_model", getattr(agent.llm, "llm_model", "")
            )
            system_prompt = str(getattr(agent, "system_prompt", None) or "")
            # Key is hashable; system prompt and action set keep incompatible
            # agents from accidentally sharing a probability distribution.
            identity = (
                type(agent),
                key,
                context,
                names,
                str(model_name),
                system_prompt,
            )
            if identity not in groups:
                groups[identity] = _Group(identity, key, context, names, agent)
            groups[identity].members.append((agent, obs))
        return groups

    @staticmethod
    def _prompt(group: _Group) -> str:
        choices = ", ".join(group.names)
        return (
            f"{group.context}\n\nChoose exactly one action from: {choices}.\n"
            "Reply with the exact action name only; no explanation, quotes or markdown."
        )

    def _estimate_sync(self, group: _Group) -> None:
        answers: list[str] = []
        for _ in range(self.n):
            for attempt in range(self.max_retries + 1):
                self.llm_calls += 1
                response = group.representative.llm.generate(
                    prompt=self._prompt(group),
                    tool_schema=None,
                    tool_choice="none",
                    system_prompt=group.representative.system_prompt,
                    suppress_thinking=True,
                )
                action = parse_action(response, group.names)
                if action is not None:
                    answers.append(action)
                    break
                self.invalid_responses += 1
                group.invalid_responses += 1
            else:
                raise ValueError(
                    f"Invalid LLM action after {self.max_retries + 1} attempt(s) "
                    f"for archetype {group.key!r}; choose one of {group.names}"
                )
        counts = Counter(answers)
        group.probabilities = {name: counts[name] / self.n for name in group.names}

    async def _estimate_async(self, groups: dict[tuple, _Group]) -> None:
        semaphore = asyncio.Semaphore(self.max_concurrency)

        async def one(group: _Group) -> str:
            async with semaphore:
                for _ in range(self.max_retries + 1):
                    self.llm_calls += 1
                    response = await group.representative.llm.agenerate(
                        prompt=self._prompt(group),
                        tool_schema=None,
                        tool_choice="none",
                        system_prompt=group.representative.system_prompt,
                        suppress_thinking=True,
                    )
                    answer = parse_action(response, group.names)
                    if answer is not None:
                        return answer
                    self.invalid_responses += 1
                    group.invalid_responses += 1
                raise ValueError(f"Invalid LLM action for archetype {group.key!r}")

        ordered = list(groups.values())
        # Concurrency is bounded across all groups and their n samples.
        tasks = [one(group) for group in ordered for _ in range(self.n)]
        results = await asyncio.gather(*tasks)
        for index, group in enumerate(ordered):
            answers = results[index * self.n : (index + 1) * self.n]
            counts = Counter(answers)
            group.probabilities = {name: counts[name] / self.n for name in group.names}

    def _publish(self, groups: dict[tuple, _Group], step: int, mode: str) -> None:
        """Validate and sample all plans before committing a new timestep."""
        plans: dict[Any, ArchetypePlan] = {}
        memberships: dict[Any, tuple] = {}
        for identity, group in groups.items():
            for agent, obs in group.members:
                plans[agent] = agent.reasoning._sample(
                    obs, group.key, group.probabilities, 1
                )
                memberships[agent] = identity
        previous = self._previous_membership
        changed = sum(
            1
            for a, group_id in memberships.items()
            if a in previous and previous[a] != group_id
        )
        # Publish all new fields atomically with respect to normal execution.
        self._plans = plans
        self._groups = groups
        self._agent_group = memberships
        self._previous_membership = memberships.copy()
        self._noted = set()
        self._prepared_step = step
        self._mode = mode
        if self.display != "off":
            try:
                self._show_step_summary(step, changed)
            except Exception:  # rendering must not interrupt simulation
                pass

    def prepare_step(self, agents) -> None:
        # This method can also be called directly, outside plan().
        with self._sync_lock:
            agents = list(agents)
            if not agents:
                raise ValueError("No agents provided for archetype preparation")
            step = agents[0].model.steps
            if self._prepared_step == step:
                if self._mode != "sync":
                    raise RuntimeError(
                        "Cannot mix sync plan and async aplan in one timestep"
                    )
                return
            groups = self._stage(agents)
            for group in groups.values():
                self._estimate_sync(group)
            self._publish(groups, step, "sync")

    async def aprepare_step(self, agents) -> None:
        agents = list(agents)
        if not agents:
            raise ValueError("No agents provided for archetype preparation")
        step = agents[0].model.steps
        if self._prepared_step == step:
            return
        groups = self._stage(agents)
        await self._estimate_async(groups)
        self._publish(groups, step, "async")

    def _show_step_summary(self, step: int, changed: int) -> None:
        from rich.console import Console, Group
        from rich.panel import Panel
        from rich.table import Table

        table = Table(show_header=True, header_style="bold cyan", box=None)
        table.add_column("Archetype")
        table.add_column("Agents", justify="right")
        table.add_column("Action probabilities")
        for group in self._groups.values():
            distribution = ", ".join(
                f"{name}: {p:.0%}" for name, p in group.probabilities.items()
            )
            table.add_row(
                f"{group.identity[0].__name__} / {group.key!r}",
                str(len(group.members)),
                distribution,
            )
        footer = (
            f"Agents: {len(self._plans)} | Decision groups: {len(self._groups)} "
            f"| Samples/group: {self.n} | LLM calls (total): {self.llm_calls} "
            f"| Invalid responses (total): {self.invalid_responses} "
            f"| Changed groups: {changed}"
        )
        Console().print(
            Panel(
                Group(table, footer),
                title=f"Step {step} | Archetype Reasoning",
                title_align="left",
                border_style="magenta",
            )
        )

    def note_plan(self, agent, plan: ArchetypePlan) -> None:
        if self.display != "detailed" or agent in self._noted:
            return
        self._noted.add(agent)
        memory = getattr(agent, "memory", None)
        if memory is None:
            return
        identity = self._agent_group[agent]
        group = self._groups[identity]
        memory.add_to_memory(
            type="archetype",
            content={
                "total_archetypes": len(self._groups),
                "total_agents": len(self._plans),
                "group": str(plan.archetype_key),
                "group_size": len(group.members),
                "selection": "independent sample of shared distribution",
                "probabilities": {
                    name: f"{p:.1%}" for name, p in plan.probabilities.items()
                },
                "sampled_action": plan.action.name if plan.action else None,
            },
        )

    def get_plan(self, agent) -> ArchetypePlan:
        with self._sync_lock:
            if self._prepared_step != agent.model.steps or agent not in self._plans:
                raise RuntimeError(
                    "No frozen archetype plan for this agent and timestep"
                )
            plan = self._plans[agent]
            self.note_plan(agent, plan)
            return plan

    def finish_step(self):
        """Optional explicit cleanup; automatic rollover also works."""
        with self._sync_lock:
            self._prepared_step = None
            self._plans = {}
            self._groups = {}
            self._agent_group = {}
            self._noted = set()
            self._mode = None


class ArchetypeReasoning(Reasoning):
    """A per-agent adapter with model-scoped, per-step shared LLM estimates."""

    _n = 3
    _key_fn: Callable | None = None
    _prompt_fn: Callable | None = None
    _display = "summary"
    _max_concurrency = 8
    _max_retries = 1

    @classmethod
    def configure(
        cls,
        *,
        n: int = 3,
        key_fn: Callable,
        prompt_fn: Callable | None = None,
        display: str = "summary",
        max_concurrency: int = 8,
        max_retries: int = 1,
    ):
        if type(n) is not int or n < 1:
            raise ValueError("n must be a positive integer")
        if type(max_concurrency) is not int or max_concurrency < 1:
            raise ValueError("max_concurrency must be a positive integer")
        if type(max_retries) is not int or max_retries < 0:
            raise ValueError("max_retries must be a nonnegative integer")
        if not callable(key_fn) or (prompt_fn is not None and not callable(prompt_fn)):
            raise TypeError("key_fn and prompt_fn must be callable")
        if display not in ("off", "summary", "detailed"):
            raise ValueError("display must be 'off', 'summary' or 'detailed'")
        return type(
            f"Configured{cls.__name__}",
            (cls,),
            {
                "_n": n,
                "_key_fn": staticmethod(key_fn),
                "_prompt_fn": staticmethod(prompt_fn) if prompt_fn else None,
                "_display": display,
                "_max_concurrency": max_concurrency,
                "_max_retries": max_retries,
            },
        )

    @property
    def manager(self) -> ArchetypeManager:
        model = self.agent.model
        cls = type(self)
        with _MANAGER_CREATION_LOCK:
            managers = getattr(model, "_mesa_llm_archetype_managers", None)
            if managers is None:
                managers = {}
                model._mesa_llm_archetype_managers = managers
            if cls not in managers:
                managers[cls] = ArchetypeManager(
                    self._n, self._display, self._max_concurrency, self._max_retries
                )
            return managers[cls]

    def _inputs(self, obs: Observation, prompt: str | None):
        if self._key_fn is None:
            raise ValueError("Pass ArchetypeReasoning.configure(key_fn=..., n=...)")
        key = self._key_fn(self.agent, obs)
        try:
            hash(key)
        except TypeError as exc:
            raise ValueError(
                "key_fn must return a hashable discrete archetype key"
            ) from exc
        available = self.agent._action_manager.available_actions(agent=self.agent)
        names = tuple(sorted(available))
        if not names:
            raise ValueError("ArchetypeReasoning requires registered actions")
        for name in names:
            try:
                self.agent._action_manager.validate(
                    self.agent, ActionChoice(name=name, arguments={})
                )
            except (ValueError, TypeError) as exc:
                raise ValueError(f"Action {name!r} must accept no arguments") from exc
        context = self._prompt_fn(key) if self._prompt_fn else f"Archetype: {key!r}."
        if not isinstance(context, str) or not context.strip():
            raise ValueError("prompt_fn must return non-empty text")
        decision = prompt if prompt is not None else self.agent.step_prompt
        if decision:
            context += f"\nDecision: {decision}"
        return key, context, names

    def _sample(self, obs, key, probabilities, ttl):
        rng = self.agent.model.random
        threshold = rng.random()
        cumulative = 0.0
        action_name = list(probabilities)[-1]
        for candidate, probability in probabilities.items():
            cumulative += probability
            if threshold < cumulative:
                action_name = candidate
                break
        choice = self.agent._action_manager.validate(
            self.agent, ActionChoice(name=action_name, arguments={})
        )
        return ArchetypePlan(
            step=obs.step,
            llm_plan=SimpleNamespace(
                content=f"Archetype action: {action_name}", tool_calls=None
            ),
            ttl=ttl,
            action=choice,
            probabilities=dict(probabilities),
            archetype_key=key,
        )

    @staticmethod
    def _check(prompt, obs, ttl, tools, tool_calls, selected_tools):
        if tools is not _UNSET or selected_tools is not _UNSET:
            raise ValueError("ArchetypeReasoning does not support tool selection")
        if tool_calls not in ("auto", None):
            raise ValueError("ArchetypeReasoning does not generate tool calls")
        if prompt is not None or obs is not None or ttl != 1:
            raise ValueError(
                "Staged archetype planning uses frozen inputs; no overrides, ttl=1"
            )

    def _peers(self):
        manager, cls = self.manager, type(self)
        return [
            a
            for a in list(self.agent.model.agents)
            if isinstance(getattr(a, "reasoning", None), cls)
            and a.reasoning.manager is manager
        ]

    def plan(
        self,
        prompt=None,
        obs=None,
        ttl=1,
        tools=_UNSET,
        tool_calls="auto",
        selected_tools=_UNSET,
    ):
        self._check(prompt, obs, ttl, tools, tool_calls, selected_tools)
        manager = self.manager
        # The step check, snapshot, LLM calls, publication and plan read
        # must be one critical section under multithreaded stepping.
        with manager._sync_lock:
            if manager._prepared_step != self.agent.model.steps:
                manager.prepare_step(self._peers())
            elif manager._mode != "sync":
                raise RuntimeError(
                    "Cannot mix sync plan and async aplan in one timestep"
                )
            return manager.get_plan(self.agent)

    async def aplan(
        self,
        prompt=None,
        obs=None,
        ttl=1,
        tools=_UNSET,
        tool_calls="auto",
        selected_tools=_UNSET,
    ):
        self._check(prompt, obs, ttl, tools, tool_calls, selected_tools)
        manager = self.manager
        async with manager.lock:
            if manager._prepared_step != self.agent.model.steps:
                await manager.aprepare_step(self._peers())
            elif manager._mode != "async":
                raise RuntimeError(
                    "Cannot mix sync plan and async aplan in one timestep"
                )
            return manager.get_plan(self.agent)

    def act(self, **kwargs):
        """Uses the fork's ArchetypePlan-aware LLMAgent.apply_plan."""
        return self.agent.apply_plan(self.plan(**kwargs))

    async def aact(self, **kwargs):
        return await self.agent.aapply_plan(await self.aplan(**kwargs))
