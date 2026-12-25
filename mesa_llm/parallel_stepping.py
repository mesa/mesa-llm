"""
Automatic parallel stepping for Mesa-LLM simulations.
"""

from __future__ import annotations

import asyncio
import concurrent.futures
import contextlib
import logging
from typing import TYPE_CHECKING

from mesa.agent import Agent, AgentSet

if TYPE_CHECKING:
    from .llm_agent import LLMAgent

logger = logging.getLogger(__name__)

# Global variable to control parallel stepping mode
_PARALLEL_STEPPING_MODE = "asyncio"  # or "threading"


def _record_agent_error(agent: Agent | LLMAgent, exc: BaseException) -> None:
    """Log an isolated agent execution failure with agent identity and traceback."""
    agent_id = getattr(agent, "unique_id", agent)
    logger.error(
        "Agent %s failed during parallel execution: %s",
        agent_id,
        exc,
        exc_info=(type(exc), exc, exc.__traceback__),
    )


async def step_agents_parallel(
    agents: list[Agent | LLMAgent],
    *,
    raise_on_error: bool = False,
) -> list[tuple[Agent | LLMAgent, BaseException]]:
    """Step all agents in parallel using async/await.

    By default, failures in individual agents are isolated, logged, and returned
    as ``(agent, exception)`` pairs so remaining agents still complete. Pass
    ``raise_on_error=True`` to re-raise the first failure after all tasks settle.
    """
    tasks = []
    stepped_agents: list[Agent | LLMAgent] = []
    for agent in agents:
        if hasattr(agent, "astep"):
            tasks.append(agent.astep())
            stepped_agents.append(agent)
        elif hasattr(agent, "step"):
            tasks.append(_sync_step(agent))
            stepped_agents.append(agent)

    if not tasks:
        return []

    results = await asyncio.gather(*tasks, return_exceptions=True)
    failures: list[tuple[Agent | LLMAgent, BaseException]] = []
    for agent, result in zip(stepped_agents, results):
        if isinstance(result, asyncio.CancelledError):
            raise result
        if isinstance(result, BaseException):
            _record_agent_error(agent, result)
            failures.append((agent, result))

    if raise_on_error and failures:
        raise failures[0][1]
    return failures


async def _sync_step(agent: Agent) -> None:
    """Run synchronous step in async context."""
    agent.step()


def step_agents_multithreaded(
    agents: list[Agent | LLMAgent],
    *,
    raise_on_error: bool = False,
) -> list[tuple[Agent | LLMAgent, BaseException]]:
    """Step all agents in parallel using threads.

    By default, failures in individual agents are isolated, logged, and returned
    as ``(agent, exception)`` pairs so remaining agents still complete. Pass
    ``raise_on_error=True`` to re-raise the first failure after all futures settle.
    """
    failures: list[tuple[Agent | LLMAgent, BaseException]] = []
    with concurrent.futures.ThreadPoolExecutor() as executor:
        futures: list[tuple[Agent | LLMAgent, concurrent.futures.Future]] = []
        for agent in agents:
            if hasattr(agent, "astep"):
                # run async steps in the event loop in a thread
                futures.append(
                    (
                        agent,
                        executor.submit(lambda agent=agent: asyncio.run(agent.astep())),
                    )
                )
            elif hasattr(agent, "step"):
                futures.append((agent, executor.submit(agent.step)))

        for agent, future in futures:
            try:
                future.result()
            except Exception as exc:
                _record_agent_error(agent, exc)
                failures.append((agent, exc))

    if raise_on_error and failures:
        raise failures[0][1]
    return failures


def step_agents_parallel_sync(
    agents: list[Agent | LLMAgent],
    *,
    raise_on_error: bool = False,
) -> list[tuple[Agent | LLMAgent, BaseException]]:
    """Synchronous wrapper for parallel stepping using the global mode."""
    if _PARALLEL_STEPPING_MODE == "asyncio":
        try:
            asyncio.get_running_loop()
        except RuntimeError:
            has_running_loop = False
        else:
            has_running_loop = True

        if not has_running_loop:
            # No event loop - create one
            return asyncio.run(
                step_agents_parallel(agents, raise_on_error=raise_on_error)
            )
        # If in event loop, use thread
        with concurrent.futures.ThreadPoolExecutor() as executor:
            future = executor.submit(
                lambda: asyncio.run(
                    step_agents_parallel(agents, raise_on_error=raise_on_error)
                )
            )
            return future.result()
    elif _PARALLEL_STEPPING_MODE == "threading":
        return step_agents_multithreaded(agents, raise_on_error=raise_on_error)
    else:
        raise ValueError(f"Unknown parallel stepping mode: {_PARALLEL_STEPPING_MODE}")


# Patch Mesa's shuffle_do for automatic parallel detection
_original_shuffle_do = AgentSet.shuffle_do
_original_do_async = getattr(AgentSet, "do_async", None)
_original_do_async_exists = hasattr(AgentSet, "do_async")


def _enhanced_shuffle_do(self, method: str, *args, **kwargs):
    """Enhanced shuffle_do with automatic parallel stepping."""
    if method == "step" and self:
        agent = next(iter(self))
        if hasattr(agent, "model") and getattr(agent.model, "parallel_stepping", False):
            step_agents_parallel_sync(list(self))
            return
    _original_shuffle_do(self, method, *args, **kwargs)


def enable_automatic_parallel_stepping(mode: str = "asyncio"):
    """Enable automatic parallel stepping with selectable mode ('asyncio' or 'threading')."""
    global _PARALLEL_STEPPING_MODE  # noqa: PLW0603
    if mode not in ("asyncio", "threading"):
        raise ValueError("mode must be either 'asyncio' or 'threading'")
    _PARALLEL_STEPPING_MODE = mode
    AgentSet.shuffle_do = _enhanced_shuffle_do
    AgentSet.do_async = _agentset_do_async


def disable_automatic_parallel_stepping():
    """Restore original shuffle_do behavior."""
    AgentSet.shuffle_do = _original_shuffle_do
    if _original_do_async_exists:
        AgentSet.do_async = _original_do_async
    else:
        with contextlib.suppress(AttributeError):
            delattr(AgentSet, "do_async")


# --- Monkey-patch AgentSet with do_async for async parallel method calls ---


def _agentset_do_async(
    self, method: str, *args, raise_on_error: bool = False, **kwargs
):
    """
    Call the given async method on all agents in the set in parallel.
    Usage: await agents.do_async("async_function")
    """
    logger.info("Running async method '%s' on %d agents", method, len(self))

    async def _run():
        tasks = []
        called_agents = []
        for agent in self:
            fn = getattr(agent, method, None)
            if fn is not None and asyncio.iscoroutinefunction(fn):
                tasks.append(fn(*args, **kwargs))
                called_agents.append(agent)
            else:
                raise AttributeError(
                    f"Agent {agent} does not have async method '{method}'"
                )
        if raise_on_error:
            return await asyncio.gather(*tasks)

        results = await asyncio.gather(*tasks, return_exceptions=True)
        for agent, result in zip(called_agents, results):
            if isinstance(result, asyncio.CancelledError):
                raise result
            if isinstance(result, BaseException):
                _record_agent_error(agent, result)
        return results

    return _run()
