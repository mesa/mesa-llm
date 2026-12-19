"""The two nonspatial, argument-free El Farol commitments."""

from typing import TYPE_CHECKING

from mesa_llm.actions import ActionManager, action

if TYPE_CHECKING:
    from examples.el_farol.agents import ElFarolAgent


_actions = ActionManager()


@action(action_manager=_actions)
def attend(agent: "ElFarolAgent") -> dict:
    """Commit to attending; the model publishes attendance after all commitments."""
    return agent.model.commit(agent, "attend")


@action(action_manager=_actions)
def stay_away(agent: "ElFarolAgent") -> dict:
    """Commit to staying away; receive feedback after all commitments."""
    return agent.model.commit(agent, "stay_away")
