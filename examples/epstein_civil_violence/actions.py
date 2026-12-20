"""Example-local actions with execution-time role and spatial validation."""

from typing import Literal

from mesa_llm.actions import action

if __package__:
    from .agents import (
        Citizen,
        CitizenState,
        Cop,
        neighborhood_cells,
        visible_neighbors,
    )
else:
    from agents import Citizen, CitizenState, Cop, neighborhood_cells, visible_neighbors


@action
def change_state(agent, state: Literal["QUIET", "ACTIVE"]) -> str:
    """Choose QUIET or ACTIVE, including the citizen's current state.

    Args:
        agent: The acting citizen, supplied automatically.
        state: QUIET or ACTIVE.

    Returns:
        Confirmation of the chosen state.
    """
    if not isinstance(agent, Citizen) or agent.jail_sentence_left > 0:
        raise ValueError("Only an eligible citizen can choose a state.")
    if state not in ("QUIET", "ACTIVE"):
        raise ValueError(f"Invalid state: {state}")
    agent.state = CitizenState[state]
    return f"Citizen {agent.unique_id} is {state}."


@action
def arrest_citizen(agent, citizen_id: int) -> str:
    """Arrest one currently visible ACTIVE citizen using its offered integer ID.

    Args:
        agent: The acting cop, supplied automatically.
        citizen_id: One eligible integer citizen ID from this role-phase offer.

    Returns:
        The target and its assigned integer sentence.
    """
    if not isinstance(agent, Cop) or type(citizen_id) is not int:
        raise ValueError("Arrest requires a cop and an integer citizen ID.")
    context = agent.current_phase_context
    if (
        context is None
        or context["phase"] != "role"
        or citizen_id not in context["eligible_ids"]
    ):
        raise ValueError("The citizen ID was not offered for this role phase.")
    citizen = next(
        (other for other in visible_neighbors(agent) if other.unique_id == citizen_id),
        None,
    )
    if (
        not isinstance(citizen, Citizen)
        or citizen.state is not CitizenState.ACTIVE
        or citizen.jail_sentence_left > 0
    ):
        raise ValueError(f"Citizen {citizen_id} is not an eligible visible target.")
    citizen.jail_sentence_left = agent.random.randint(0, agent.max_jail_term)
    citizen.state = CitizenState.ARRESTED
    return (
        f"Citizen {citizen_id} arrested for {citizen.jail_sentence_left} activations."
    )


@action
def move_to_candidate(agent, destination_id: str) -> str:
    """Choose one offered empty destination ID, or explicitly choose stay.

    Args:
        agent: The acting agent, supplied automatically.
        destination_id: An offered destination ID or the explicit string stay.

    Returns:
        The executed move or voluntary stay.
    """
    context = agent.current_phase_context
    if context is None or context["phase"] != "movement":
        raise ValueError("Movement requires a current movement-phase offer.")
    if not agent.model.movement or getattr(agent, "jail_sentence_left", 0) > 0:
        raise ValueError("This agent cannot move now.")
    if destination_id == "stay":
        return "voluntary_stay"
    candidates = context["candidates"]
    if destination_id not in candidates:
        raise ValueError(f"Destination {destination_id!r} was not offered.")
    position = candidates[destination_id]
    destination = next(
        (cell for cell in neighborhood_cells(agent) if cell.coordinate == position),
        None,
    )
    if destination is None or not destination.is_empty:
        raise ValueError("Destination must still be empty and inside current vision.")
    agent.move_to(destination)
    return f"moved_to {position}"
