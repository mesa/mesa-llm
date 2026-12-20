"""Provider-independent parameter checks and fixed-count placement."""

import math


def validate_parameters(
    *,
    initial_citizens,
    initial_cops,
    width,
    height,
    vision,
    seed,
    regime_legitimacy,
    threshold,
    arrest_prob_constant,
    initialization_mode="fixed",
    max_jail_term=1000,
    movement=True,
):
    """Validate before creating agents or contacting provider metadata."""
    if initialization_mode != "fixed":
        raise ValueError("Only fixed-count initialization is supported.")
    for name, value, minimum in (
        ("initial_citizens", initial_citizens, 0),
        ("initial_cops", initial_cops, 0),
        ("width", width, 1),
        ("height", height, 1),
        ("vision", vision, 1),
        ("max_jail_term", max_jail_term, 0),
    ):
        if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
            raise ValueError(f"{name} must be an integer at least {minimum}.")
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise TypeError("Initialization requires an integer seed.")
    if seed < 0:
        raise ValueError("Initialization requires a nonnegative seed.")
    if not isinstance(movement, bool):
        raise ValueError("movement must be a boolean.")
    for name, value in (
        ("regime_legitimacy", regime_legitimacy),
        ("threshold", threshold),
        ("arrest_prob_constant", arrest_prob_constant),
    ):
        if (
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(value)
        ):
            raise ValueError(f"{name} must be finite.")
    if not 0 <= regime_legitimacy <= 1:
        raise ValueError("regime_legitimacy must be between zero and one.")
    if arrest_prob_constant < 0:
        raise ValueError("arrest_prob_constant must be nonnegative.")
    if initial_citizens + initial_cops > width * height:
        raise ValueError("Fixed counts exceed the number of grid cells.")


def fixed_layout(random, *, width, height, initial_citizens, initial_cops):
    """Sample distinct cells and independently shuffle roles in construction order.

    Citizen constructors make their usual two U(0, 1) trait draws after this
    function. Both model adapters use the same layout and constructor order.
    """
    cells = random.sample(
        [(x, y) for x in range(width) for y in range(height)],
        initial_citizens + initial_cops,
    )
    roles = ["citizen"] * initial_citizens + ["cop"] * initial_cops
    random.shuffle(roles)
    return list(zip(roles, cells, strict=True))
