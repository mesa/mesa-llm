"""Shared parameter validation and synthetic public prehistory, without LLMs."""

from collections.abc import Sequence

import numpy as np


def forecast_context_text(forecast: int | float) -> str:
    """Keep ordinary prompt formatting without changing a large integer's value."""
    if type(forecast) is int and abs(forecast) <= 2**53:
        return str(float(forecast))
    return str(forecast)


def positive_integer(name: str, value: int) -> None:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"{name} must be a positive integer")


def validate_seed(name: str, value: int) -> None:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{name} must be a nonnegative integer")
    if name == "numpy_seed" and value >= 2**32:
        raise ValueError("numpy_seed must be less than 2**32")


def validate_configuration(population_size, crowding_threshold, memory_size):
    positive_integer("population_size", population_size)
    positive_integer("memory_size", memory_size)
    if crowding_threshold is None:
        crowding_threshold = 3 * population_size // 5
    if (
        isinstance(crowding_threshold, bool)
        or not isinstance(crowding_threshold, int)
        or not 0 <= crowding_threshold <= population_size
    ):
        raise ValueError(
            "crowding_threshold must be an integer in [0, population_size]"
        )
    return crowding_threshold


def validate_history(history, population_size, memory_size):
    if (
        isinstance(history, str | bytes)
        or not isinstance(history, Sequence)
        or len(history) != 2 * memory_size
    ):
        raise ValueError(
            "initial_history must contain exactly 2 * memory_size integers"
        )
    if any(
        isinstance(value, bool)
        or not isinstance(value, int)
        or not 0 <= value <= population_size
        for value in history
    ):
        raise ValueError(
            "initial_history entries must be integers in [0, population_size]"
        )
    return tuple(history)


def synthetic_history(population_size, memory_size, numpy_seed):
    """Use Mesa's legacy integer sampling, independently of provider setup."""
    positive_integer("population_size", population_size)
    positive_integer("memory_size", memory_size)
    validate_seed("numpy_seed", numpy_seed)
    return tuple(
        np.random.RandomState(numpy_seed)
        .randint(0, population_size, size=2 * memory_size)
        .tolist()
    )
