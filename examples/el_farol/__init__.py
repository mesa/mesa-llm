"""Standalone generative El Farol example with lazy model import."""

from importlib import import_module

__all__ = ["ElFarolModel"]


def __getattr__(name):
    if name == "ElFarolModel":
        return import_module("examples.el_farol.model").ElFarolModel
    raise AttributeError(name)
