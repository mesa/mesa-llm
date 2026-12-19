"""Editable Solara sidebar; importing this module does not construct a model."""

import threading
import time

import solara
from matplotlib.figure import Figure
from mesa.visualization.utils import force_update, update_counter
from solara.alias import rv

from examples.el_farol.model import ElFarolModel

model_params = {
    "population_size": 50,
    "crowding_threshold": 30,
    "memory_size": 10,
    "personal_memory_size": 10,
    "use_personal_memory": True,
    "numpy_seed": 42,
    "mesa_seed": 42,
    "llm_model": "ollama_chat/llama3.2:3b",
    "api_base": None,
}
PARAMETER_FIELDS = (
    ("population_size", "Population"),
    ("crowding_threshold", "Crowding threshold"),
    ("memory_size", "History memory m (public buffer = 2m)"),
    ("personal_memory_size", "Personal memory (completed rounds)"),
    ("numpy_seed", "NumPy history seed"),
    ("mesa_seed", "Mesa seed"),
)


def create_model(**params):
    """UI factory seam; fixtures can substitute a guarded constructor."""
    return ElFarolModel(**params)


def draft_parameters(parameters):
    draft = {key: str(parameters[key]) for key, _ in PARAMETER_FIELDS}
    draft["use_personal_memory"] = parameters["use_personal_memory"]
    return draft


def parse_parameters(draft, base):
    """Parse a staged draft without mutating the active run."""
    parameters = dict(base)
    for key, label in PARAMETER_FIELDS:
        value = draft[key]
        try:
            if isinstance(value, bool | float):
                raise ValueError("Expected an integer")
            parameters[key] = int(value)
        except (ValueError, TypeError) as error:
            raise ValueError(f"{label} must be a valid integer.") from error
    parameters["use_personal_memory"] = draft["use_personal_memory"]
    return parameters


@solara.component
def AttendanceChart(model: ElFarolModel):
    """Render prehistory and completed attendance, including before round one."""
    update_counter.get()
    figure = Figure(figsize=(8, 4))
    axes = figure.subplots()
    synthetic = [item for item in model.attendance_series if item.synthetic]
    completed = [item for item in model.attendance_series if not item.synthetic]
    axes.plot(
        [item.round for item in synthetic],
        [item.attendance for item in synthetic],
        "o--",
        color="gray",
        label="Synthetic prehistory",
    )
    if completed:
        axes.plot(
            [item.round for item in completed],
            [item.attendance for item in completed],
            "o-",
            color="teal",
            label="Completed attendance",
        )
    axes.axhline(
        model.crowding_threshold,
        color="darkorange",
        linestyle=":",
        label=f"Crowding threshold C={model.crowding_threshold}",
    )
    axes.axvline(0.5, color="lightgray", linewidth=1)
    axes.set(xlabel="Round (indices <= 0 are synthetic)", ylabel="Attendance")
    axes.set_ylim(-0.5, model.population_size + 0.5)
    axes.legend()
    figure.tight_layout()
    solara.FigureMatplotlib(figure, format="png", bbox_inches="tight")


@solara.component
def RoundStatus(model: ElFarolModel):
    update_counter.get()
    attendance = (
        "No completed rounds"
        if model.last_attendance is None
        else str(model.last_attendance)
    )
    solara.Markdown(
        f"**Completed rounds:** {model.completed_rounds}  \n"
        f"**Attendance:** {attendance}  \n"
        f"**Crowding threshold:** {model.crowding_threshold} "
        "(equality is uncrowded)"
    )
    if model.failure is not None:
        solara.Error(
            f"{model.failure} The run is stopped. Reset starts a fresh instance."
        )


@solara.component
def Page(model_factory=None, initial_parameters=None, step_callback=None):
    factory = model_factory or create_model
    initial = {**model_params, **(initial_parameters or {})}
    initial_model = solara.use_memo(lambda: factory(**initial), [])
    model = solara.use_reactive(initial_model)
    draft = solara.use_reactive(draft_parameters(initial))
    applied = solara.use_reactive(draft_parameters(initial))
    playing = solara.use_reactive(False)
    generation = solara.use_reactive(0)
    busy = solara.use_reactive(False)
    error = solara.use_reactive(None)
    show_initialization = solara.use_reactive(False)
    lock = solara.use_memo(threading.Lock, [])
    lifetime = solara.use_memo(lambda: {"active": True}, [])

    def mount():
        lifetime["active"] = True
        return lambda: lifetime.update(active=False)

    solara.use_effect(mount, [])

    def edit(key, value):
        draft.set({**draft.value, key: value})

    def reset():
        if playing.value or busy.value or not lock.acquire(blocking=False):
            return
        try:
            parameters = parse_parameters(draft.value, initial)
            replacement = factory(**parameters)
            generation.set(generation.value + 1)
            model.set(replacement)
            applied.set(dict(draft.value))
            error.set(None)
            force_update()
        except Exception as failure:
            error.set(str(failure))
        finally:
            lock.release()

    def advance(run_generation=None):
        if not lifetime["active"] or busy.value or not lock.acquire(blocking=False):
            return
        try:
            if run_generation is None and playing.value:
                return
            if run_generation is not None and (
                not playing.value or generation.value != run_generation
            ):
                return
            busy.set(True)
            if model.value.running:
                model.value.step()
                if step_callback is not None:
                    step_callback(model.value)
            if not model.value.running:
                playing.set(False)
        except Exception as failure:
            playing.set(False)
            model.value.running = False
            error.set(str(failure))
        finally:
            busy.set(False)
            lock.release()
            force_update()

    current_generation = generation.value

    def toggle_play():
        generation.set(generation.value + 1)
        playing.set(not playing.value)

    def play():
        while (
            lifetime["active"]
            and playing.value
            and model.value.running
            and generation.value == current_generation
        ):
            advance(run_generation=current_generation)
            time.sleep(0.1)

    solara.lab.use_task(
        play, dependencies=[playing.value, current_generation], prefer_threaded=True
    )
    with solara.Sidebar(), solara.Column(gap="10px"):
        with solara.Row(gap="4px"):
            solara.Button("Reset", on_click=reset, disabled=playing.value or busy.value)
            solara.Button(
                "Pause" if playing.value else "Run",
                on_click=toggle_play,
                disabled=not model.value.running or (busy.value and not playing.value),
            )
            solara.Button(
                "Step",
                on_click=advance,
                disabled=playing.value or busy.value or not model.value.running,
            )
        for key, label in PARAMETER_FIELDS:
            rv.TextField(
                label=label,
                type="number",
                v_model=draft.value[key],
                on_v_model=lambda value, key=key: edit(key, value),
                dense=True,
                hide_details="auto",
            )
        solara.Checkbox(
            label="Use personal memory",
            value=draft.value["use_personal_memory"],
            on_value=lambda value: edit("use_personal_memory", value),
        )
        if draft.value != applied.value:
            solara.Text("Reset to apply changes.")
    with solara.Column():
        solara.Markdown("## LLM El Farol")
        if error.value:
            solara.Error(error.value)
        if busy.value:
            solara.Info("Round in progress.")
        RoundStatus(model.value)
        AttendanceChart(model.value)
        solara.Checkbox(label="Show initialization", value=show_initialization)
        if show_initialization.value:
            solara.Markdown(
                f"N={model.value.population_size}, C={model.value.crowding_threshold}, "
                f"m={model.value.memory_size}; public buffer={model.value.public_history_size}, "
                f"personal memory={model.value.personal_memory_size} completed rounds.  \n"
                f"Use personal memory={model.value.use_personal_memory}.  \n"
                f"NumPy seed={model.value.numpy_seed}, Mesa seed={model.value.mesa_seed}.  \n"
                f"Synthetic prehistory: {list(model.value.initial_history)}"
            )


page = Page()
