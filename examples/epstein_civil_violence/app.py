"""Editable Solara sidebar and shared spatial/count displays."""

import threading
import time

import solara
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator
from mesa.visualization import draw_space
from mesa.visualization.components import AgentPortrayalStyle
from mesa.visualization.utils import force_update, update_counter
from solara.alias import rv

if __package__:
    from .agents import Cop
    from .model import EpsteinModel
    from .presentation import STYLES
    from .visualization import plot_citizen_counts
else:
    from agents import Cop
    from model import EpsteinModel
    from presentation import STYLES
    from visualization import plot_citizen_counts

model_params = {
    "initial_citizens": 34,
    "initial_cops": 4,
    "width": 8,
    "height": 6,
    "llm_model": "ollama_chat/llama3.2:3b",
    "api_base": None,
    "vision": 1,
    "seed": 42,
    "regime_legitimacy": 0.8,
    "threshold": 0.1,
    "arrest_prob_constant": 2.3,
    "max_jail_term": 1000,
    "movement": True,
}
PARAMETER_FIELDS = (
    ("initial_citizens", "Citizens", int),
    ("initial_cops", "Cops", int),
    ("width", "Grid width", int),
    ("height", "Grid height", int),
    ("vision", "Vision", int),
    ("seed", "Random seed", int),
    ("regime_legitimacy", "Legitimacy", float),
    ("threshold", "Activation threshold", float),
    ("arrest_prob_constant", "Arrest-probability constant", float),
    ("max_jail_term", "Maximum jail term", int),
)


def draft_parameters(parameters):
    return {key: str(parameters[key]) for key, _, _ in PARAMETER_FIELDS}


def parse_parameters(draft, base):
    """Parse the displayed draft without changing the running model."""
    parameters = dict(base)
    for key, label, convert in PARAMETER_FIELDS:
        try:
            parameters[key] = convert(draft[key])
        except (ValueError, TypeError) as error:
            raise ValueError(f"{label} must be a valid {convert.__name__}.") from error
    return parameters


def citizen_cop_portrayal(agent):
    style = STYLES["cop" if isinstance(agent, Cop) else agent.state.name.lower()]
    return AgentPortrayalStyle(
        size=85,
        marker=style["marker"],
        color=style["color"] if style["marker"] == "x" else style["facecolor"],
        edgecolors=style["color"],
    )


def layout_plot(ax, model):
    """Give both panels the same frame and room for the spatial legend."""
    width, height = 5.2, 4.35
    left, right, bottom, top = 0.65, 0.15, 1.0, 0.15
    available_width = width - left - right
    available_height = height - bottom - top
    cell_size = min(
        available_width / model.grid.width, available_height / model.grid.height
    )
    frame_width = cell_size * model.grid.width
    frame_height = cell_size * model.grid.height
    ax.figure.set_size_inches(width, height)
    ax.figure.set_dpi(200)
    ax.figure.set_layout_engine("none")
    ax.set_position(
        (
            (left + (available_width - frame_width) / 2) / width,
            bottom / height,
            frame_width / width,
            frame_height / height,
        )
    )


def post_process(ax, model):
    """Use exact cell coordinates and graphical symbols from the common palette."""
    model.snapshot()  # Detect occupancy violations; never disguise them in a plot.
    layout_plot(ax, model)
    ax.set_aspect("equal")
    ax.set(xlabel="x", ylabel="y")
    ax.xaxis.label.set_size(12)
    ax.yaxis.label.set_size(12)
    ax.tick_params(labelsize=11)
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    ax.yaxis.set_major_locator(MaxNLocator(integer=True))
    for line in ax.lines:
        line.set(color="#dddddd", linewidth=0.6, linestyle="-")
    handles = [
        Line2D(
            [],
            [],
            label=label.title(),
            linestyle="none",
            marker=style["marker"],
            color=style["color"],
            markerfacecolor=style["facecolor"],
            markeredgecolor=style["color"],
            markersize=7,
        )
        for label, style in STYLES.items()
    ]
    ax.legend(
        handles=handles,
        loc="lower center",
        bbox_to_anchor=(
            ax.get_position().x0 + ax.get_position().width / 2,
            0.01,
        ),
        bbox_transform=ax.figure.transFigure,
        ncols=4,
        frameon=False,
        handletextpad=0.4,
        columnspacing=1,
        fontsize=11,
    )


@solara.component
def space_component(model):
    update_counter.get()
    figure = Figure()
    ax = figure.add_subplot()
    draw_space(
        model.grid,
        citizen_cop_portrayal,
        ax=ax,
        draw_grid=True,
    )
    post_process(ax, model)
    solara.FigureMatplotlib(
        figure, format="png", bbox_inches=figure.bbox_inches, dpi=300
    )


@solara.component
def chart_component(model):
    update_counter.get()
    data = model.datacollector.get_model_vars_dataframe()
    population = sum(model.snapshots[0]["counts"].values())
    ax = plot_citizen_counts(data, population)
    layout_plot(ax, model)
    solara.FigureMatplotlib(
        ax.figure, format="png", bbox_inches=ax.figure.bbox_inches, dpi=300
    )


@solara.component
def Page(
    model_factory=None, initial_parameters=None, step_callback=None, *, read_only=False
):
    """Run the model, or display an injected saved-state factory read-only."""
    if read_only and model_factory is None:
        raise ValueError("Read-only display requires a saved-state factory.")
    factory = model_factory or EpsteinModel
    initial = {**model_params, **(initial_parameters or {})}
    initial_model = solara.use_memo(lambda: factory(**initial), [])
    model = solara.use_reactive(initial_model)
    draft = solara.use_reactive(draft_parameters(initial))
    applied = solara.use_reactive(draft_parameters(initial))
    playing = solara.use_reactive(False)
    generation = solara.use_reactive(0)
    busy = solara.use_reactive(False)
    error = solara.use_reactive(None)
    # A persistent non-reentrant lock also covers reset and stale callbacks.
    lock = solara.use_memo(threading.Lock, [])
    lifetime = solara.use_memo(lambda: {"active": True}, [])

    def mount():
        lifetime["active"] = True
        return lambda: lifetime.update(active=False)

    solara.use_effect(mount, [])

    def edit(key, value):
        if read_only:
            return
        draft.set({**draft.value, key: value})

    def apply():
        if read_only or playing.value or busy.value or not lock.acquire(blocking=False):
            return
        shared_lock = model.value.execution_lock
        acquired = shared_lock.acquire(blocking=False)
        try:
            if not acquired:
                return
            parameters = parse_parameters(draft.value, initial)
            replacement = getattr(factory, "reset", factory)(**parameters)
            generation.set(generation.value + 1)
            model.set(replacement)
            applied.set(dict(draft.value))
            error.set(None)
            force_update()
        except Exception as failure:
            error.set(str(failure))
        finally:
            if acquired:
                shared_lock.release()
            lock.release()

    def advance(run_generation=None):
        if (
            read_only
            or not lifetime["active"]
            or busy.value
            or not lock.acquire(blocking=False)
        ):
            return
        shared_lock = model.value.execution_lock
        acquired = shared_lock.acquire(blocking=False)
        try:
            if not acquired:
                return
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
            if acquired:
                shared_lock.release()
            lock.release()
            force_update()

    current_generation = generation.value

    def toggle_play():
        if read_only:
            return
        generation.set(generation.value + 1)
        playing.set(not playing.value)

    def play():
        while (
            not read_only
            and lifetime["active"]
            and playing.value
            and model.value.running
            and generation.value == current_generation
        ):
            advance(run_generation=current_generation)
            time.sleep(0.1)

    solara.lab.use_task(
        play, dependencies=[playing.value, current_generation], prefer_threaded=True
    )
    solara.Style("""
        .cv-main.v-sheet {
            width: 100%; max-width: 1300px; min-width: 0;
            box-sizing: border-box; padding: 18px 22px;
            margin: 0 auto !important;
        }
        .cv-main .cv-card { width: 100%; min-width: 0; margin: 0 !important; }
        .cv-card img { display: block; max-width: 100%; height: auto; margin: 0 auto; }
        .cv-sidebar { padding: 12px 16px; }
        .cv-sidebar .v-text-field { margin-top: 4px; }
    """)
    with solara.Sidebar(), solara.Column(gap="10px", classes=["cv-sidebar"]):
        with solara.Row(gap="4px"):
            solara.Button(
                "Reset",
                on_click=apply,
                disabled=read_only or playing.value or busy.value,
            )
            solara.Button(
                "Pause" if playing.value else "Run",
                on_click=toggle_play,
                disabled=read_only or not model.value.running,
            )
            solara.Button(
                "Step",
                on_click=advance,
                disabled=read_only
                or playing.value
                or busy.value
                or not model.value.running,
            )
        for key, label, _ in PARAMETER_FIELDS:
            rv.TextField(
                label=label,
                type="number",
                v_model=draft.value[key],
                on_v_model=lambda value, key=key: edit(key, value),
                disabled=read_only,
                dense=True,
                hide_details="auto",
            )
        if draft.value != applied.value:
            solara.Text("Reset to apply changes.")
    with solara.Column(gap="12px", classes=["cv-main"]):
        with solara.Row(justify="space-between", style={"align-items": "center"}):
            solara.Markdown("## LLM Civil Violence")
            solara.Text(f"Step {model.value.completed_steps}")
        if error.value:
            solara.Error(error.value)
        if model.value.failure:
            solara.Error(
                f"{model.value.failure} Partial changes are shown; counts end at the "
                "last completed step. Reset starts a new run."
            )
        if busy.value:
            solara.Info("Step in progress.")
        with solara.ColumnsResponsive(12, medium=6):
            with solara.Card("Spatial state", classes=["cv-card"]):
                space_component(model.value)
            with solara.Card("Citizen counts", classes=["cv-card"]):
                chart_component(model.value)


page = Page()
