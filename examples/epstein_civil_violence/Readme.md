# LLM Civil Violence

Citizens and cops occupy distinct cells on a toroidal Von Neumann grid. Each
population step shuffles agents once, then completes one agent's role and
movement stages before activating the next. This example shares spatial,
initialization, risk-context, and detention mechanics with the pinned Mesa
Civil Violence implementation at revision
`d965d562f28d9b78f9124f3c3871b3cafbd02d55`. LLMs choose citizen state, arrest
target, and movement. Their movement policy also permits voluntary stay; the
classical policy selects an empty destination whenever one exists.

## Run

With this repository installed in the existing environment and Ollama already
serving `llama3.2:3b`, run from the repository root:

```sh
venv/bin/solara run examples/epstein_civil_violence/app.py
```

The example does not download models or start a provider. Its backend identity
is `ollama_chat/llama3.2:3b`; `api_base=None` uses the core's local default.
A seed fixes local random draws, not provider responses.

Ordinary defaults are 34 citizens, 4 cops, width 8, height 6, vision 1, seed 42,
legitimacy 0.8, activation threshold 0.1, arrest constant 2.3, maximum jail term
1000, and movement enabled. Counts are exact, with distinct starting cells.
Empty populations are supported. Counts cannot exceed capacity; dimensions and
vision must be positive integers, and seed and maximum jail term must be
nonnegative integers. Legitimacy is in [0, 1], threshold is finite, and the
arrest constant is finite and nonnegative.

The left sidebar provides Reset, Run/Pause, Step, and numerical settings.
Edits do not change the current run. Reset validates inputs before replacing
the model; invalid settings leave it intact. Startup and Reset make no decision
requests, although core construction may query provider metadata. Run continues
until paused or failed, with no ten-step limit. The main display shows exact
coordinates and completed-step counts with graphical legends. Counts start at
step zero; a failed attempt can leave partial spatial changes.

For a headless one-step run with an explicit recording:

```sh
venv/bin/python -m examples.epstein_civil_violence.model
```

## Decisions And Detention

A citizen with a positive sentence subtracts one and ends its activation.
Even when that subtraction reaches zero, the citizen stays ARRESTED until its
next eligible role choice. Otherwise it observes local public state and chooses
QUIET or ACTIVE, including its current state. Its private context contains
hardship and risk aversion drawn independently from U(0, 1), together with:

```text
grievance = hardship * (1 - regime_legitimacy)
arrest_probability = 1 - exp(-k * round(cops_in_vision / actives_in_vision))
```

The active denominator includes the observer as hypothetically active once.
The condition `grievance - risk_aversion * arrest_probability > threshold`
is decision context, not a forced LLM policy. The rounded ratio follows the
pinned computational reference.

A cop with eligible ACTIVE neighbors must select one offered integer citizen
ID. It skips role selection when none is present. Arrest draws an integer
uniformly from zero through the maximum jail term, sets ARRESTED, and leaves
the citizen on its cell. A sentence of zero permits a role choice at the next
activation, even later in the same population step.

Role execution precedes movement. The movement request contains the updated
local observation, the role result, every empty destination within vision as a
complete coordinate paired with a request-local ID, and an explicit stay ID.
At vision 1, destinations are orthogonal neighbors, including wrapped edges.
Larger vision includes all reference-eligible cells, without path-obstacle
rules. Candidate ordering is stable and consumes no random draws.

No empty destinations means forced stay without a request. Disabled movement
also needs no request. Execution checks the offered ID, current emptiness, and
current neighborhood again. Invalid choices fail; there is no repair, retry,
random fallback, or conversion to stay. Each eligible activation uses at most
two synchronous selection requests. There are no planning or memory-summary
requests. Short-term memory and researcher records are not prompt context.

## Records And Failure

`model.activation_records` contains ordered `phases` for each attempted
activation. Each phase includes local observation, offered choices, prompt,
schema, the completion arguments captured before invocation, raw response
content, validated choice, execution result, and before/after public snapshots.
The completion arguments are recorded at the Mesa-LLM backend boundary; an
external campaign transport recorder can additionally capture the provider's
wire-format conversion. Invalid response content is preserved. Deterministic
skips have a reason and no invented request or response.

Movement failure after a successful role leaves that effect and both records
available. Failures stop the instance, preserve partial state, and do not count
an incomplete population step. `completed_steps`, `snapshots`, and the
DataCollector track completed boundaries; Mesa's `steps` counts attempts.
Check `model.failure` after headless steps. Reset starts a new run, not a retry.

`model.save_recording()` explicitly writes the evidence to `recordings/`
under the working directory. Reset does not save a discarded run automatically.

## Optional Runtime Console

Console tracing is disabled by default. For an ordinary headless run, pass a
`PhaseConsole` to the model before stepping it. This uses the configured provider;
it is not an offline demonstration:

```python
from rich.console import Console

from examples.epstein_civil_violence.console import PhaseConsole
from examples.epstein_civil_violence.model import EpsteinModel

display = PhaseConsole(Console(record=True, width=80))
model = EpsteinModel(console_display=display)
model.step()
display.console.save_text("civil-violence-console.txt", clear=False)
display.console.save_svg("civil-violence-console.svg", clear=False)
model.save_recording()
```

`PhaseConsole()` also creates a recording console at width 80. An injected Rich
`Console` can choose another width or output stream. Text and SVG exports use
what that console actually printed during execution; `clear=False` keeps its
buffer available for another export. Long runs accumulate output while recording
is enabled. Set `record=False` on an injected console if exports are not needed.

Each tree identifies the attempted step, role, agent ID, and role or movement
phase. Its compact observation shows the agent's position and state, grievance,
risk aversion, and arrest probability when available. Neighbor rows show role,
ID, position, state, and a positive jail countdown as `jail_left`. Other
observation fields are explicitly marked as omitted with `[...]`; full values
are in the original phase record. Numbers keep their full recorded precision.
Movement offers pair each destination ID with its recorded coordinate.

The display includes the validated action and arguments, execution result, and
any skip or failure. Generated rationale appears verbatim
when supplied; null or missing rationale is omitted, and an empty string appears
as `""`. All content is plain Rich text, so brackets in generated wording are not
interpreted as styling. Full messages and phase records remain available through
the existing recording facilities.

For custom runtime capture, `console_display` also accepts a callable with the
signature `sink(record, *, step, role, agent_id)`. It receives a defensive copy
after each phase's final snapshot and context cleanup, before the next phase or
activation. The sink has no need to rebuild observations or replay decisions.
Use it only for presentation; callbacks must not change simulation state or
consume random draws. Set `model.console_display = None` to stop tracing.

Display errors derived from `Exception` produce a best-effort `RuntimeWarning`;
they do not stop a step, undo an action, or replace a scientific exception. A
warning-stream failure or warning-as-error setting is also suppressed at this
output boundary. Interrupts and process-exit signals keep their normal behavior.
If output fails, consult the original records; the console may be incomplete.

## Initialization And Inspection

`fixed_layout` samples distinct cells, independently shuffles roles, and
constructs agents in that order. Each citizen then draws hardship and risk
aversion. Python's random stream uses the protected fixed-count adapter's
NumPy SeedSequence mapping; NumPy's generator starts from the supplied seed.
The helper's `initialization_mode="fixed"` argument remains compatible with
that adapter. Older density presets and overlapping placement belong to
historical source revisions, not the current ordinary application.

The model and app expose small inspection seams without a separate policy
framework: `model.activate_agent(agent)` executes an individual activation,
`public_state(agent)` reports its public fields, `neighborhood_cells` and
`empty_destination_cells` expose reference-order geometry, and
`agent.movement_candidates()` returns stable IDs. During selection and
execution, `agent.current_phase_context` supplies a copied local offer.
It is cleared afterward. The app's existing `model_factory` and
`step_callback` arguments support offline checks and external recording
without replacing the real page.

`agents.py` owns observations and phases; `actions.py` validates effects;
`response_format.py` binds generation domains; `model.py` coordinates
construction, activation, collection, and failures. `presentation.py` defines
shared styles, `visualization.py` plots counts, and `app.py` provides the
standalone interface. Copy the entire folder with a compatible Mesa-LLM
installation for standalone use, then run `solara run app.py` from it.

The scientific lineage is Epstein's civil-violence model. Shared mechanics
support controlled implementation comparisons; short LLM trajectories are not
empirical validation of civil unrest.
