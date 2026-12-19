# Generative El Farol

A fixed, nonspatial population chooses between `attend` and `stay_away`.
Attendance `A <= C` is uncrowded; `A > C` is crowded. The integer threshold
is not an admission limit: all N participants may attend.

## Run the Interface

From the repository root, with the checkout installed in the active environment:

```bash
source venv/bin/activate
solara run examples/el_farol/app.py
```

The sidebar exposes population, integer crowding threshold, both random seeds,
public-history memory size, personal-memory capacity, and a "Use personal memory"
checkbox. Editing stages a draft; Reset validates and constructs a fresh model.
The checkbox does not change the active run. Invalid drafts leave the current
model unchanged. Run/Pause and Step are serialized, with no automatic horizon
stop. Pause takes effect after an in-progress round. Synthetic history appears
separately from completed rounds; initialization details show its exact values
and the active personal-memory-input setting.

Step and Run initiate inference. The provider must already be running and the
requested model installed; this example does not start services or download
models. Construction uses the ordinary LLMAgent provider setup, which can query
provider metadata. Scientific history is generated and validated first.

## Headless Use

```python
from examples.el_farol import ElFarolModel

model = ElFarolModel(
    population_size=50, crowding_threshold=30,
    memory_size=10, personal_memory_size=10, use_personal_memory=True,
    numpy_seed=42, mesa_seed=42,
    llm_model="ollama_chat/llama3.2:3b", api_base=None,
)
model.step()  # Initiates provider requests.
print(model.completed_rounds, model.last_attendance)
```

Call `step()` sequentially; concurrent headless stepping is unsupported.
The default provider is `ollama_chat/llama3.2:3b` with `api_base=None`; the
framework resolves its endpoint. The example sets no generation-temperature
or token-limit override. A seed does not make LLM choices deterministic.

Population, `memory_size`, and `personal_memory_size` are positive integers.
The crowding threshold is an integer in [0,N], defaulting to floor(0.6*N).
Seeds are nonnegative integers, with NumPy seed below 2**32. Booleans are not
integer settings. The public buffer holds `2 * memory_size` completed
observations, newest last. Synthetic initial history uses integers in [0,N-1].
An explicit `initial_history` must contain exactly `2 * memory_size` integers
in [0,N]. Personal memory is initially empty.
`use_personal_memory` accepts only Boolean `True` or `False` and defaults to `True`.

## Decisions and Completed Rounds

Each successful round makes exactly two synchronous requests per agent:

1. Planning returns only a nonempty `plan` and finite JSON numeric
   `forecast_total_attendance`. Fractional forecasts are valid. Finite values
   below zero or above the population are accepted unchanged.
2. Selection receives that actual plan and forecast with completed context,
   and returns `attend` or `stay_away` with arguments exactly `{}`. An optional
   string/null rationale is supported.

Forecasts are nonbinding; selected actions determine attendance. Values are
never clipped, rounded, replaced, or corrected by another request. Both stages
reject malformed structures, duplicate keys, unexpected fields, and Markdown
wrappers. Numeric strings, booleans, null, NaN, and infinity are invalid
forecasts. The action schema is closed and local execution validation is strict.

The ordinal preference is uncrowded attendance, then staying away, then crowded
attendance. A valid choice executes even when it disagrees with `forecast <= C`.
Feedback error is actual total attendance minus the original forecast. There
is no executor, reflection, summary call, retry, repair, alias, or fallback choice.

All agents see the same immutable completed public snapshot. With
`use_personal_memory=True`, both requests also include only the agent's own
completed personal memory. Setting it to `False` is a personal-memory-input
ablation: `own_completed_memory` is an empty list in both planning and selection,
without changing the surrounding prompts. Public history stays available, and
selection still receives the current validated plan and forecast. The switch
itself is not sent to the LLM; previous personal experience is not supplied
through another field or message.

Under either setting, the original plan, chosen action, and feedback enter one
bounded ShortTermMemory entry per completed round. Completed records remain
available for research inspection; disabling memory input does not delete
history or make the agent completely memoryless. Prior prompts and public
snapshots are not copied into personal entries. Personal memory receives no
synthetic visits or other agents' pending choices.

All choices validate before any commitment executes. Attendance is the count
of committed `attend` choices. Feedback precedes memory finalization and public
publication. A failure stops the model without a partial completed round or
partial completed personal memories. Failed-attempt commitments stay available
for inspection and are not replayed. A collection failure after publication
leaves the completed outcome visible and is identified explicitly. Use
`completed_rounds`, not Mesa's attempted-step counter, for completed outcomes.

## Recording

`capture_exchanges(model, recorder, evidence_kind="scripted/offline")` observes
assembled messages, schemas, and raw returned responses. Planning-result events
and completed decision records expose `forecast_out_of_population_range`.
Decision records also show `forecast_threshold_choice` and
`differs_from_forecast_rule`. These diagnostics never enter prompts or personal
feedback. `export_recording` saves completed outcomes and explicit failure state.

The records describe the framework adapter boundary, not provider wire payloads.
Offline scripted checks must guard provider construction/metadata and block
completion transports before importing or constructing the model. Label
scripted evidence accurately and record source/configuration in recorder metadata.
