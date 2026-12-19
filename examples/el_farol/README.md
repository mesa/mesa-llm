# El Farol Bar Model

In Arthur's El Farol Bar problem, people decide each week whether to visit a bar without knowing how many others will go. They prefer an uncrowded visit to staying home, but would rather stay home than visit a crowded bar.

In the [rule-based Mesa example](https://github.com/mesa/mesa-examples/tree/main/examples/el_farol), each agent chooses a predictor based on its past performance and attends if the forecast does not exceed the crowding threshold. This example uses Mesa-LLM to separate the forecast from the decision. An agent can expect the bar to be crowded and still choose to go.

By default, 50 agents decide whether to attend. The bar is crowded if **more than 30** attend. The threshold does not limit admission.

## Run the model

Use Python 3.12 or later. From the root of a Mesa-LLM checkout containing this example, install the package in your Python environment:

```bash
python -m pip install -e .
```

The default model is [Llama 3.2 (3B)](https://ollama.com/library/llama3.2:3b). Install [Ollama](https://ollama.com/download) and start the service. If it is not already running, run `ollama serve` in a separate terminal. Download the model once, then launch the Solara interface:

```bash
ollama pull llama3.2:3b
solara run examples/el_farol/app.py
```

Select **Step** to advance one round or **Run** to continue until you select **Pause**. Pausing lets the current round finish. Changes in the sidebar take effect when you select **Reset**, which starts a new simulation. Select **Show initialization** to see the initial attendance counts and the settings in use.

Each agent makes two LLM requests in sequence. A completed round with 50 agents requires **100 generation requests**. For a quick first run, set **Population** to 4 and **Crowding threshold** to 2, then select **Reset** and **Step**. This takes eight generation requests.

## How agents decide

All agents see the same **public attendance history**: the number of people who attended in each of the last 20 rounds by default. Each completed round replaces the oldest count in the public history.

Each agent's **personal memory** starts empty. By default, [`ShortTermMemory`](../../mesa_llm/memory/st_memory.py) retains the agent's plans, forecasts, choices, and feedback from up to ten completed rounds. For example, if 35 people attended last week, everyone sees the count of 1.  An agent that forecast 27 and went to the bar also has a record of its forecast, its decision to attend, and the crowded visit.

In each round, the agent makes two requests:

1. **Planning.** The [planning request](planning.py) asks the LLM for a brief plan and a numerical forecast of total attendance.
2. **Action selection.** The [agent](agents.py) supplies that plan and forecast to a second request, along with the same observations. The LLM chooses one of two [actions](actions.py): `attend()` or `stay_away()`.

Agents do not see anyone else's pending decisions. The [model](model.py) validates all choices before executing them, counts the agents who attended, and gives each agent feedback. The feedback includes actual attendance, whether the bar was crowded, the outcome for that agent, and the forecast error (actual attendance minus the forecast).

Clearing **Use personal memory** and selecting **Reset** omits previous personal entries from both requests. Agents still receive the public history, and the second request still includes the current plan and forecast. The model continues to record each agent's experience.

## Model parameters

| Parameter | Default | Description |
| --- | --- | --- |
| `population_size` | `50` | Number of agents. |
| `crowding_threshold` | `None` | If omitted in Python, the model uses 60% of the population, rounded down. The interface starts at 30. |
| `memory_size` | `10` | The public history contains `2 * memory_size` attendance counts. |
| `personal_memory_size` | `10` | Maximum number of completed rounds retained in each agent's personal memory. |
| `use_personal_memory` | `True` | Whether to include previous personal entries in both LLM requests. |
| `numpy_seed` | `42` | Seed for generating the initial attendance counts. |
| `mesa_seed` | `42` | Seed for the Mesa model. |
| `initial_history` | `None` | Optional initial counts, oldest first. Supply exactly `2 * memory_size` integers between zero and the population size, inclusive. |
| `llm_model` | `"ollama_chat/llama3.2:3b"` | Language model for planning and action selection. |
| `api_base` | `None` | Optional endpoint override. The default Ollama endpoint is `http://localhost:11434`. |

The public history follows the [rule-based model's convention](https://github.com/mesa/mesa-examples/blob/main/examples/el_farol/el_farol/agents.py#L28-L40).
With `memory_size=10`, that model evaluates predictions for ten past rounds using the ten counts preceding each round. This requires 20 counts in total. The generative model uses the same public window. You can set the length of personal memory independently.

The seeds do not make LLM responses deterministic. The example leaves the context length and sampling settings to the configured backend.

## Record the LLM requests and responses

To inspect the messages and responses as well as the completed decisions, use this example instead of the previous one. It starts a new simulation and records one round.

```python
from examples.el_farol import ElFarolModel
from examples.el_farol.recording import capture_exchanges, export_recording
from mesa_llm.recording.simulation_recorder import SimulationRecorder

model = ElFarolModel(population_size=4, crowding_threshold=2)
recorder = SimulationRecorder(model)

with capture_exchanges(model, recorder, evidence_kind="live"):
    model.step()

path = export_recording(model, recorder, f"el_farol_{recorder.simulation_id}.json")
print("Recording saved to:", path)

if model.failure is not None:
    raise RuntimeError(model.failure)
```

The JSON file in `recordings/` contains the messages and response schemas assembled by Mesa-LLM, the responses returned by LiteLLM, and the model's decisions, outcomes, and any recorded failure. It does not capture the provider's HTTP traffic. Use a separate recorder for scripted responses and label them `evidence_kind="scripted/offline"`.

## Reference

Arthur, W. B. (1994). [Inductive reasoning and bounded rationality](https://www.jstor.org/stable/2117868). *American Economic Review*, 84(2), 406–411.
