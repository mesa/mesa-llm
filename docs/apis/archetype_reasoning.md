# Archetype_Reasoning
Archetype Reasoning is a population-level reasoning approach that enables large-scale agent-based simulations by sharing LLM-generated action distributions among agents with similar characteristics.

Instead of querying an LLM independently for every agent at every simulation step, agents are grouped into representative archetypes based on their attributes, observations and environmental context.

The LLM is queried multiple times for each archetype to estimate action probabilities. Individual agents then independently sample their actions from the corresponding probability distribution.

## Usage in Mesa-llm

```python

from mesa_llm.llm_agent import LLMAgent
from mesa_llm.actions import action
from mesa_llm.reasoning.archetype import ArchetypeReasoning


@action
def purchase_ev(agent) -> str:
    """Purchase an electric vehicle."""
    agent.has_ev = True
    return "Electric vehicle purchased."


@action
def wait(agent) -> str:
    """Wait without purchasing an electric vehicle."""
    return "Agent decided to wait."


def archetype_key(agent, obs):
    """Define the decision-relevant characteristics of an agent."""
    return (
        agent.income_group,
        agent.has_ev,
    )


def archetype_prompt(key):
    """Generate representative context for an archetype."""
    income, has_ev = key

    return (
        f"You are a consumer with {income} income. "
        f"Current EV ownership: {has_ev}. "
        "Decide whether to purchase an electric vehicle or wait."
    )


EVReasoning = ArchetypeReasoning.configure(
    n=3,
    key_fn=archetype_key,     
    prompt_fn=archetype_prompt,
    display="summary",        
)


class EVAgent(LLMAgent):
    def __init__(self, model, income_group):
        super().__init__(
            model=model,
            reasoning=EVReasoning,
            llm_model="openai/gpt-4o-mini",
            system_prompt="You are a consumer considering EV adoption.",
            step_prompt="Choose your next action.",
            actions=[purchase_ev, wait],
        )

        self.income_group = income_group
        self.has_ev = False

    def step(self):
        plan = self.reasoning.plan()
        self.apply_plan(plan)
```
The `key_fn` determines the characteristics used to group agents. It can incorporate static attributes, dynamic agent states, observations, and environmental information.

### Display Modes
Archetype Reasoning provides three reporting modes:

1. "off": Disables archetype summary reporting.
2. "summary": Displays timestep-level archetype statistics and action probabilities.
3. "detailed": Displays summary statistics and records archetype information in individual agent memory when available.

Avoid including unique agent identifiers or unnecessary continuous values, as these can increase the number of decision groups and reduce the scalability benefits of `Archetype Reasoning`.

`Agents` with the same `archetype key` may still belong to different decision groups if their agent classes, representative contexts, available actions, LLM models, or system prompts differ.
`Archetype Reasoning` is particularly suitable for population-scale simulations with discrete decision spaces, such as technology adoption, epidemiological modelling, migration, and consumer behaviour.

