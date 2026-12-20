"""Phase-specific domains shared by generation and local validation."""

from copy import deepcopy


def constrain_action_schemas(action_schemas, *, eligible_ids=(), destination_ids=()):
    """Copy the registered schemas and bind each argument to this request."""
    schemas = deepcopy(action_schemas)
    for schema in schemas:
        arguments = schema["parameters"]
        arguments["additionalProperties"] = False
        name = schema["name"]
        if name == "change_state":
            arguments["properties"]["state"]["enum"] = ["QUIET", "ACTIVE"]
        elif name == "arrest_citizen":
            arguments["properties"]["citizen_id"]["enum"] = list(eligible_ids)
        elif name == "move_to_candidate":
            arguments["properties"]["destination_id"]["enum"] = [
                *destination_ids,
                "stay",
            ]
        else:
            raise ValueError(f"Unsupported Civil Violence action: {name}")
    return schemas


def build_response_format(action_schemas, *, eligible_ids=(), destination_ids=()):
    """Couple action names to their complete, request-local argument domains."""
    schemas = constrain_action_schemas(
        action_schemas, eligible_ids=eligible_ids, destination_ids=destination_ids
    )
    alternatives = [
        {
            "type": "object",
            "properties": {
                "name": {"type": "string", "enum": [schema["name"]]},
                "arguments": schema["parameters"],
                "rationale": {"anyOf": [{"type": "string"}, {"type": "null"}]},
            },
            "required": ["name", "arguments"],
            "additionalProperties": False,
        }
        for schema in schemas
    ]
    return {
        "type": "json_schema",
        "json_schema": {
            "name": "CivilViolencePhaseChoice",
            "schema": {"type": "object", "anyOf": alternatives},
        },
    }


def validate_phase_choice(choice, *, phase, role, eligible_ids, destination_ids):
    """Reject coercions and out-of-contract choices before core execution."""
    name, arguments = choice.name, choice.arguments
    if phase == "movement":
        expected, key, value_type = "move_to_candidate", "destination_id", str
        domain = (*destination_ids, "stay")
    elif role == "Citizen":
        expected, key, value_type = "change_state", "state", str
        domain = ("QUIET", "ACTIVE")
    else:
        expected, key, value_type = "arrest_citizen", "citizen_id", int
        domain = eligible_ids
    if (
        name != expected
        or set(arguments) != {key}
        or type(arguments[key]) is not value_type
        or arguments[key] not in domain
    ):
        raise ValueError(f"Choice is outside the offered {phase} contract: {choice}")
