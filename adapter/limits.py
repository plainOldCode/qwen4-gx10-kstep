"""Output token budgets include reasoning. The engine clamps to the remaining context."""
GENERAL_SECONDS = 5400
TOOL_SECONDS = 5400
CAP_FIELDS = ("max_completion_tokens", "max_tokens", "max_output_tokens")


def normalize_limit(body, default, context, *, responses=False):
    """Keep the smallest explicit budget when the client sets multiple aliases."""
    caps = [body[k] for k in CAP_FIELDS if body.get(k) is not None]
    for value in caps or [default]:
        if type(value) is not int or not 0 < value <= context:
            raise ValueError("Invalid output token budget")
    limit = min(caps) if caps else default
    for key in CAP_FIELDS:
        body.pop(key, None)
    body["max_output_tokens" if responses else "max_tokens"] = limit
    return limit
