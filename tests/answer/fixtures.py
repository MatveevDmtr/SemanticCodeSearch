"""Recorded valid evidence decisions for tests focused on later answer stages."""

import json


def approved_evidence(system_prompt: str, user_prompt: str) -> str | None:
    if not system_prompt.startswith("EVIDENCE_CHECK"):
        return None
    data = json.loads(user_prompt)
    return json.dumps({"answerable": True, "sources": data["allowed_sources"]})
