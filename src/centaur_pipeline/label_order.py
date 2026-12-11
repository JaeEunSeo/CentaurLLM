"""Structural validation of arm label order in the prompt's task instructions."""
from __future__ import annotations
import re

_GAME_ONE = re.compile(r"(?m)^Game\s+1\.")
_LABEL_PAIR = re.compile(
    r"\b(?:are\s+)?label(?:ed|led)\s+(?:as\s+)?[\"'‘“]?([A-Za-z0-9_-]+)[\"'’”]?\s+(?:and|,)\s*[\"'‘“]?([A-Za-z0-9_-]+)[\"'’”]?",
    re.IGNORECASE,
)


def inspect_arm_label_order(prompt, arm_a_label, arm_b_label):
    """Check the explicit instruction label pair against source arm identities.

    Labels are accepted verbatim, including labels other than A/B. The prompt
    must contain exactly one machine-recognizable "labeled X and Y" pair in
    the instructions before Game 1; ambiguous prose is rejected.
    """
    if prompt is None or not str(prompt).strip() or arm_a_label is None or arm_b_label is None:
        return {"status": "missing", "first_label": None, "second_label": None}
    arm_a, arm_b = str(arm_a_label).strip(), str(arm_b_label).strip()
    if not arm_a or not arm_b:
        return {"status": "missing", "first_label": None, "second_label": None}
    if arm_a == arm_b:
        return {"status": "ambiguous", "first_label": None, "second_label": None}
    text = str(prompt)
    first_game = _GAME_ONE.search(text)
    instructions = text[:first_game.start()] if first_game else text
    pairs = _LABEL_PAIR.findall(instructions)
    if not pairs:
        return {"status": "missing", "first_label": None, "second_label": None}
    if len(pairs) != 1 or pairs[0][0] == pairs[0][1]:
        return {"status": "ambiguous", "first_label": None, "second_label": None}
    first, second = (v.strip() for v in pairs[0])
    if (first, second) == (arm_a, arm_b):
        status = "validated"
    elif (first, second) == (arm_b, arm_a):
        status = "reversed"
    else:
        status = "mismatch"
    return {"status": status, "first_label": first, "second_label": second}
