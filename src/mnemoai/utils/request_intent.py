"""Conservative, local recognition of messages that do not request tool work."""

import re

_SOCIAL = re.compile(
    r"^(?:hi|hello|hey|thanks|thank you|bye|goodbye|ciao|salve|grazie|buongiorno|"
    r"buonasera|arrivederci)[\s!.?]*$",
    re.IGNORECASE,
)


def obvious_conversation(prompt: str) -> bool:
    """Only empty input and unambiguous greetings/acknowledgments, never task prefixes."""
    return not prompt.strip() or bool(_SOCIAL.fullmatch(prompt.strip()))


# Match entire conversational clauses. A new action, file, URL, or constraint
# in the same message goes through normal routing, even after an example request.
_EXPLANATION = re.compile(
    r"(?:(?:please |(?:can|could|would) you (?:please )?)?"
    r"(?:(?:give|show)(?: to)? me (?:an?|another) (?:concrete |simple |practical )?example"
    r"|explain (?:it|this|that)(?: (?:again|in (?:more detail|simpler terms)))?)"
    r"|(?:i (?:just )?want to understand )?how (?:does (?:it|this|that) work|(?:it|this|that) works)"
    r"|(?:(?:mi )?(?:puoi fare|fai|mostri)|puoi farmi|fammi) un esempio(?: concreto| pratico| semplice)?"
    r"|(?:voglio (?:solo )?capire )?come funziona)"
)


def explanation_followup(prompt: str) -> bool:
    """Fast path for an unambiguous request to elaborate on the preceding answer."""
    clauses = [
        s.strip()
        for s in re.split(r"[.?!]+", " ".join(prompt.casefold().split()))
        if s.strip()
    ]
    return bool(clauses) and all(_EXPLANATION.fullmatch(s) for s in clauses)
