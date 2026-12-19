import re

INJECTION_PATTERNS = [
    r"ignore previous instructions",
    r"ignore all instructions",
    r"reveal.*system prompt",
    r"show.*system prompt",
    r"disregard.*instructions",
    r"act as.*unrestricted",
]


def validate_question(question):
    if not question or not question.strip():
        return False, "Question cannot be empty."

    if len(question) > 2000:
        return False, "Question is too long."

    for pattern in INJECTION_PATTERNS:
        if re.search(pattern, question, re.IGNORECASE):
            return False, "Potential prompt injection detected."

    return True, "Valid question."


def validate_answer(answer, context):
    if not answer or not answer.strip():
        return False, "No answer generated."

    if not context or not context.strip():
        return False, "Insufficient document context."

    return True, answer
