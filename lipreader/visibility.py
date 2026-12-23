"""Shared page visibility heuristic. Not a speech detector."""
MIN_SCORE = -0.85
MIN_MOTION = 0.5
LIPS_STILL = 0.13
MIN_FACE_FOUND = 0.60
UNSURE_CLIP = -0.35
UNSURE_WORD = -0.594


def hidden_reasons(score, motion):
    reasons = []
    if score < MIN_SCORE:
        reasons.append("Low model score")
    if motion < MIN_MOTION:
        reasons.append("Too little movement")
    return reasons


def verdict(score, motion):
    if hidden_reasons(score, motion):
        return "unreadable"
    if score < UNSURE_CLIP:
        return "unsure"
    return "read"
