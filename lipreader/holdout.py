"""Leave-one-person-out calibration. Hidden iff missing or strictly below cutoff."""
import math
from fractions import Fraction


def _validate_number(x):
    if isinstance(x, bool) or not isinstance(x, (int, float)) or not math.isfinite(x):
        raise ValueError("expected a finite number")


def _holdout(rows, share, words):
    _validate_number(share)
    if not 0 <= share < 1:
        raise ValueError("share must be in [0, 1)")
    share = Fraction(str(share))
    positive = "right" if words else "speech"
    kinds = {"right", "wrong"} if words else {"speech", "silent"}
    groups, owners = {}, {}
    for row in rows:
        person, value = row["person"], row["value"]
        clip = row["clip" if words else "id"]
        if person is None or person == "" or not clip:
            raise ValueError("missing person or clip")
        if clip in owners and (not words or owners[clip] != person):
            raise ValueError("duplicate clip or conflicting owner")
        owners[clip] = person
        if value is not None:
            _validate_number(value)
        if words:
            if type(row["right"]) is not bool:
                raise ValueError("right must be boolean")
            kind = "right" if row["right"] else "wrong"
        else:
            kind = row["kind"]
            if not isinstance(kind, str) or not kind:
                raise ValueError("missing kind")
        groups.setdefault(person, []).append((kind, value))
        kinds.add(kind)
    if len(groups) < 2:
        raise ValueError("need at least two people")

    def counters():
        return {k:dict(hidden=0, total=0) for k in sorted(kinds)}

    pooled, folds = counters(), {}
    for person, held in groups.items():
        train = [v for p, samples in groups.items() if p != person
                 for k,v in samples if k == positive]
        if not train:
            raise ValueError(f"no other-person {positive} examples for {person}")
        valid = sorted(v for v in train if v is not None)
        missing = len(train)-len(valid)
        budget = int(share * len(train))
        if missing > budget:
            raise ValueError(f"no feasible cutoff for {person}: {missing} missing exceeds {budget}")
        cutoff = valid[budget-missing]
        counts = counters()
        for kind, value in held:
            for table in (counts, pooled):
                table[kind]["total"] += 1
                table[kind]["hidden"] += int(value is None or value < cutoff)
        folds[person] = dict(cutoff=cutoff, counts=counts, train_total=len(train),
                             train_hidden=missing+sum(v < cutoff for v in valid))
    return dict(per_person=folds, pooled=pooled)


def clip_holdout(rows, share=0.05):
    return _holdout(rows, share, False)


def word_holdout(rows, share=0.05):
    return _holdout(rows, share, True)
