"""Word error scoring and two-pilot merge for the lip reader. Standard library only."""
import json
import re
import sys


def normalise(word):
    """Lower case, punctuation removed, apostrophes kept. Write numbers as words."""
    return re.sub(r"[^a-z0-9']", "", word.lower().replace("\u2019", "'")).strip("'")


def tokens(text):
    return [t for t in (normalise(w) for w in re.split(r"[\s\-]+", text)) if t]


def align(a, b):
    """Edit-distance alignment as (i, j) pairs; None marks a gap on that side."""
    rows, cols = len(a) + 1, len(b) + 1
    cost = [[0] * cols for _ in range(rows)]
    for i in range(rows):
        cost[i][0] = i
    for j in range(cols):
        cost[0][j] = j
    for i in range(1, rows):
        for j in range(1, cols):
            cost[i][j] = min(cost[i - 1][j - 1] + (a[i - 1] != b[j - 1]),
                             cost[i - 1][j] + 1,
                             cost[i][j - 1] + 1)
    pairs, i, j = [], len(a), len(b)
    while i or j:
        if i and j and cost[i][j] == cost[i - 1][j - 1] + (a[i - 1] != b[j - 1]):
            i, j = i - 1, j - 1
            pairs.append((i, j))
        elif i and cost[i][j] == cost[i - 1][j] + 1:
            i -= 1
            pairs.append((i, None))
        else:
            j -= 1
            pairs.append((None, j))
    return pairs[::-1]


def clean(words):
    """Pilot word entries, one token each, empty ones dropped."""
    out = []
    for entry in words:
        for token in tokens(entry["w"]):
            out.append({**entry, "w": token})
    return out


def score_clip(reference, words):
    """reference: text. words: list of {"w", optional "sure", "agreed"}."""
    ref = tokens(reference)
    hyp = clean(words)
    result = dict(ref_words=len(ref), right=0, sub=0, dele=0, ins=0,
                  sure=0, sure_right=0, agreed=0, agreed_wrong=0)
    for i, j in align(ref, [h["w"] for h in hyp]):
        correct = i is not None and j is not None and ref[i] == hyp[j]["w"]
        if j is None:
            result["dele"] += 1
            continue
        if i is None:
            result["ins"] += 1
        else:
            result["right" if correct else "sub"] += 1
        if hyp[j].get("sure"):
            result["sure"] += 1
            result["sure_right"] += correct
        if hyp[j].get("agreed"):
            result["agreed"] += 1
            result["agreed_wrong"] += not correct
    return result


def ratio(top, bottom):
    return None if not bottom else round(top / bottom, 4)


def summarise(clips):
    """Pool counts over clips, so long clips weigh more than short ones."""
    total = {key: sum(c[key] for c in clips) for key in clips[0]}
    total["clips"] = len(clips)
    total["wer"] = ratio(total["sub"] + total["dele"] + total["ins"], total["ref_words"])
    total["words_right"] = ratio(total["right"], total["ref_words"])
    total["sure_share"] = ratio(total["sure"], total["right"] + total["sub"] + total["ins"])
    total["sure_accuracy"] = ratio(total["sure_right"], total["sure"])
    total["agreed_wrong_rate"] = ratio(total["agreed_wrong"], total["agreed"])
    return total


def merge(first, second):
    """Merge Claude first, ChatGPT second. Same word: agreed. Otherwise always unsure."""
    a, b = clean(first), clean(second)
    merged = []
    for i, j in align([w["w"] for w in a], [w["w"] for w in b]):
        x = None if i is None else a[i]
        y = None if j is None else b[j]
        if x and y and x["w"] == y["w"]:
            merged.append({"w": x["w"], "agreed": True, "sure": bool(x.get("sure") and y.get("sure"))})
        elif x and y:
            # Higher model score wins; on a tie, earlier primary read, then Claude by stable order.
            best = min((x, y), key=lambda w: (-w["score"], int(w["trace"][0][1:])))
            merged.append({"w": best["w"], "agreed": False, "sure": False,
                           "other": (y if best is x else x)["w"]})
        else:
            only = x or y
            if only.get("sure"):
                merged.append({"w": only["w"], "agreed": False, "sure": False})
    return merged


def main(argv):
    """score.py REFERENCES.json ANSWERS.json
    references: {"c01": "text"}; answers: {"c01": [word entries]}.
    A clip with no answer counts as all deletions."""
    if len(argv) != 3:
        sys.exit(main.__doc__)
    with open(argv[1], encoding="utf-8") as handle:
        references = json.load(handle)
    with open(argv[2], encoding="utf-8") as handle:
        answers = json.load(handle)
    unknown = sorted(set(answers) - set(references))
    if unknown:
        sys.exit(f"answers for unknown clips: {unknown}")
    print(json.dumps(summarise([score_clip(text, answers.get(clip, []))
                                for clip, text in sorted(references.items())]), indent=2))


if __name__ == "__main__":
    main(sys.argv)

