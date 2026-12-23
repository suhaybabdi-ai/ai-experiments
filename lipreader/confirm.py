"""Frozen page evaluation. No file access. confirm(rows) returns JSON-ready groups.

N maximises exact ordered matches, then selects the lexicographically earliest
sequence of (output index, caption index) pairs. K retains score.align ties.
Only full, shown speech contributes word statistics. Q is a shared silence
check, never evidence that N or K supplied new silent speakers.
"""
import math
from statistics import NormalDist

import score
import visibility

VERDICTS = ("still", "unreadable", "unsure", "read")
SHOWN = ("read", "unsure")


def free_ends(ref, hyp):
    """Return matched output indices. The caption can have unused ends."""
    # Suffix LCS lengths. Reconstruct in output-major order, keeping a match
    # only when the remaining suffix can still complete an optimal alignment.
    n, m = len(hyp), len(ref)
    dp = [[0]*(m+1) for _ in range(n+1)]
    for j in reversed(range(n)):
        for i in reversed(range(m)):
            dp[j][i] = (1+dp[j+1][i+1] if hyp[j] == ref[i]
                        else max(dp[j+1][i], dp[j][i+1]))
    keep = set()
    start, left = 0, dp[0][0]
    for j, token in enumerate(hyp):
        if not left:
            break
        for i in range(start,m):
            if ref[i] == token and 1+dp[j+1][i+1] == left:
                keep.add(j)
                start, left = i+1, left-1
                break
    return keep


def rate(num, den):
    """Wilson intervals are descriptive, not adjusted for speaker clustering."""
    if not den:
        return dict(n=num,total=den,share=None,wilson95=None)
    z = NormalDist().inv_cdf(.975)
    p = num/den
    centre = (num+z*z/2)/(den+z*z)
    radius = z*math.sqrt(num*(1-p)+z*z/4)/(den+z*z)
    return dict(n=num,total=den,share=p,
                wilson95=[0. if not num else centre-radius,1. if num==den else centre+radius])


def finite(x):
    return type(x) in (int,float) and math.isfinite(x)


def observe(row):
    kind = row["kind"]
    if kind not in ("speech","silent") or type(row["short"]) is not bool:
        raise ValueError("invalid kind or short flag")
    split = "silent" if kind=="silent" else "short" if row["short"] else "speech"
    busy, motion, s = row["busy"], row["motion"], row["per_token"]
    if not finite(busy) or not 0<=busy<=1 or not finite(motion) or motion<0:
        raise ValueError("invalid movement")
    if not finite(s) and not (s is None and busy < visibility.LIPS_STILL):
        raise ValueError("invalid model score")
    # Replay the original hold-out protocol, before the page retired the
    # low-motion veto. Face coverage was not a criterion in that evaluation.
    v = "still" if busy < visibility.LIPS_STILL else visibility.verdict(s, motion)
    older = None if s is None else bool(visibility.hidden_reasons(s,motion))
    labels = []
    if split=="speech" and row["group"] in ("N","K"):
        if not isinstance(row["ref"],str) or not score.tokens(row["ref"]):
            raise ValueError("caption required for N and K full speech")
        ref = score.tokens(row["ref"])
        hyp = score.tokens(row["text"])
        marked = []
        tokens = []
        for word in row["words"]:
            if not finite(word["low"]):
                raise ValueError("invalid word confidence")
            parts = score.tokens(word["w"])
            tokens.extend(parts)
            marked.extend([word["low"] < visibility.UNSURE_WORD]*len(parts))
        if tokens!=hyp:
            raise ValueError("word list differs from transcript")
        if v in SHOWN:
            if row["group"]=="N":
                keep = free_ends(ref,hyp)
            else:
                keep = {j for i,j in score.align(ref,hyp)
                        if i is not None and j is not None and ref[i]==hyp[j]}
            labels = [(j in keep, flag) for j,flag in enumerate(marked)]
    return split,v,older,labels


def counts(items):
    out = {}
    for split in ("speech","short","silent"):
        subset = [x for x in items if x[0]==split]
        dist = {v:sum(x[1]==v for x in subset) for v in VERDICTS}
        known = [x[2] for x in subset if x[2] is not None]
        out[split] = dict(total=len(subset),verdicts=dist,
                          verdict_rates={k:rate(n,len(subset)) for k,n in dist.items()},
                          still=rate(dist["still"],len(subset)),
                          older_hidden=rate(sum(known),len(known)),
                          older_unknown=len(subset)-len(known))
    out["wrong_by_verdict"] = {}
    for v in SHOWN:
        words=[right for _,band,_,labels in items if band==v for right,_ in labels]
        out["wrong_by_verdict"][v]=rate(words.count(False),len(words))
    for right,name in ((True,"right"),(False,"wrong")):
        flags=[flag for *_,labels in items for match,flag in labels if match==right]
        out[name]=dict(shown=len(flags),marked=sum(flags),marked_rate=rate(sum(flags),len(flags)))
    return out


def rules(group, silence):
    bad, good = group["wrong"],group["right"]
    full, short = group["speech"],group["short"]
    read, unsure = (group["wrong_by_verdict"][k] for k in SHOWN)
    marks = bands = lips = None
    if bad["shown"] and good["shown"]:
        marks = 4*bad["marked"]>=bad["shown"] and 20*good["marked"]<=good["shown"]
    if read["total"] and unsure["total"]:
        bands = unsure["n"]*read["total"] > read["n"]*unsure["total"]
    if silence["total"] and full["total"] and short["total"]:
        lips = (silence["still"]["n"]==silence["total"] and
                all(20*x["still"]["n"]<=x["total"] for x in (full,short)))
    return {"1":marks,"2":lips,"3":bands}


def confirm(rows):
    """Group -> counts, per_person and rules (True/False/None for insufficient data)."""
    groups = {k:{} for k in ("N","K","U","Q")}
    seen=set()
    for row in rows:
        g,p = row["group"],row["person"]
        if g not in groups or not p or not row["id"]:
            raise ValueError("invalid group, person or id")
        key=row["id"],row["short"]
        if key in seen:
            raise ValueError(f"duplicate row {key}")
        seen.add(key)
        if g=="Q" and row["kind"]!="silent":
            raise ValueError("Q requires silence")
        groups[g].setdefault(p,[]).append(observe(row))
    result={}
    for g,people in groups.items():
        result[g]=counts([item for samples in people.values() for item in samples])
        result[g]["per_person"]={p:counts(samples) for p,samples in people.items()}
    for g in ("N","K"):
        source=g if result[g]["silent"]["total"] else "Q"
        result[g]["silence_group"]=source
        result[g]["rules"]=rules(result[g],result[source]["silent"])
    return result
