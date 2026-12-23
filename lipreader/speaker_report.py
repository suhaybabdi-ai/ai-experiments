"""Practice report. Speech metrics pool word counts. Silent controls are separate."""
import argparse
import json
import math
from pathlib import Path

import score
from visibility import hidden_reasons

NUMBER_WORDS = set("""zero oh one two three four five six seven eight nine ten eleven twelve
thirteen fourteen fifteen sixteen seventeen eighteen nineteen twenty thirty forty fifty
sixty seventy eighty ninety hundred thousand million billion trillion""".split())


def diagnostics(reference, output):
    """Deletions do not interrupt adjacent output words. Only matches end runs."""
    ref, hyp = score.tokens(reference), score.tokens(output)
    runs, numeric = [], []
    wrong, replaced = [], []
    for i, j in score.align(ref, hyp) + [(None, None)]:
        if j is None and i is not None:
            continue
        a = ref[i] if i is not None else None
        b = hyp[j] if j is not None else None
        if a == b:
            if len(wrong) >= 3:
                runs.append(dict(words=wrong, replaced=replaced))
            wrong, replaced = [], []
        else:
            wrong.append(b)
            if a is not None:
                replaced.append(a)
                if (a.isdigit() and b in NUMBER_WORDS) or (b.isdigit() and a in NUMBER_WORDS):
                    numeric.append([a,b])
    return runs, numeric


def summarise(rows):
    if not rows:
        return dict(clips=0, right=0, ref_words=0, sub=0, dele=0, ins=0, wer=None,
                    words_right=None, worst=None, invented=0, digit_cases=0)
    pooled = score.summarise([r["counts"] for r in rows])
    result = {k:pooled[k] for k in ("clips","right","ref_words","sub","dele","ins","wer","words_right")}
    # Rank by unrounded WER. Empty references have no defined WER.
    ranked = [r for r in rows if r["counts"]["ref_words"]]
    def rate(row):
        c = row["counts"]
        return (c["sub"]+c["dele"]+c["ins"])/c["ref_words"]
    result["worst"] = max(ranked,key=rate)["id"] if ranked else None
    result["invented"] = pooled["sub"]+pooled["ins"]
    result["digit_cases"] = sum(len(r["digit_pairs"]) for r in rows)
    return result


def report(run, refs, speakers, silent=()):
    if not all(isinstance(x,dict) for x in (run,refs,speakers)):
        raise ValueError("inputs must be JSON objects")
    controls = set(silent)
    if len(controls)!=len(silent) or "" in controls or controls.intersection(refs):
        raise ValueError("silent IDs must be unique and disjoint from speech references")
    extra = set(run)-set(refs)-controls
    if extra:
        raise ValueError(f"unassigned run clips {sorted(extra)}")
    speech, quiet, failures, groups = [], [], {}, {}
    for key in sorted(set(refs)|controls):
        silent_clip = key in controls
        speaker = speakers.get(key)
        if not silent_clip and (not isinstance(speaker,str) or not speaker.strip()):
            raise ValueError(f"missing speaker for {key}")
        record = run.get(key,{})
        if not isinstance(record,dict):
            raise ValueError(f"invalid run entry for {key}")
        failure = "missing from run" if key not in run else record.get("error")
        reference = refs.get(key,"")
        text = "" if failure else record.get("text")
        if not isinstance(text,str) or not isinstance(reference,str):
            raise ValueError(f"expected text for {key}")
        value, motion = record.get("per_token"), record.get("motion")
        if failure:
            failures[key] = str(failure)
            reasons = ["failed"]
        else:
            if not all(type(v) in (int,float) and math.isfinite(v) for v in (value,motion)):
                raise ValueError(f"missing or invalid visibility metrics for {key}")
            reasons = hidden_reasons(value,motion)
        counts = score.score_clip(reference,[dict(w=text)])
        runs, pairs = diagnostics(reference,text)
        row = dict(id=key,speaker=speaker,text=text,per_token=value,motion=motion,
                   warnings=record.get("warnings",[]),seconds=record.get("seconds"),
                   error=failures.get(key,""),shown=not reasons,reasons=reasons,
                   counts=counts,invented=counts["sub"]+counts["ins"],
                   invented_runs=runs,digit_pairs=pairs)
        if silent_clip:
            quiet.append(row)
        else:
            speech.append(row)
            groups.setdefault(speaker,[]).append(row)
    page = dict(wrong_words_shown=sum(r["invented"] for r in speech if r["shown"]),
                right_words_hidden=sum(r["counts"]["right"] for r in speech if not r["shown"]),
                silent_shown=sum(r["shown"] for r in quiet),
                silent_inventions=sum(r["shown"] and r["invented"]>0 for r in quiet),
                silent_words_shown=sum(r["invented"] for r in quiet if r["shown"]))
    page["all_wrong_words_shown"] = page["wrong_words_shown"]+page["silent_words_shown"]
    return dict(overall=summarise(speech),speakers={k:summarise(v) for k,v in groups.items()},
                clips=speech,silent=quiet,failures=failures,page=page)


def metrics(c):
    n=c["ref_words"]
    errors=c["sub"]+c["dele"]+c["ins"]
    wer=f"{errors/n:.2%}" if n else "undefined"
    return (f"{c['right']}/{n} right, WER {wer} ({errors}/{n}), "
            f"sub {c['sub']} del {c['dele']} ins {c['ins']}")


def render(data):
    for label,c in [("Overall",data["overall"]),*data["speakers"].items()]:
        print(f"{label} | {c['clips']} clips, {metrics(c)}, worst by WER {c['worst'] or 'n/a'}, "
              f"invented {c['invented']}, digit/number-word pairs {c['digit_cases']}")
    for r in data["clips"]+data["silent"]:
        status="shown" if r["shown"] else "hidden ("+", ".join(r["reasons"])+")"
        label="silent" if r["id"] in quiet_ids(data) else r["speaker"]
        print(f"{r['id']} [{label}] {status}, {metrics(r['counts'])}, invented {r['invented']}, "
              f"per_token {r['per_token']}, motion {r['motion']}, seconds {r['seconds']}, "
              f"text {r['text']!r}, warnings {r['warnings']}")
        if r["error"]:
            print("  FAILURE",r["error"])
        for item in r["invented_runs"]:
            print("  Invented",repr(" ".join(item["words"])),"replaced",repr(" ".join(item["replaced"])))
        for a,b in r["digit_pairs"]:
            print("  Digit/number-word substitution",a,"->",b)
    p=data["page"]
    print(f"Page | wrong words shown {p['all_wrong_words_shown']} (speech {p['wrong_words_shown']}, "
          f"silent {p['silent_words_shown']}), right words hidden {p['right_words_hidden']}, "
          f"silent shown {p['silent_shown']}/{len(data['silent'])}, "
          f"silent shown with words {p['silent_inventions']}, failures {len(data['failures'])}")


def quiet_ids(data):
    return {r["id"] for r in data["silent"]}


def unique(items):
    result={}
    for key,value in items:
        if key in result:
            raise ValueError(f"duplicate JSON key {key}")
        result[key]=value
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ("run","refs","speakers"):
        parser.add_argument(name,type=Path)
    parser.add_argument("--silent",default="")
    parser.add_argument("--json",type=Path,metavar="OUT")
    args=parser.parse_args()
    try:
        files=[json.loads(p.read_text(encoding="utf-8-sig"),object_pairs_hook=unique)
               for p in (args.run,args.refs,args.speakers)]
        data=report(*files,silent=args.silent.split(",") if args.silent else [])
        if args.json:
            encoded=json.dumps(data,indent=2,allow_nan=False)
            with args.json.open("x",encoding="utf-8") as out:
                out.write(encoded+"\n")
        render(data)
    except (OSError,ValueError) as exc:
        parser.error(str(exc))


if __name__=="__main__":
    main()
