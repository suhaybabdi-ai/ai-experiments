"""Offline pilot CLI. Default fake. Real mode accepts only frozen practice crops.

py pilot_tools.py inspect --pilot claude --clip demo
py pilot_tools.py read --pilot claude --clip demo --face 1 --t0 0 --t1 6
py pilot_tools.py submit --pilot claude --clip demo   (JSON on stdin)

State is persistent. Run tests with temporary databases. Pilot names separate
budgets, not access rights. Use independent sessions for the actual comparison.
"""
import argparse
import hashlib
import io
from itertools import product
import json
from pathlib import Path
import sqlite3
import sys
from contextlib import closing

DB = Path("lipreader-data/fake/pilots.sqlite3").resolve()
PILOTS = ("claude", "chatgpt")
# Invented hypotheses only. One simulated word per second.
ROWS = (
    "please bring the blue bag today",
    "please bring a blue bag today",
    "please bring the new bag today",
    "please pick the blue bag today",
    "please bring the blue book tomorrow",
)


def check(ok, message):
    if not ok:
        raise ValueError(message)


def number(x):
    return type(x) in (int, float) and -float("inf") < x < float("inf")


def read(args):
    a, b = args.t0, args.t1
    check(args.face == 1 and 0 <= a < b <= 6, "invalid face or time range")
    settings = dict(crop=args.crop, stabilise=args.stabilise, speed=args.speed)
    offset = {"normal": 0, "tight": 1, "wide": 2}[args.crop]
    offset += int(args.stabilise) + int(args.speed == .75)
    candidates = []
    for i in range(5):
        row = ROWS[(i + offset) % 5].split()
        tokens = [dict(w=w, t0=max(a, j), t1=min(b, j+1))
                  for j, w in enumerate(row) if a < j+1 and b > j]
        candidates.append(dict(text=" ".join(t["w"] for t in tokens),
                               score=-(i+1)/10, tokens=tokens))
    return dict(face=1, t0=a, t1=b, candidates=candidates, **settings)


def validate(answer, pilot, clip, reads):
    check(isinstance(answer, dict) and set(answer) == {"clip","pilot","words"}
          and answer["clip"] == clip and answer["pilot"] == pilot
          and isinstance(answer["words"], list), "invalid answer or identity")
    end = 0
    used = set()
    for word in answer["words"]:
        check(isinstance(word, dict) and set(word) == {"w","t0","t1","sure","trace","score"},
              "invalid word fields")
        a, b, traces = word["t0"], word["t1"], word["trace"]
        check(number(a) and number(b) and end <= a < b <= 6 and type(word["sure"]) is bool
              and number(word["score"]), "invalid time, order, certainty or score")
        check(isinstance(traces, list) and traces and all(isinstance(t,str) and t in reads for t in traces)
              and len(set(traces)) == len(traces), "invalid trace")
        for i, trace in enumerate(traces):
            check(any(token["w"] == word["w"] and token["t0"] <= a < b <= token["t1"]
                      for c in reads[trace]["candidates"] if i or c["score"] == word["score"]
                      for token in c["tokens"]), "unsupported word, timing or primary score")
        # Synthetic backend has one source slot per second, even across retries.
        check(int(a) not in used, "reused source token")
        used.add(int(a))
        end = b


def execute(args, answer=None, db=DB):
    if args.op in ("export","selfcheck") or args.backend == "real":
        return real(args, answer)
    pilot, clip, op = args.pilot, args.clip, args.op
    check(clip == "demo", "unknown synthetic clip")
    db.parent.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(db)) as conn, conn:
        conn.execute("BEGIN IMMEDIATE")
        conn.execute("CREATE TABLE IF NOT EXISTS sessions (pilot TEXT, clip TEXT, data TEXT, PRIMARY KEY(pilot,clip))")
        row = conn.execute("SELECT data FROM sessions WHERE pilot=? AND clip=?", (pilot,clip)).fetchone()
        state = json.loads(row[0]) if row else {"reads":{}}
        check("answer" not in state, "submission locked")
        reads = state["reads"]
        result = dict(clip=clip, backend="fake")
        if op == "inspect":
            check("inspected" not in state, "inspect budget exhausted")
            state["inspected"] = True
            result.update(duration=6, fps=25, faces=[dict(id=1, box=[80,40,160,200], movement=.62)])
        elif op == "read":
            check(len(reads)<12, "read budget exhausted")
            trace = "r" + str(len(reads)+1)
            result.update(read(args), trace=trace)
            reads[trace] = result
        else:
            validate(answer, pilot, clip, reads)
            state["answer"] = answer
            result.update(accepted=True, words=len(answer["words"]))
        conn.execute("INSERT OR REPLACE INTO sessions VALUES (?,?,?)", (pilot,clip,json.dumps(state)))
        return result


ROOT = Path("lipreader-data/pilots").resolve()
MANIFEST = "8ddba8739aa1fc0fb854476f233ea9715956048deae8fcf89979e024629332f3"
IDS = tuple(f"t{i:02}" for i in range(1,9))


def crops(clip, steady=False):
    import numpy as np
    check(clip in IDS, "not an allowed clip")
    raw = (ROOT/"frozen.json").read_bytes()
    check(hashlib.sha256(raw).hexdigest() == MANIFEST, "invalid frozen manifest")
    name = clip + ("_steady" if steady else "") + ".npy"
    path = ROOT/"clips"/name
    check(not path.is_symlink(), "unexpected link")
    data = path.read_bytes()
    check(hashlib.sha256(data).hexdigest()==json.loads(raw)[name], "clip hash mismatch")
    x = np.load(io.BytesIO(data), allow_pickle=False)
    check(x.dtype==np.uint8 and x.shape[1:]==(96,96,3) and len(x)>=5, "invalid crops")
    return x


def window(x, start, end, zoom, speed, mirror):
    import pilot_reader
    import run_model
    return pilot_reader.window(run_model.load(), x, start, end, zoom, speed, mirror)


def assign(answer, pilot, clip, reads):
    """Try stronger candidates first, backtracking if a later word needs an earlier match."""
    check(isinstance(answer,dict) and set(answer)<= {"pilot","clip","words","note"}
          and answer.get("pilot")==pilot and answer.get("clip")==clip
          and isinstance(answer.get("note",""),str) and isinstance(answer.get("words"),list),
          "expected clip, pilot, words and optional note")
    options=[]
    for index, item in enumerate(answer["words"],1):
        label=f"word {index}"
        check(isinstance(item,dict) and set(item)=={"w","sure","trace"}
              and isinstance(item["w"],str) and item["w"].strip()
              and type(item["sure"]) is bool, label+": expected w, sure and trace")
        traces=item["trace"]
        check(isinstance(traces,list) and traces and all(isinstance(t,str) and t in reads for t in traces)
              and len(set(traces))==len(traces), label+": missing, repeated or unknown trace")
        hits=[]
        for tr in traces:
            matches={}
            for guess in reads[tr]["candidates"]:
                for token in guess["tokens"]:
                    if token["w"].casefold()==item["w"].casefold():
                        t=token["t"]
                        matches[t]=max(matches.get(t,float("-inf")),guess["score"])
            check(matches, f"{label}: absent from {tr}")
            hits.append(matches)
        choices=[]
        for t, score in sorted(hits[0].items(), key=lambda pair:(-pair[1],pair[0])):
            nearby=[[v for v in h if abs(v-t)<=.400000001] for h in hits[1:]]
            if all(nearby):
                choices.append((t,score,nearby))
        check(choices,label+": no supporting match within 0.4 seconds")
        options.append((item,choices))

    def solve(i, previous, used):
        nonlocal furthest
        if i==len(options):
            return []
        furthest=max(furthest,i)
        item, choices=options[i]
        for t, score, nearby in choices:
            if t<=previous:
                continue
            for other in product(*nearby):
                keys=set(zip(item["trace"],(t,*other)))
                if keys & used:
                    continue
                tail=solve(i+1,t,used|keys)
                if tail is not None:
                    return [dict(item,t=t,score=score)]+tail
        return None

    furthest=0
    result=solve(0,-1,set())
    check(result is not None,f"word {furthest+1}: time order or token reuse")
    return dict(answer,words=result)


def export_answers(conn):
    rows={(p,c):json.loads(raw) for p,c,raw in conn.execute("SELECT pilot,clip,data FROM sessions")}
    check(all("answer" in rows.get((p,c),{}) for p in PILOTS for c in IDS),
          "need all 16 locked answers")
    out={p:{} for p in PILOTS}
    notes={p:{} for p in PILOTS}
    for p in PILOTS:
        for c in IDS:
            ans=rows[p,c]["answer"]
            out[p][c]=ans["words"]
            if ans.get("note"):
                notes[p][c]=ans["note"]
    payload=json.dumps(dict(out,notes=notes),allow_nan=False,indent=2)
    with (ROOT/"answers.json").open("x",encoding="utf-8") as f:
        f.write(payload)
    return {"exported":16}


def real(args, answer):
    db=ROOT/"real.sqlite3"
    with closing(sqlite3.connect(db,timeout=300)) as conn,conn:
        conn.execute("BEGIN IMMEDIATE")
        conn.execute("CREATE TABLE IF NOT EXISTS sessions (pilot TEXT,clip TEXT,data TEXT,PRIMARY KEY(pilot,clip))")
        if args.op=="selfcheck":
            check(not conn.execute("SELECT 1 FROM sessions LIMIT 1").fetchone(),"records not empty")
            check(not (ROOT/"answers.json").exists(),"export exists")
            for clip in IDS:
                x=crops(clip)
                check(x.shape==crops(clip,True).shape,"unmatched pair")
            guesses=window(x,0,len(x)/25,"normal",1,False)
            check(guesses and guesses[0]["tokens"],"reader returned no guesses")
            return dict(files=16,records=0,reader="ok")
        if args.op=="export":
            return export_answers(conn)

        c,p=args.clip,args.pilot
        check(c in IDS,"not an allowed clip")
        records={k:json.loads(d) for k,d in conn.execute("SELECT clip,data FROM sessions WHERE pilot=?",(p,))}
        state=records.get(c,{"reads":{}})
        check("answer" not in state,"submission locked")
        check(all("answer" in records.get(k,{}) for k in IDS[:IDS.index(c)]),"finish earlier clips first")
        reads=state["reads"]
        if args.op=="inspect":
            check("duration" not in state,"inspect budget exhausted")
            state["duration"]=len(crops(c))/25
            result=dict(duration=state["duration"])
        elif args.op=="read":
            check("duration" in state,"inspect first")
            check(len(reads)<12,"read budget exhausted")
            check(args.face==1 and 0<=args.t0<args.t1<=state["duration"],"invalid face or time")
            check(round(args.t1*25)-round(args.t0*25)>=5,"need at least five frames")
            check(reads or (args.t0==0 and args.t1==state["duration"] and args.crop=="normal"
                  and args.speed==1 and not args.mirror and not args.stabilise),"first read must be whole clip at defaults")
            guesses=window(crops(c,args.stabilise),args.t0,args.t1,args.crop,args.speed,args.mirror)
            trace=f"r{len(reads)+1}"
            result=dict(trace=trace,candidates=guesses)
            reads[trace]=result
        else:
            check(reads,"read first")
            state["answer"]=assign(answer,p,c,reads)
            result=dict(accepted=True,words=len(answer["words"]))
        conn.execute("INSERT OR REPLACE INTO sessions VALUES (?,?,?)",(p,c,json.dumps(state,allow_nan=False)))
        return result


class Parser(argparse.ArgumentParser):
    def error(self, message):
        raise ValueError(message)


def parse(argv):
    p = Parser(allow_abbrev=False)
    sub = p.add_subparsers(dest="op", required=True)
    for name in ("export","selfcheck"):
        sub.add_parser(name, allow_abbrev=False)
    for name in ("inspect","submit","read"):
        cmd = sub.add_parser(name, allow_abbrev=False)
        cmd.add_argument("--backend", choices=("fake","real"), default="fake")
        cmd.add_argument("--pilot", choices=PILOTS, required=True)
        cmd.add_argument("--clip", required=True)
    cmd.add_argument("--face", type=int, required=True)
    for name in ("t0","t1"):
        cmd.add_argument("--"+name, type=float, required=True)
    cmd.add_argument("--crop", choices=("normal","tight","wide"), default="normal")
    cmd.add_argument("--speed", type=float, choices=(1,.75), default=1)
    cmd.add_argument("--stabilise", action="store_true")
    cmd.add_argument("--mirror", action="store_true")
    return p.parse_args(argv)


if __name__ == "__main__":
    try:
        args = parse(sys.argv[1:])
        print(json.dumps(execute(args, json.load(sys.stdin) if args.op == "submit" else None)))
    except (ValueError, OSError, sqlite3.Error, RecursionError) as exc:
        print(json.dumps({"error":str(exc)}))
        sys.exit(2)

