import json
import sqlite3
from contextlib import closing
import tempfile
import unittest
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor

from pilot_tools import execute, parse
from score import merge, score_clip, summarise


class PilotTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.db = Path(tmp.name) / "test.sqlite"
        self.word = dict(w="new", t0=3, t1=4, sure=False, score=-.3, trace=["r1"])

    def call(self, op="read", pilot="claude", words=None, opts="--face 1 --t0 0 --t1 6"):
        argv = [op, "--pilot", pilot, "--clip", "demo"]
        if op == "read":
            argv += opts.split()
        return execute(parse(argv), dict(clip="demo", pilot=pilot, words=words), self.db)

    def test_limits(self):
        self.call("inspect")
        self.assertRaises(ValueError, self.call, "inspect")
        for n in range(1, 13):
            self.assertEqual(self.call()["trace"], "r"+str(n))
        self.assertRaises(ValueError, self.call)
        self.assertEqual(self.call(pilot="chatgpt")["trace"], "r1")

    def test_race(self):
        for _ in range(11):
            self.call()
        def attempt(_):
            try:
                return self.call()["trace"]
            except ValueError:
                return "blocked"
        with ThreadPoolExecutor(2) as pool:
            self.assertCountEqual(pool.map(attempt, range(2)), ["r12","blocked"])

    def test_scope(self):
        self.call()
        self.assertRaises(ValueError, self.call, "submit", "chatgpt", [self.word])
        self.call(pilot="chatgpt", opts="--face 1 --t0 0 --t1 1")
        self.assertRaises(ValueError, self.call, "submit", "chatgpt", [self.word])
        self.assertEqual(self.call("submit","chatgpt",[])["words"],0)

    def test_trace_and_lock(self):
        self.assertEqual(len(self.call()["candidates"]),5)
        self.call(opts="--face 1 --t0 1 --t1 5 --crop tight --stabilise --speed 0.75")
        for bad in [dict(w="invented"),dict(score=-.1),dict(t0=2),dict(trace=["r1","r3"]),
                    dict(trace=[]),dict(sure=1),dict(score=float("nan")),dict(w="new bag")]:
            self.assertRaises(ValueError,self.call,"submit","claude",[self.word | bad])
        self.assertRaises(ValueError,self.call,"submit","claude",
                          [self.word | dict(t1=3.5),self.word | dict(t0=3.5)])
        words=[self.word | dict(trace=["r1","r2"])]
        self.call("submit",words=words)
        self.assertRaises(ValueError,self.call)
        self.assertRaises(ValueError,self.call,"submit","claude",[])
        with closing(sqlite3.connect(self.db)) as con:
            row=con.execute("SELECT data FROM sessions WHERE pilot='claude' AND clip='demo'").fetchone()
            self.assertEqual(json.loads(row[0])["answer"]["words"],words)

    def test_invalid_reads_free(self):
        for opt in ["--face 2 --t0 0 --t1 4","--face 1 --t0 nan --t1 1","--face 1 --t0 3 --t1 3"]:
            self.assertRaises(ValueError,self.call,opts=opt)
        self.assertEqual(self.call()["trace"],"r1")

    def test_numeric_tie(self):
        a=self.word | dict(trace=["r10"])
        b=self.word | dict(w="blue",trace=["r2"])
        self.assertEqual(merge([a],[b])[0]["w"],"blue")
        self.assertEqual(merge([self.word],[b | dict(trace=["r1"])])[0]["w"],"new")

    def test_confidence(self):
        m=merge([self.word],[self.word])
        self.assertTrue(m[0]["agreed"])
        self.assertFalse(m[0]["sure"])
        self.assertEqual(summarise([score_clip("blue",m)])["sure_share"],0)
        sure=self.word | dict(sure=True)
        self.assertTrue(merge([sure],[sure])[0]["sure"])


import hashlib
from unittest.mock import patch
import pilot_tools as tools
import numpy as np


class RealContract(unittest.TestCase):
    def setUp(self):
        tmp=tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root=Path(tmp.name)
        folder=self.root/"clips"
        folder.mkdir()
        hashes={}
        for c in tools.IDS:
            for suffix in ("","_steady"):
                f=folder/(c+suffix+".npy")
                np.save(f,np.full((25,96,96,3),int(bool(suffix)),dtype=np.uint8))
                hashes[f.name]=hashlib.sha256(f.read_bytes()).hexdigest()
        raw=json.dumps(hashes).encode()
        (self.root/"frozen.json").write_bytes(raw)
        self.enterContext(patch.object(tools,"ROOT",self.root))
        self.enterContext(patch.object(tools,"MANIFEST",hashlib.sha256(raw).hexdigest()))
        self.reader=self.enterContext(patch.object(tools,"window"))
        self.reader.return_value=[self.guess(-.1,("go",.8)),self.guess(-.3,("go",.2),("now",.5))]
        self.word=dict(w="go",sure=True,trace=["r1"])

    def guess(self,score,*pairs):
        return dict(score=score,text=" ".join(w for w,t in pairs),
                    tokens=[dict(w=w,t=t,low=-.5) for w,t in pairs])

    def call(self,op="read",clip="t01",pilot="claude",words=None,opts=""):
        argv=f"{op} --backend real --pilot {pilot} --clip {clip}"
        if op=="read":
            argv+=" --face 1 --t0 0 --t1 1 "+opts
        return execute(parse(argv.split()),dict(clip=clip,pilot=pilot,words=words,note="practice"))

    def test_check_and_hash(self):
        self.assertEqual(execute(parse(["selfcheck"])),dict(files=16,records=0,reader="ok"))
        self.assertEqual(self.call("inspect"),{"duration":1})
        with self.assertRaisesRegex(ValueError,"not empty"):
            execute(parse(["selfcheck"]))
        (self.root/"clips/t01.npy").write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError,"hash"):
            self.call()
        with self.assertRaises(ValueError):
            self.call("inspect","../t01")
        (self.root/"frozen.json").write_bytes(b"{}")
        with self.assertRaisesRegex(ValueError,"manifest"):
            self.call()

    def test_prompt_and_retry(self):
        self.assertRaises(ValueError,self.call)
        self.assertRaises(ValueError,self.call,"inspect","t02")
        self.call("inspect")
        self.assertRaises(ValueError,self.call,"inspect")
        self.assertRaises(ValueError,self.call,opts="--mirror")
        self.assertEqual(self.call()["trace"],"r1")
        self.call(opts="--mirror --stabilise --crop tight --speed 0.75")
        args=self.reader.call_args.args
        self.assertEqual(args[0].max(),1)
        self.assertEqual(args[1:],(0,1,"tight",.75,True))
        for changes in (dict(w="missing"),dict(trace=["r3"]),dict(t=.2),dict(score=.1)):
            with self.assertRaisesRegex(ValueError,"word 1"):
                self.call("submit",words=[self.word|changes])
        self.assertTrue(self.call("submit",words=[self.word])["accepted"])
        self.assertRaises(ValueError,self.call,"submit",words=[])
        self.assertRaises(ValueError,self.call)
        self.call("inspect",pilot="chatgpt")
        self.assertEqual(self.call(pilot="chatgpt")["trace"],"r1")

    def test_time_support(self):
        self.call("inspect")
        self.call()
        self.reader.return_value=[self.guess(-.1,("go",.61))]
        self.call()
        seq=[self.word|dict(trace=["r1","r2"]),self.word|dict(w="now")]
        with self.assertRaisesRegex(ValueError,"word 2"):
            self.call("submit",words=seq)
        self.reader.return_value=[self.guess(-.1,("go",.60))]
        self.call()
        seq[0]["trace"][1]="r3"
        with self.assertRaisesRegex(ValueError,"reuse"):
            self.call("submit",words=[seq[0],seq[0]])
        self.call("submit",words=seq)
        with closing(sqlite3.connect(self.root/"real.sqlite3")) as conn:
            words=json.loads(conn.execute("SELECT data FROM sessions").fetchone()[0])["answer"]["words"]
        self.assertEqual([(w["t"],w["score"]) for w in words],[(.2,-.3),(.5,-.3)])

    def test_prompt_subprocess(self):
        import subprocess
        import sys
        # Exercise the actual CLI and stdin across processes in a sandboxed copy.
        src=Path(tools.__file__).read_text()
        src=src.replace('ROOT = Path("lipreader-data/pilots").resolve()',
                        'ROOT = Path(__file__).parent')
        start=src.index("MANIFEST = ")
        src=src[:start]+"MANIFEST = "+repr(tools.MANIFEST)+src[src.index("\n",start):]
        start=src.index("    import pilot_reader")
        src=src[:start]+"    return "+repr(self.reader.return_value)+src[src.index("\ndef assign",start):]
        (self.root/"pilot_tools.py").write_text(src)
        def cli(command,body=None):
            args=[sys.executable,"-B","pilot_tools.py",*command.split()]
            proc=subprocess.run(args,cwd=self.root,input=json.dumps(body),text=True,
                                capture_output=True,check=True)
            return json.loads(proc.stdout)
        self.assertEqual(cli("selfcheck")["records"],0)
        seconds=cli("inspect --backend real --pilot chatgpt --clip t01")["duration"]
        result=cli(f"read --backend real --pilot chatgpt --clip t01 --face 1 --t0 0 --t1 {seconds}")
        self.assertEqual(result["trace"],"r1")
        accepted=cli("submit --backend real --pilot chatgpt --clip t01",
                     dict(pilot="chatgpt",clip="t01",words=[self.word]))
        self.assertTrue(accepted["accepted"])

    def test_race_real(self):
        self.call("inspect")
        for _ in range(11):
            self.call()
        def race(i):
            try:
                return self.call()["trace"]
            except ValueError as exc:
                return str(exc)
        with ThreadPoolExecutor(2) as pool:
            self.assertCountEqual(pool.map(race,[0,1]),["r12","read budget exhausted"])

    def test_export_real(self):
        out=self.root/"answers.json"
        for pilot in tools.PILOTS:
            for c in tools.IDS:
                self.call("inspect",c,pilot)
                self.call("read",c,pilot)
                if c=="t08" and pilot=="chatgpt":
                    self.assertRaises(ValueError,execute,parse(["export"]))
                    self.assertFalse(out.exists())
                self.call("submit",c,pilot,[self.word] if c!="t02" else [])
        execute(parse(["export"]))
        data=json.loads(out.read_text())
        self.assertEqual(data["chatgpt"]["t02"],[])
        self.assertEqual(data["claude"]["t08"][0]["t"],.8)
        both=merge(data["claude"]["t01"],data["chatgpt"]["t01"])
        self.assertEqual(score_clip("go",both)["right"],1)
        self.assertRaises(FileExistsError,execute,parse(["export"]))


if __name__=="__main__":
    unittest.main()
