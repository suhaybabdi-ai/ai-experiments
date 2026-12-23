"""Synthetic data only. No model or private fixtures."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from speaker_report import report, diagnostics


def row(text,score=-.85,motion=.5):
    return dict(text=text,per_token=score,motion=motion,warnings=[],seconds=1,error="")


class SpeakerTest(unittest.TestCase):
    def test_pooled_not_mean(self):
        r=report({"x":row("one"),"y":row("a b c d e f g h i")},
                 {"x":"two","y":"a b c d e f g h i"},{"x":"Ada","y":"Ben"})
        self.assertEqual(r["overall"]["wer"],.1)
        self.assertEqual(r["overall"]["worst"],"x")
        self.assertEqual(r["speakers"]["Ben"]["right"],9)
        self.assertEqual(r["speakers"]["Ada"]["sub"],1)
        self.assertEqual(r["page"]["wrong_words_shown"],1)

    def test_failed_and_missing(self):
        r=report({"x":{"error":"bad","text":"should not count"}},{"x":"one two","y":"three"},
                 {"x":"A","y":"A"})
        self.assertEqual(r["failures"],{"x":"bad","y":"missing from run"})
        self.assertEqual(r["overall"]["dele"],3)
        self.assertEqual(r["overall"]["wer"],1)
        self.assertEqual(r["overall"]["invented"],0)
        self.assertEqual(len(r["speakers"]),1)

    def test_empty(self):
        r=report({"a":row(""),"b":row("one two three")},{"a":"some words","b":""},{"a":"A","b":"B"})
        self.assertEqual(r["overall"]["wer"],2.5)
        self.assertIsNone(r["speakers"]["B"]["wer"])
        self.assertIsNone(r["speakers"]["B"]["worst"])
        self.assertEqual(r["clips"][1]["invented_runs"][0]["replaced"],[])
        self.assertEqual(r["overall"]["worst"],"a")

    def test_hidden(self):
        r=report({"a":row("a b",-.851),"b":row("x y z",motion=.499)},
                 {"a":"a c","b":"x y z"},{"a":"A","b":"A"})
        self.assertEqual(r["page"]["right_words_hidden"],4)
        self.assertEqual(r["page"]["wrong_words_shown"],0)
        self.assertEqual(r["overall"]["invented"],1)

    def test_runs_and_numbers(self):
        runs,pairs=diagnostics("13 bad dog here one two three","thirteen good cat here 1 red ball")
        self.assertEqual(pairs,[["13","thirteen"],["one","1"]])
        self.assertEqual(runs[1],dict(words=["1","red","ball"],replaced=["one","two","three"]))
        r=report({"n":row("thirteen")},{"n":"13"},{"n":"Only"})
        self.assertEqual(r["overall"]["digit_cases"],1)
        self.assertEqual(r["overall"]["sub"],1)
        self.assertEqual(diagnostics("a b c","a x y")[0],[])

    def test_silent(self):
        r=report({"a":row("bad made up"),"b":row("more",motion=0),"c":row("")},
                 {},{},["a","b","c","d"])
        self.assertEqual(r["overall"]["clips"],0)
        self.assertEqual(r["silent"][0]["invented"],3)
        self.assertEqual(r["page"]["silent_shown"],2)
        self.assertEqual(r["page"]["silent_inventions"],1)
        self.assertEqual(r["page"]["silent_words_shown"],3)
        self.assertIn("d",r["failures"])

    def test_reject(self):
        for args in [({"oops":row("")},{},{}),({},{"a":"x"},{}),
                     ({},{"a":"x"},{"a":"A"},["a"]),({}, {}, {}, ["a","a"]),
                     ({"a":row("x",float("nan"))},{"a":"x"},{"a":"A"})]:
            with self.assertRaises(ValueError):
                report(*args)

    def test_exhaustive_small_sequences(self):
        from functools import lru_cache
        from itertools import product

        @lru_cache(None)
        def distance(a,b):
            if not a or not b:
                return len(a)+len(b)
            return min(1+distance(a[1:],b),1+distance(a,b[1:]),
                       (a[0]!=b[0])+distance(a[1:],b[1:]))

        samples=[w for n in range(5) for w in product(("a","b"),repeat=n)]
        for a,b in product(samples,repeat=2):
            result=report({"x":row(" ".join(b))},{"x":" ".join(a)},{"x":"A"})
            c=result["overall"]
            self.assertEqual(c["invented"]+c["dele"],distance(a,b))
            self.assertEqual(c["invented"]+c["right"],len(b))
            self.assertEqual(c["right"]+c["dele"]+c["sub"],len(a))
            self.assertEqual(result["page"]["wrong_words_shown"],len(b)-c["right"])

    def test_cli(self):
        with tempfile.TemporaryDirectory() as d:
            paths=[Path(d)/f"{i}.json" for i in range(4)]
            for p,obj in zip(paths,[{"x":row("red blue cat"),"s":row("wrong")},{"x":"a b c"},{"x":"A"}]):
                p.write_text(json.dumps(obj),encoding="utf-8")
            cmd=[sys.executable,"-B",Path(__file__).with_name("speaker_report.py"),
                 *paths[:3],"--silent","s","--json",paths[3]]
            result=subprocess.run(cmd,capture_output=True,text=True,check=True)
            self.assertIn("100.00% (3/3)",result.stdout)
            self.assertIn("replaced 'a b c'",result.stdout)
            self.assertEqual(json.loads(paths[3].read_text())["page"]["all_wrong_words_shown"],4)
            paths[3].write_text("keep")
            self.assertNotEqual(subprocess.run(cmd,capture_output=True).returncode,0)
            self.assertEqual(paths[3].read_text(),"keep")


if __name__=="__main__":
    unittest.main()

