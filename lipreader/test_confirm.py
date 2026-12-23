"""Invented inputs only. Independent exhaustive oracle enumerates subsequences."""
from itertools import combinations, product
import unittest
import json
from confirm import confirm, free_ends, rate
import visibility as v


def row(id="a", ref="a b", text="a b", group="N", person="one", **kw):
    data=dict(id=id,ref=ref,text=text,person=person,group=group,kind="speech",
              words=[dict(w=w,low=v.UNSURE_WORD) for w in text.split()],
              short=False,per_token=v.UNSURE_CLIP,motion=v.MIN_MOTION,busy=v.LIPS_STILL)
    return dict(data,**kw)


def oracle(ref,hyp):
    for n in range(min(len(ref),len(hyp)),-1,-1):
        options=[]
        for js in combinations(range(len(hyp)),n):
            for ix in combinations(range(len(ref)),n):
                if all(hyp[j]==ref[i] for j,i in zip(js,ix)):
                    options.append(tuple(zip(js,ix)))
        if options:
            return {j for j,i in min(options)}


class Check(unittest.TestCase):
    def test_exhaustive(self):
        strings=[s for n in range(5) for s in product("ab",repeat=n)]
        for a,b in product(strings,repeat=2):
            self.assertEqual(free_ends(a,b),oracle(a,b),(a,b))

    def test_free(self):
        self.assertEqual(free_ends("xabcy","abc"),{0,1,2})
        self.assertEqual(free_ends("xy","xxxxxy"),{0,5})
        self.assertEqual(free_ends("aab","aba"),{0,1})
        for a,b in [("",""),("","x"),("ab",""),("xy","ab")]:
            self.assertEqual(free_ends(a,b),set())

    def test_tied_marks(self):
        r=row(ref="a",text="a a")
        r["words"][1]["low"]-=.01
        n=confirm([r])["N"]
        self.assertEqual((n["right"]["marked"],n["wrong"]["marked"]),(0,1))
        k=confirm([dict(r,group="K")])["K"]
        self.assertEqual((k["right"]["marked"],k["wrong"]["marked"]),(1,0))

    def test_empty(self):
        result=confirm([row(text="")])
        self.assertEqual(result["N"]["rules"],dict.fromkeys("123"))
        self.assertIsNone(result["N"]["wrong"]["marked_rate"]["wilson95"])
        json.dumps(result,allow_nan=False)

    def test_bands(self):
        a=row(text="a b")
        b=row("b",text="x y z w",per_token=v.UNSURE_CLIP-.001,person="two")
        b["words"][2]["low"]-=.01
        result=confirm([a,b,row("c",text="x",per_token=v.MIN_SCORE-.01)])["N"]
        self.assertEqual(result["wrong"]["shown"],4)
        self.assertEqual(result["per_person"]["two"]["wrong"]["marked"],1)
        self.assertEqual(result["speech"]["older_hidden"]["n"],1)
        self.assertEqual(result["rules"],{"1":True,"2":None,"3":True})
        b["words"][2]["low"]=v.UNSURE_WORD
        self.assertFalse(confirm([a,b])["N"]["rules"]["1"])
        self.assertFalse(confirm([a,dict(b,text="a b",words=a["words"])])["N"]["rules"]["3"])

    def test_silence_and_short(self):
        q=row("q",group="Q",kind="silent",ref=None,text="",busy=0,per_token=None)
        samples=[row(str(i)) for i in range(20)]
        samples += [dict(r,short=True,ref=None) for r in samples]
        samples[20]["busy"]=0
        n=confirm(samples+[q])["N"]
        self.assertTrue(n["rules"]["2"])
        self.assertEqual(n["right"]["shown"],40)
        self.assertEqual(n["short"]["still"]["n"],1)
        self.assertFalse(confirm(samples+[dict(q,busy=1,per_token=-2)])["N"]["rules"]["2"])
        samples[21]["busy"]=0
        self.assertFalse(confirm(samples+[q])["N"]["rules"]["2"])
        self.assertEqual(confirm([row(group="U",ref=None)])["U"]["right"]["shown"],0)

    def test_malformed(self):
        for rows in ([row(),row()],[row(words=[])],[row(motion=float("nan"))],[row(ref="")]):
            with self.assertRaises(ValueError):
                confirm(rows)

    def test_right_mark_limit(self):
        ref=" ".join(["a"]*20)
        r=row(ref=ref,text=ref+" x")
        r["words"][-1]["low"]-=.01
        r["words"][1]["low"]-=.01
        self.assertTrue(confirm([r])["N"]["rules"]["1"])
        r["words"][2]["low"]-=.01
        self.assertFalse(confirm([r])["N"]["rules"]["1"])

    def test_range(self):
        self.assertAlmostEqual(rate(0,10)["wilson95"][1],.27753,places=4)
        self.assertAlmostEqual(rate(10,10)["wilson95"][0],.72247,places=4)
        self.assertEqual(rate(0,10)["wilson95"][0],0)


if __name__=="__main__":
    unittest.main()
