import math
import unittest
from itertools import product
from holdout import clip_holdout,word_holdout


def clip(key,p,v,k="speech"):
    return dict(id=key,person=p,value=v,kind=k)


class FoldTests(unittest.TestCase):
    def test_own_values_do_not_set_cutoff(self):
        rows=[clip("1","a",1),clip("2","b",3),clip("3","b",4),
              clip("4","a",2,"silent"),clip("5","b",2,"silent"),clip("6","b",None,"reverse")]
        a=clip_holdout(rows)
        self.assertEqual(a["pooled"]["silent"],dict(hidden=1,total=2))
        self.assertEqual(a["pooled"]["reverse"],dict(hidden=1,total=1))
        self.assertEqual(a["per_person"]["a"]["counts"]["silent"]["hidden"],1)
        self.assertEqual(a["per_person"]["b"]["counts"]["silent"]["hidden"],0)
        rows[0]["value"]=100
        b=clip_holdout(rows)
        self.assertEqual(a["per_person"]["a"]["cutoff"],3)
        self.assertEqual(b["per_person"]["a"]["cutoff"],3)
        self.assertEqual(b["per_person"]["b"]["cutoff"],100)

    def test_word_fold(self):
        rows=[dict(clip=p,person=p,value=v,right=r) for p,v,r in
              [("a",4,True),("b",3,True),("b",None,False),("a",3,False)]]
        result=word_holdout(rows)
        self.assertEqual(result["pooled"],dict(right=dict(hidden=1,total=2),wrong=dict(hidden=1,total=2)))
        rows[1]["value"]=-9
        self.assertEqual(word_holdout(rows)["per_person"]["b"]["cutoff"],4)

    def test_exact_five_percent(self):
        rows=[clip(str(i),"A",i) for i in range(20)]+[clip("x","B",1)]
        self.assertEqual(clip_holdout(rows)["per_person"]["B"]["cutoff"],1)
        rows[0]["value"]=None
        self.assertEqual(clip_holdout(rows)["per_person"]["B"]["train_hidden"],1)
        rows[1]["value"]=None
        with self.assertRaisesRegex(ValueError,"no feasible"):
            clip_holdout(rows)

    def test_brute_force(self):
        for values in product((-2.,0.,1.),repeat=5):
            rows=[clip(str(i),"A",v) for i,v in enumerate(values)]+[clip("x","B",1)]
            expected=max(t for t in values if sum(v<t for v in values)<=2)
            fold=clip_holdout(rows,.4)["per_person"]["B"]
            self.assertEqual(fold["cutoff"],expected)
            self.assertLessEqual(fold["train_hidden"],2)

    def test_invalid(self):
        a=clip("a","A",1)
        for rows in ([a],[a,clip("b","B",math.nan)],[a,clip("a","B",1)],
                     [a,clip("b","B",0,"silent")]):
            with self.assertRaises(ValueError):
                clip_holdout(rows)
