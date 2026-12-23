"""Tests on made-up text. Run: py -m unittest test_score -v"""
import unittest

from score import align, merge, score_clip, summarise, tokens


def w(word, sure=False, score=-1.0, trace="r1"):
    return {"w": word, "sure": sure, "score": score, "trace": [trace]}


def words(text, **kw):
    return [w(t, **kw) for t in text.split()]


class Scoring(unittest.TestCase):
    def check(self, ref, hyp, right, sub, dele, ins):
        got = score_clip(ref, words(hyp))
        self.assertEqual((got["right"], got["sub"], got["dele"], got["ins"]),
                         (right, sub, dele, ins))

    def test_counts(self):
        self.check("the cat sat down", "the cat sat down", 4, 0, 0, 0)
        self.check("the cat sat down", "the bat sat down", 3, 1, 0, 0)
        self.check("the cat sat down", "the sat down", 3, 0, 1, 0)
        self.check("the cat sat down", "the black cat sat down", 4, 0, 0, 1)
        self.check("the cat sat down", "", 0, 0, 4, 0)

    def test_normalising(self):
        self.assertEqual(tokens("Don\u2019t stop, twenty-one!"), ["don't", "stop", "twenty", "one"])
        self.check("Hello, World.", "hello world", 2, 0, 0, 0)

    def test_pooled_wer(self):
        total = summarise([score_clip("a b c d e f g h", words("a b c d e f g h")),
                           score_clip("x y", words("q r"))])
        self.assertEqual(total["wer"], 0.2)   # 2 errors in 10 words, not the 0.5 clip average
        self.assertEqual(total["words_right"], 0.8)

    def test_wer_can_pass_one(self):
        self.assertEqual(summarise([score_clip("yes", words("no no no"))])["wer"], 3.0)

    def test_alignment_keeps_every_item(self):
        pairs = align(list("kitten"), list("sitting"))
        self.assertEqual([i for i, _ in pairs if i is not None], list(range(6)))
        self.assertEqual([j for _, j in pairs if j is not None], list(range(7)))


class Merging(unittest.TestCase):
    def test_agreement_and_score(self):
        got = merge([w("pay"), w("me", score=-2.0, trace="r2")],
                    [w("pay"), w("be", score=-0.5, trace="r7")])
        self.assertEqual(got[0], {"w": "pay", "agreed": True, "sure": False})
        self.assertEqual(got[1], {"w": "be", "agreed": False, "sure": False, "other": "me"})

    def test_tie_takes_earlier_trace_either_order(self):
        one, two = [w("mat", trace="r2")], [w("bat", trace="r1")]
        self.assertEqual(merge(one, two)[0]["w"], "bat")
        self.assertEqual(merge(two, one)[0]["w"], "bat")

    def test_word_against_gap(self):
        base = words("go now")
        kept = merge(base + [w("please", sure=True)], base)
        self.assertEqual([x["w"] for x in kept], ["go", "now", "please"])
        self.assertFalse(kept[-1]["sure"])
        self.assertEqual([x["w"] for x in merge(base + [w("please")], base)], ["go", "now"])

    def test_agreed_but_wrong_is_counted(self):
        both = words("meet at ate")
        total = summarise([score_clip("meet at eight", merge(both, both))])
        self.assertEqual((total["agreed"], total["agreed_wrong"]), (3, 1))
        self.assertEqual(total["agreed_wrong_rate"], 0.3333)


if __name__ == "__main__":
    unittest.main()

