"""Loopback integration tests using synthetic video and a fake model."""
import base64
from fractions import Fraction
import http.client
import json
from pathlib import Path
import tempfile
import threading
import time
import unittest
from unittest.mock import Mock, patch
import visibility

import numpy as np
import server
import synth


class Fake:
    loads = 0
    score = -.85
    still = False
    load_frames = staticmethod(server.crop.load_frames)

    def __init__(self):
        self.gate = threading.Event()
        self.gate.set()

    def load(self):
        self.loads += 1
        return object()

    def detect(self, frames):
        return [None]*len(frames)

    def crop_mouths(self, frames, detections):
        mouths = np.zeros((len(frames),96,96,3),np.uint8)
        if not self.still:
            mouths[1::2,40:56,30:66] = 240
        return mouths, {"found":.98,"warnings":["test"]}

    def read(self, model, crops):
        assert self.gate.wait(5)
        return {"text":"synthetic", "per_token":self.score,
                "words":[{"w":"synthetic","low":-.61}]}


class TestServer(unittest.TestCase):
    def setUp(self):
        tmp=tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root=Path(tmp.name)
        self.upload=root/"temp"
        self.upload.mkdir()
        synth.video(root/"p09.mp4",seconds=Fraction(2,5))
        self.sample=(root/"p09.mp4").read_bytes()
        self.hidden=b"reserved"
        (root/"g03.mp4").write_bytes(self.hidden)
        (root/"p09.mpg").write_bytes(b"wrong extension")
        self.fake=Fake()
        self.http=server.serve(0,clips=root,reader=self.fake,vision=self.fake,tmp=self.upload)
        self.assertEqual(self.http.server_address[0],"127.0.0.1")
        threading.Thread(target=self.http.serve_forever,args=(.02,),daemon=True).start()
        self.addCleanup(self.http.server_close)
        self.addCleanup(self.http.app.pool.shutdown)
        self.addCleanup(self.http.shutdown)
        self.addCleanup(self.fake.gate.set)

    def call(self,path="/api/run",body=None,headers=None,status=200):
        conn=http.client.HTTPConnection(*self.http.server_address,timeout=5)
        if isinstance(body,dict):
            body=json.dumps(body)
            headers={"Content-Type":"application/json",**(headers or {})}
        try:
            conn.request("GET" if body is None else "POST",path,body,headers or {})
            r=conn.getresponse()
            data=r.read()
            self.assertEqual(r.status,status,data[:120])
            self.assertEqual(r.getheader("Cache-Control"),"no-store")
            return json.loads(data)
        finally:
            conn.close()

    def wait(self,job):
        for _ in range(250):
            d=self.call("/api/job/"+job["job"])
            if d["state"] in ("done","error"):
                return d
            time.sleep(.01)
        self.fail("timeout")

    def test_practice_only(self):
        self.assertEqual(self.call("/api/clips"),[{"id":"p09","seconds":.4}])
        for name in ("g03","../p09","p09.mp4","p11"):
            self.call(body={"clip":name},status=403)
        self.call("/api/job/missing",status=404)
        self.call("/server.py",status=404)
        self.call(body={"clip":"p09"},headers={"Origin":"https://example.org"},status=403)
        self.call("/api/clips",headers={"Host":"example.org"},status=403)

    def test_bytes(self):
        headers={"X-Filename":"../../misleading.mp4"}
        self.assertEqual(self.call(body=self.hidden,headers=headers,status=403)["error"],"test clip")
        self.assertFalse(list(self.upload.iterdir()))
        d=self.wait(self.call(body=self.sample,headers=headers))
        self.assertEqual(d["state"],"done",d["error"])
        self.assertTrue(d["readable"])
        self.assertAlmostEqual(d["motion"],240*16*36/88**2)
        self.assertEqual(d["warnings"],["test"])
        raw=base64.b64decode(d["preview"].split(",")[1])
        strip=server.cv2.imdecode(np.frombuffer(raw,np.uint8),1)
        self.assertEqual(strip.shape,(96,768,3))
        self.assertFalse(list(self.upload.iterdir()))

    def test_broken(self):
        for body in (b"damaged",b"",b"#EXTM3U\n#EXT-X-TARGETDURATION:3\n"):
            d=self.wait(self.call(body=body,headers={"X-Filename":"a.mov"}))
            self.assertEqual(d["state"],"error")
            self.assertEqual(d["step"],"finding face")
            self.assertTrue(d["error"])
            self.assertFalse(list(self.upload.iterdir()))

    def test_busy_and_reuse(self):
        self.fake.gate.clear()
        job=self.call(body={"clip":"p09"})
        pending=self.call("/api/job/"+job["job"])
        self.assertEqual((pending["verdict"],pending["words"]),("",[]))
        self.call(body={"clip":"p09"},status=409)
        self.fake.gate.set()
        self.assertEqual(self.wait(job)["state"],"done")
        self.fake.score=-.851
        d=self.wait(self.call(body={"clip":"p09"}))
        self.assertFalse(d["readable"])
        self.assertEqual(d["text"],"synthetic")
        self.fake.score=-.2
        self.fake.still=True
        d=self.wait(self.call(body={"clip":"p09"}))
        self.assertFalse(d["readable"])
        self.assertEqual(d["motion"],0)
        self.assertEqual(self.fake.loads,1)
        self.call("/api/job/"+job["job"],status=404)

    def test_limits(self):
        self.call(body=b"",headers={"Content-Length":str(server.LIMIT+1),"X-Filename":"big"},status=413)
        self.call(body=b"{",headers={"Content-Type":"application/json"},status=400)
        self.call(body=b"bad",status=415)
        self.fake.load_frames=lambda path: (_ for _ in ()).throw(ValueError("clip is longer than 30 seconds; trim it first"))
        self.assertIn("30 seconds",self.wait(self.call(body={"clip":"p09"}))["error"])

    def test_fast_error_steps(self):
        def fail(*args):
            raise ValueError("synthetic failure")
        for name,step in (("load","loading model"),("detect","finding face"),
                          ("crop_mouths","cropping"),("read","reading")):
            with self.subTest(step=step):
                original=getattr(self.fake,name)
                setattr(self.fake,name,fail)
                result=self.wait(self.call(body={"clip":"p09"}))
                self.assertEqual((result["state"],result["step"]),("error",step))
                setattr(self.fake,name,original)
        self.assertNotIn("step",self.wait(self.call(body={"clip":"p09"})))

    def test_thresholds(self):
        for score,motion,expected in [
            (-1,0,"unreadable"),(-.85,.5,"unsure"),(-.35,.5,"read"),
            (-.35000001,1,"unsure"),(-.8500001,1,"unreadable"),
            (0,.499999,"unreadable")]:
            self.assertEqual(visibility.verdict(score,motion),expected)

    def test_low_motion_runs_reader_without_guess_leak(self):
        reader=Mock(wraps=self.fake)
        self.http.app.reader=reader
        self.fake.still=True
        for length in (12,1):
            self.fake.load_frames=lambda path: (np.zeros((length,96,96,3),np.uint8),{})
            d=self.wait(self.call(body={"clip":"p09"}))
            for key,value in dict(state="done",verdict="unreadable",text="",words=[],
                                  per_token=self.fake.score,readable=False,guess_hidden=True,
                                  reason="Too little movement").items():
                self.assertEqual(d[key],value)
            self.assertNotIn("synthetic",json.dumps(d))
        reader.load.assert_called_once()
        self.assertEqual(reader.read.call_count,2)

    def test_hide_only_when_both_checks_fail(self):
        for score,busy,hidden in [(-1,.129999,True),(-1,.13,False),(-.2,0,False),(-.6,0,False)]:
            self.fake.score=score
            with patch.object(server,"lip_motion",return_value={"busy":busy}):
                d=self.wait(self.call(body={"clip":"p09"}))
            self.assertEqual(d["state"],"done")
            self.assertEqual(d["guess_hidden"],hidden)
            self.assertEqual(d["text"],"" if hidden else "synthetic")
            self.assertEqual(bool(d["words"]),not hidden)

    def test_face_limit(self):
        original=self.fake.crop_mouths
        def faces(*args):
            mouths,report=original(*args)
            return mouths,dict(report,found=found)
        self.fake.crop_mouths=faces
        for found,score,expected in [(.6,-.2,"read"),(.599,-.2,"unsure"),
                                    (.599,-1,"unreadable"),(.599,-.6,"unsure")]:
            self.fake.score=score
            d=self.wait(self.call(body={"clip":"p09"}))
            self.assertEqual(d["verdict"],expected)
            self.assertEqual(d["readable"],expected!="unreadable")

    def test_api_verdicts(self):
        for score,expected in [(-.35,"read"),(-.85,"unsure"),(-.851,"unreadable")]:
            self.fake.score=score
            d=self.wait(self.call(body={"clip":"p09"}))
            self.assertEqual(d["verdict"],expected)
            self.assertEqual(d["readable"],expected!="unreadable")
            self.assertEqual(d["words"],[{"w":"synthetic","unsure":True}])

    def test_word_precision_and_legacy(self):
        answer=dict(text="one two",per_token=-.2)
        self.fake.read=lambda *args:answer
        def read():
            return self.wait(self.call(body={"clip":"p09"}))
        d=read()
        self.assertEqual((d["text"],d["words"]),("one two",[]))
        answer["words"]=[dict(w="one",low=-.594),dict(w="two",low=-.59400001)]
        self.assertEqual(read()["words"],[dict(w="one",unsure=False),dict(w="two",unsure=True)])
        for invalid in (float("nan"),float("inf"),-float("inf")):
            answer["words"][1]["low"]=invalid
            d=read()
            self.assertEqual((d["state"],d["step"],d["verdict"],d["words"],d["text"]),
                             ("error","reading","",[],""))

    def test_motion(self):
        a=np.full((3,96,96,3),255,np.uint8)
        a[1,4:48,4:92]=254
        a[1,:4]=0
        self.assertEqual(server.measure(a),.5)


if __name__=="__main__":
    unittest.main()


