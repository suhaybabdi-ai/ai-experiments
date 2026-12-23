"""Independent synthetic checks. Run with venv python -B test_attack.py -v."""
import unittest
import av
import tempfile
from pathlib import Path
from fractions import Fraction
import numpy as np

import crop
from synth import scene, video, audit, ids, paint


def marker(rgb, channel=0):
    pixels = rgb.astype(float)
    mask = pixels[:,:,channel] - np.max(np.delete(pixels, channel, axis=2),axis=2) > 90
    y,x = np.where(mask)
    if not len(x):
        raise AssertionError("marker missing")
    return np.array([x.mean(),y.mean()])


def clock_stats(frames, starts):
    # Compare nearest timestamp with the alternative of uniform index spacing.
    t = np.arange(len(frames))/25
    times = np.array(starts, dtype=float)
    actual = ids(frames)
    nearest = abs(t[:,None]-times).min(axis=1)
    uniform = np.minimum(np.rint(t*len(times)/2).astype(int),len(times)-1)
    return (abs(times[actual]-t)-nearest).max(), abs(times[uniform]-t).max()


class Video(unittest.TestCase):
    def setUp(self):
        tmp=tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path=Path(tmp.name)/"cards.mp4"

    def test_clocks(self):
        for rate in (Fraction(30000,1001),30,60):
            for rotation in (0,90,180,270):
                with self.subTest(rate=rate,rotation=rotation):
                    starts=video(self.path,rate,rotation,offset=120000)
                    audit(self.path,starts,rotation)
                    frames,info=crop.load_frames(self.path)
                    self.assertEqual(frames.shape,(50,96,160,3))
                    self.assertEqual(frames.dtype,np.uint8)
                    self.assertTrue((frames[:,12,12,0]>200).all())
                    self.assertTrue((frames[:,-12,-12,1]>200).all())
                    self.assertLess(clock_stats(frames,starts)[0],1e-6)
                    self.assertEqual(info["frames"],50)

    def test_variable(self):
        starts=video(self.path,variable=True,rotation=90)
        audit(self.path,starts,90)
        with av.open(str(self.path)) as container:
            stream=container.streams.video[0]
            self.assertEqual(stream.duration*stream.time_base,2)
        frames,_=crop.load_frames(self.path)
        error,uniform=clock_stats(frames,starts)
        self.assertGreater(uniform,.4)
        self.assertLess(error,1e-6)
        self.assertEqual(len(frames),50)

    def test_duration_boundaries(self):
        for rate,seconds,expected in [(20,2,50),(25,30,750),(25,30.04,None)]:
            with self.subTest(rate=rate, seconds=seconds):
                video(self.path,rate=rate,seconds=seconds)
                with av.open(str(self.path)) as container:
                    stream=container.streams.video[0]
                    self.assertAlmostEqual(float(stream.duration*stream.time_base),seconds)
                if expected is None:
                    with self.assertRaises(ValueError):
                        crop.load_frames(self.path)
                else:
                    self.assertEqual(len(crop.load_frames(self.path)[0]),expected)

    def test_broken(self):
        for data in (b"",b"not a movie"*80):
            self.path.write_bytes(data)
            with self.assertRaises(ValueError):
                crop.load_frames(self.path)

    def test_long(self):
        video(self.path,seconds=31)
        with self.assertRaisesRegex(ValueError,"long|trim|limit"):
            crop.load_frames(self.path)


class Mouth(unittest.TestCase):
    def test_roll(self):
        worst=0
        for angle in (-45,-20,0,25,45):
            for scale in (.7,1,1.25):
                frames,d=scene(4,roll=angle,scale=scale)
                out,_=crop.crop_mouths(frames,d)
                self.assertEqual(out.shape,(4,96,96,3))
                self.assertEqual(out.dtype,np.uint8)
                red,blue=marker(out[2]),marker(out[2],2)
                worst=max(worst,np.linalg.norm(red-48))
                self.assertLess(blue[0],red[0]-5)
                self.assertLess(abs(blue[1]-red[1]),3)
        self.assertLess(worst,1.5)

    def test_absent(self):
        frames,d=scene(4,gap=range(4))
        for bad in (d,d[:-1],[]):
            with self.assertRaises(ValueError):
                crop.crop_mouths(frames,bad)

    def test_gap(self):
        for gap in (range(6,10),range(2,17),range(15),range(10,25)):
            frames,d=scene(gap=gap)
            out,report=crop.crop_mouths(frames,d)
            self.assertEqual(report["found"],(25-len(gap))/25)
            if len(gap)>12:
                self.assertTrue(report["warnings"])
            self.assertLess(np.linalg.norm(marker(out[8])-48),1)

    def test_two(self):
        frames,d=scene(crowd=True,reverse=True,crossing=True)
        for face in (0,1):
            out,r=crop.crop_mouths(frames,d,face)
            self.assertEqual(r["faces"],2)
            for f in out:
                self.assertLess(np.linalg.norm(marker(f,face)-48),1.5)
        with self.assertRaises(ValueError):
            crop.crop_mouths(frames,d,2)

    def test_difficult(self):
        for opts in (dict(profile=True),dict(scale=.22)):
            out,r=crop.crop_mouths(*scene(**opts))
            self.assertTrue(r["warnings"])
        out,r=crop.crop_mouths(*scene(x=2))
        self.assertTrue(any(any(k in msg.lower() for k in ("edge","clip","outside","border","cut","partial")) for msg in r["warnings"]),"clipped mouth needs warning")

    def test_moving_gap(self):
        frames=np.zeros((25,200,320,3),np.uint8)
        d=[]
        for i,f in enumerate(frames):
            face=paint(f,80+i*6,130)
            d.append([] if 8<=i<=11 else [face])
        out,_=crop.crop_mouths(frames,d)
        for i in range(8,12):
            self.assertLess(np.linalg.norm(marker(out[i])-48),1.5)

    def test_crossing(self):
        frames=np.zeros((20,200,320,3),np.uint8)
        d=[[paint(f,65+i*10,125),paint(f,255-i*10,128,second=True)] for i,f in enumerate(frames)]
        out,r=crop.crop_mouths(frames,d,face=0)
        self.assertLess(np.linalg.norm(marker(out[-1])-48),1.5)

    def test_front_roll_not_profile(self):
        _,r=crop.crop_mouths(*scene(5,roll=65))
        self.assertFalse(any("side" in w for w in r["warnings"]))


if __name__=="__main__":
    unittest.main()

