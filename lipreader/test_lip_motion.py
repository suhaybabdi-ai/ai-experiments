import time
import unittest
import cv2
import numpy as np
from lip_motion import lip_motion, _measure, _align


def footage(kind, tone=135, seed=42, n=125):
    rng=np.random.default_rng(seed)
    texture=cv2.resize(rng.normal(0,9,(22,22)).astype(np.float32),(96,96),interpolation=cv2.INTER_CUBIC)
    base=np.clip(tone+texture,0,255).astype(np.uint8)
    for x in (22,74):
        cv2.circle(base,(x,24),5,tone-26,-1)
    out=[]
    for t in range(n):
        f=base.copy()
        speech=kind in ("talking","moving talk")
        gape=round(5+4*np.sin(t*.94)+2*np.sin(t*.53)) if speech else 1
        smile=round(7*t/max(1,n-1)) if kind=="smile" else 0
        cv2.ellipse(f,(48,48),(19+smile,max(2,gape+3)),0,0,360,tone-30,-1)
        cv2.ellipse(f,(48,48),(16+smile,max(1,gape)),0,0,360,tone-55,-1)
        if kind in ("shake","moving talk"):
            m=cv2.getRotationMatrix2D((48,48),rng.uniform(-3,3),rng.uniform(.98,1.02))
            m[:,2]+=rng.uniform(-3,3,2)
            f=cv2.warpAffine(f,m,(96,96),borderMode=cv2.BORDER_REFLECT)
        if kind=="flicker":
            f=np.clip(f.astype(float)*(1+.14*np.sin(t))+15*np.cos(t),0,255).astype(np.uint8)
        if kind=="noise":
            f=np.clip(f+rng.normal(0,7,f.shape),0,255).astype(np.uint8)
        out.append(cv2.cvtColor(f,cv2.COLOR_GRAY2RGB))
    return np.stack(out)


class MotionTest(unittest.TestCase):
    def test_short(self):
        for n in (0,1,2,25):
            self.assertEqual(lip_motion(np.zeros((n,96,96,3),np.uint8)),dict(energy=0,ratio=0,busy=0))
        self.assertGreater(lip_motion(footage("talking",n=2))["energy"],0)

    def test_synthetic(self):
        for tone in (65,200):
            talk=lip_motion(footage("talking",tone))
            for kind in ("still","shake","noise","flicker","smile"):
                result=lip_motion(footage(kind,tone))
                self.assertLess(result["energy"],talk["energy"]*.3,(tone,kind,result))
                self.assertLess(result["busy"],.15,(tone,kind,result))

    def test_flat_skin(self):
        def flat(kind):
            frames=footage(kind)
            frames[(frames[:,:,:,0]!=80)&(frames[:,:,:,0]!=105)]=135
            return np.stack([np.roll(f,i%5,axis=0) for i,f in enumerate(frames)])
        self.assertLess(lip_motion(flat("still"))["busy"],.05)
        self.assertGreater(lip_motion(flat("talking"))["busy"],.5)

    def test_invalid(self):
        with self.assertRaises(ValueError):
            lip_motion(np.zeros((3,96,96),np.uint8))


if __name__=="__main__":
    for kind in ("talking","moving talk","still","shake","noise","flicker","smile"):
        frames=footage(kind)
        raw=_measure(frames,lambda a,b:a)
        start=time.perf_counter()
        result=lip_motion(frames)
        print(kind,round(time.perf_counter()-start,4),round(raw["energy"],3),result)
