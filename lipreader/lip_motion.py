"""Measure mouth-local change in aligned 25 fps RGB crops. No speech verdict."""
import cv2
import numpy as np

_y, _x = np.ogrid[-48:48, -48:48]
_r = (_x/27)**2 + (_y/15)**2
_LIP = _r <= 1
_SKIN = (_r > 1.5) & (abs(_x)<38) & (abs(_y)<37)
_MASK = (_SKIN*255).astype(np.uint8)


def _translation(a,b):
    # If skin has no anchors, remove the best rigid translation of the whole
    # central patch. Only trust a close match, never a uniform patch.
    patch=a[24:72,16:80]
    if cv2.meanStdDev(patch)[1][0,0]<1:
        return a
    scores=cv2.matchTemplate(b[16:80,8:88],patch,cv2.TM_CCOEFF_NORMED)
    _,confidence,_,(x,y)=cv2.minMaxLoc(scores)
    if confidence < .85:
        return a
    return cv2.warpAffine(a,np.float32([[1,0,x-8],[0,1,y-8]]),(96,96),
                          borderMode=cv2.BORDER_REFLECT_101)


def _align(a, b):
    # Fit motion from surrounding texture only. Flat crops have no reliable anchors.
    pts = cv2.goodFeaturesToTrack(a, 42, .02, 6, mask=_MASK)
    if pts is None or len(pts)<4:
        return _translation(a,b)
    dst, status, err = cv2.calcOpticalFlowPyrLK(a,b,pts,None,winSize=(11,11),maxLevel=1,
        criteria=(cv2.TERM_CRITERIA_COUNT|cv2.TERM_CRITERIA_EPS,10,.03))
    good = (status.ravel()==1) & (err.ravel()<16)
    if good.sum()<4:
        return _translation(a,b)
    m, support = cv2.estimateAffinePartial2D(pts[good],dst[good],
        ransacReprojThreshold=1.2,maxIters=40,refineIters=3)
    if m is None or support.sum()<max(4,good.sum()*.5):
        return _translation(a,b)
    if not (.85 < m[0,0] < 1.15 and abs(m[1,0])<.21):
        return _translation(a,b)
    return cv2.warpAffine(a,m,(96,96),borderMode=cv2.BORDER_REFLECT_101)


def _measure(crops, align):
    if crops.dtype != np.uint8 or crops.shape[1:] != (96,96,3):
        raise ValueError("expected T x 96 x 96 x 3 uint8")
    if len(crops)<2:
        return dict(energy=0., ratio=0., busy=0.)
    grey=[]
    for c in crops:
        g=cv2.cvtColor(c,cv2.COLOR_RGB2GRAY)
        # Remove lighting offset before optical flow, without amplifying flat noise.
        grey.append(cv2.add(cv2.GaussianBlur(g,(5,5),1.2),float(128-cv2.mean(g,mask=_MASK)[0])))
    values=[]
    for a,b in zip(grey,grey[1:]):
        aligned=align(a,b)
        diff=b.astype(np.float32)-aligned
        diff=np.abs(diff-np.median(diff[_SKIN]))
        skin=float(diff[_SKIN].mean())
        lip=float(diff[_LIP].mean())
        excess=max(0.,lip-skin-.35)
        values.append((excess,excess/(skin+1.),excess>max(1.2,skin)))
    v=np.asarray(values)
    return dict(energy=float(np.median(v[:,0])),ratio=float(np.median(v[:,1])),
                busy=float(v[:,2].mean()))


def lip_motion(crops):
    return _measure(crops,_align)
