"""Characterise seek on deterministic detector outputs, without reading media."""
from contextlib import nullcontext
from unittest.mock import patch
import numpy as np
import crop


def face(x,w=40,score=.9):
    return dict(box=[x,40,w,w],score=score,points=[[x,40]]*4)


def probe(frames,find):
    with patch.object(crop,"_finder",return_value=nullcontext(None)),patch.object(crop,"_find",find):
        return crop.detect(frames,second_look="seek")


def main():
    small=np.zeros((160,240,3),np.uint8)
    # A nearby different face should be rejected.
    out=[[face(50)]]+[[] for _ in range(74)]
    crop._follow(None,[],[])  # empty input terminates
    def neighbour(_,im,left,top):
        return [face(86,score=.61)]
    with patch.object(crop,"_find",neighbour):
        crop._follow(None,[small]*75,out)
    print("zero/low-overlap switch",crop._overlap(face(50),face(86)),sum(bool(row) and row[0]["box"][0]==86 for row in out))

    # Two overlapping high-confidence boxes. Main track normally prefers area.
    pair=[face(50,60,.82),face(58,45,.97)]
    out=probe([small]*5,lambda *args:pair)
    print("sure-only main box",crop.main_track([pair]*5)[0]["box"],crop.main_track(out)[0]["box"])

    # Adding one unrelated weak box sends the sure pair through merge.
    mixed=pair+[face(140,30,.55)]
    out=probe([small]*5,lambda _,im,*args: [] if args else mixed)
    print("mixed main box",crop.main_track([mixed]*5)[0]["box"],crop.main_track(out)[0]["box"])

    # Tiles confirm a face where following fails on every subsequent frame.
    for n in (60,150):
        frames=[np.full_like(small,i) for i in range(n)]
        tiles=set()
        calls=[0]
        def isolated(_,im,*args):
            calls[0]+=1
            if not args:
                return []
            i=int(im[0,0,0])
            if im.shape[0]==88:
                if args==(0,0):
                    tiles.add(i)
                    return [face(20,30,.7)]
                return []
            return [face(20,30)] if i in tiles else []
        rows=probe(frames,isolated)
        print("isolated",n,len(tiles),sum(map(bool,rows)),calls[0])

    for n in (1,25,26,50,51,750):
        frame=np.zeros((540,960,3),np.uint8)
        calls=[0]
        def miss(_,im,*args):
            calls[0]+=1
            return []
        probe([frame]*n,miss)
        print("blank",n,"calls",calls[0])
    for gap in (25,26,50,51):
        ends=small.copy()
        ends[0,0,0]=1
        calls=[0]
        def boundary(_,im,*args):
            if im.shape==small.shape:
                return [face(50)] if im[0,0,0] else []
            if im.shape[0]==round(160*.55):
                calls[0]+=1
            return []
        probe([ends]+[small]*gap+[ends],boundary)
        print("internal gap",gap,"tile calls",calls[0])


if __name__=="__main__":
    main()
