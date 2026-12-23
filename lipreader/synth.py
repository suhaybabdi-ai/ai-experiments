"""Synthetic oracles only. All positions are painted directly in image pixels."""
from fractions import Fraction
from math import cos, sin, radians
from pathlib import Path
import av
import cv2
import numpy as np

CLOCK = Fraction(1, 60000)


def paint(frame, x, y, scale=1., roll=0., second=False, profile=False):
    """Anchor on a known mouth pixel. Rotation is about the mouth itself."""
    a = radians(roll)
    def point(u, v):
        return [round(x+scale*(u*cos(a)-v*sin(a))),
                round(y+scale*(u*sin(a)+v*cos(a)))]
    eyes = [point(-24, -52), point(24, -52)]
    nose = point(0, -25)
    if profile:
        eyes = [point(-10, -52), point(-5, -52)]
        nose = point(32, -25)
    mouth = point(0, 0)
    for p in eyes + [nose]:
        cv2.circle(frame, p, max(1, round(3*scale)), (100,100,100), -1)
    colour = (0,255,0) if second else (255,0,0)
    cv2.line(frame, point(-12,0), point(12,0), colour, max(1, round(6*scale)))
    cv2.circle(frame, point(-18,0), max(1,round(3*scale)), (0,0,255), -1)
    cx, cy = point(0,-30)
    return dict(box=[round(cx-50*scale),round(cy-65*scale),
                     round(100*scale),round(130*scale)], points=eyes+[nose,mouth])


def scene(n=25, gap=(), crowd=False, reverse=False, crossing=False, **kw):
    frames = np.full((n, 200, 320, 3), 24, dtype=np.uint8)
    detections = []
    for i, frame in enumerate(frames):
        dx = 160*i/max(n-1,1) if crossing else 0
        opts = dict(x=80+dx if crowd else 160, y=130)
        opts.update(kw)
        a = paint(frame, **opts)
        faces = [] if i in gap else [a]
        if crowd:
            faces.append(paint(frame, 240-dx, 155, second=True))
        if reverse and i%2:
            faces.reverse()
        detections.append(faces)
    return frames, detections


def card(i):
    # Red top left, green bottom right. Ten binary cells encode frame number.
    frame = np.full((96,160,3), 24, np.uint8)
    frame[:32,:32] = (255,0,0)
    frame[-32:,-32:] = (0,255,0)
    for j in range(10):
        frame[40:56,j*16:(j+1)*16] = 235 if i & (1<<j) else 16
    return frame


def ids(frames):
    cells = frames[:,44:52].reshape(len(frames),8,10,16,3)
    return (cells.mean(axis=(1,3,4)) > 128) @ (1 << np.arange(10))


def video(path, rate=30, rotation=0, variable=False, seconds=2, offset=0):
    """Generate display-upright cards stored sideways, with exact MP4 timestamps."""
    rate = Fraction(rate)
    ticks = 0
    starts = []
    with av.open(str(Path(path)), 'w', format='mp4') as out:
        s = out.add_stream('libx264', rate=rate)
        s.cctx.width, s.cctx.height = (96,160) if rotation%180 else (160,96)
        s.cctx.pix_fmt = 'yuv420p'
        s.cctx.options = {'preset':'ultrafast','crf':'15','bf':'0'}
        s.time_base = s.codec_context.time_base = CLOCK
        s.set_display_rotation(rotation)
        def mux(packet):
            if variable:
                packet.duration = 1000 if packet.pts-offset < seconds*30000 else 3000
            out.mux(packet)
        while ticks*CLOCK < seconds:
            i = len(starts)
            starts.append(ticks*CLOCK)
            image = np.rot90(card(i), -(rotation//90)).copy()
            frame = av.VideoFrame.from_ndarray(image, format='rgb24')
            frame.time_base, frame.pts = CLOCK, ticks+offset
            for packet in s.encode(frame):
                mux(packet)
            ticks += (1000 if ticks < seconds*30000 else 3000) if variable else round(1/rate/CLOCK)
        for packet in s.encode():
            mux(packet)
    return starts


def audit(path, starts, rotation):
    with av.open(str(path)) as container:
        for i, f in enumerate(container.decode(video=0)):
            assert f.rotation%360 == rotation%360
            if not i:
                base = f.pts*f.time_base
            assert abs(f.pts*f.time_base-base-starts[i]) <= CLOCK
            rgb = np.rot90(f.to_ndarray(format="rgb24"),rotation//90)
            assert ids(rgb[None])[0] == i % 1024
        assert i+1 == len(starts)

