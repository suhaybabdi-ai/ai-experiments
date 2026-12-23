"""Video to the mouth crops the model reads.

py -B crop.py VIDEO [OUT.npy] [--face N]     (set LIPREADER_ROOT first, see README)

Geometry follows auto_avsr's mediapipe video_process.py (Apache 2.0, Imperial College London):
four face points are fitted to the same mean face and a 96x96 square is cut at the mouth.
Rewritten here without skimage, with face tracking and warnings.
"""
import argparse
import os
import json
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(os.environ.get("LIPREADER_ROOT", "lipreader-data")).resolve()
MEAN_FACE = ROOT / "code/preparation/detectors/mediapipe/20words_mean_face.npy"
FINDER = ROOT / "model/blaze_face_short_range.tflite"
FPS = 25
MAX_SECONDS = 30
MAX_SIDE = 960
SIZE = 96
WINDOW = 6  # frames each side, as upstream (window_margin 12)
POSITION_WINDOWS = (8, 6, 4, 2)  # "steady" only; widest first, narrower when the head moves fast
FIT_LIMIT = 1.8  # a curve may miss the points by this many times the detector noise
SHOT_CHANGE = 0.45  # share of picture colours that moved within half a second
TURNED_EYES = 0.36  # eye distance / face width below this means a turned head; thin evidence, two clips of one man


# ---------- video ----------

def load_frames(path, max_seconds=MAX_SECONDS):
    """(T,H,W,3) RGB uint8 at 25 fps, upright, picked by timestamp so variable rate works."""
    import av

    frames, times_seen, shape, end = [], [], None, 0.0
    try:
        with av.open(str(path)) as container:
            if not container.streams.video:
                raise ValueError("no video in this file")
            stream = container.streams.video[0]
            rate = float(stream.average_rate or FPS)
            start = previous = None
            for index, frame in enumerate(container.decode(stream)):
                time = float(frame.pts * frame.time_base) if frame.pts is not None else index / rate
                start = time if start is None else start
                time -= start
                shown = float(frame.duration * frame.time_base) if getattr(frame, "duration", None) else 1 / rate
                end = time + shown
                if end > max_seconds + 0.02:
                    raise ValueError(f"clip is longer than {max_seconds} seconds; trim it first")
                image = upright(frame)
                if shape is None:
                    shape = image.shape
                elif image.shape != shape:
                    image = cv2.resize(image, (shape[1], shape[0]))
                # Each 25 fps slot takes whichever source frame is nearest in time.
                while len(frames) / FPS <= time:
                    slot = len(frames) / FPS
                    near = previous is not None and slot - previous[0] <= time - slot
                    frames.append(previous[1] if near else image)
                previous = (time, image)
                times_seen.append(time)
        if previous is not None:
            total = max(1, round(end * FPS))
            frames += [previous[1]] * (total - len(frames))
            del frames[total:]
    except ValueError:
        raise
    except Exception as exc:  # av raises many types for broken files
        raise ValueError(f"cannot read this video: {exc}") from exc
    if not frames:
        raise ValueError("no frames in this video")
    span = times_seen[-1] - times_seen[0]
    info = dict(source_fps=round((len(times_seen) - 1) / span, 2) if span else None,
                frames=len(frames), seconds=round(len(frames) / FPS, 2),
                size=[shape[1], shape[0]])
    return np.stack(frames), info


def upright(frame):
    """RGB image turned the way the phone meant it, long side at most MAX_SIDE."""
    image = frame.to_ndarray(format="rgb24")
    turns = round((getattr(frame, "rotation", 0) or 0) / 90) % 4  # anticlockwise quarter turns
    if turns:
        image = np.ascontiguousarray(np.rot90(image, turns))
    scale = MAX_SIDE / max(image.shape[:2])
    if scale < 1:
        image = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    return image


# ---------- faces ----------

SURE = 0.8      # a first-look face below this is checked with a closer look ("zoom") or a tile search ("tiles")
CLOSER = 0.6    # a face from the closer look must score at least this
SPAN = 2.5      # closer-look window, in face widths
NEAR = FPS      # a frame with no face borrows the place of a face found up to this many frames away
SEED_EVERY = 6  # "seek": tile search on every sixth frame of a long stretch with no face
SECOND_LOOK = None  # default for detect(); set after the 22 December comparison in COMPARISON.md
_DEFAULT = object()


def _finder():
    from mediapipe.tasks import python as tasks
    from mediapipe.tasks.python import vision

    options = vision.FaceDetectorOptions(
        base_options=tasks.BaseOptions(model_asset_buffer=FINDER.read_bytes()),
        min_detection_confidence=0.5)
    return vision.FaceDetector.create_from_options(options)


def _find(finder, image, left=0.0, top=0.0):
    """Faces in image (any part of a frame), in frame pixels. Keypoints: right eye, left eye, nose, mouth."""
    import mediapipe as mp

    height, width = image.shape[:2]
    faces = []
    for found in finder.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(image))).detections:
        box = found.bounding_box
        faces.append(dict(box=[left + box.origin_x, top + box.origin_y, box.width, box.height],
                          points=[[left + p.x * width, top + p.y * height] for p in found.keypoints[:4]],
                          score=float(found.categories[0].score)))
    return faces


def _window(frame, box, span=SPAN):
    """Square around a face box, span face widths across, kept inside the frame where possible."""
    height, width = frame.shape[:2]
    side = int(round(min(max(box[2], box[3]) * span, height, width)))
    cx, cy = box[0] + box[2] / 2, box[1] + box[3] / 2
    left = int(round(min(max(cx - side / 2, 0), width - side)))
    top = int(round(min(max(cy - side / 2, 0), height - side)))
    return frame[top:top + side, left:left + side], left, top


def _overlap(a, b):
    ax, ay, aw, ah = a["box"]
    bx, by, bw, bh = b["box"]
    inner = max(0, min(ax + aw, bx + bw) - max(ax, bx)) * max(0, min(ay + ah, by + bh) - max(ay, by))
    return inner / (aw * ah + bw * bh - inner) if inner else 0.0


def _merge(faces):
    """One face per place: the higher score wins where two boxes overlap by more than 30%."""
    kept = []
    for face in sorted(faces, key=lambda f: -f["score"]):
        if all(_overlap(face, k) <= 0.3 for k in kept):
            kept.append(face)
    return kept


def _tiles(frame):
    """Overlapping squares a little over half the picture's short side, half a square apart."""
    height, width = frame.shape[:2]
    side = int(round(min(height, width) * 0.55))
    step = max(1, side // 2)
    xs = sorted(set(list(range(0, width - side + 1, step)) + [width - side]))
    ys = sorted(set(list(range(0, height - side + 1, step)) + [height - side]))
    return [(frame[y:y + side, x:x + side], x, y) for y in ys for x in xs]


def _same_place(new, old):
    """The closer look found the face it was looking for: centre within half a face width, size within a third."""
    width = old["box"][2]
    shift = np.linalg.norm(centre(new) - centre(old))
    return shift <= 0.5 * width and 0.75 <= new["box"][2] / width <= 1.33


def _follow(finder, frames, out):
    """Fill frames with no face by a closer look where a face was in the nearest frame that has one.

    Repeats, so a face is followed step by step into a stretch the first look missed. Only a face found
    in the same place as the one followed is kept. Changes out in place.
    """
    import bisect

    tried = set()
    while True:
        have = [i for i, faces in enumerate(out) if faces]
        if not have:
            return
        todo = []
        for i, faces in enumerate(out):
            if faces or i in tried:
                continue
            k = bisect.bisect_left(have, i)
            near = min((j for j in have[max(0, k - 1):k + 1]), key=lambda j: (abs(j - i), j))
            if abs(near - i) <= NEAR:
                todo.append((i, near))
        if not todo:
            return
        for i, near in todo:
            tried.add(i)
            found = [g for f in out[near] for g in _find(finder, *_window(frames[i], f["box"]))
                     if g["score"] >= CLOSER and _same_place(g, f)]
            out[i] = _merge(found)


def detect(frames, second_look=_DEFAULT):
    """Per frame: list of {"box": [x,y,w,h], "points": 4x2, "score"} (right eye, left eye, nose, mouth).

    second_look None: the first look only, as before 22 December.
    "zoom": a face scoring below SURE is replaced by what a closer look around it finds (and dropped if
    nothing is found there); a frame with no face gets a closer look where a face was in nearby frames.
    "tiles": a frame with no face scoring SURE or more is searched again as enlarged tiles; unsure
    first-look faces are kept only where a tile finds a face.
    "seek": zoom; then, where more than NEAR frames in a row still have no face, every SEED_EVERY-th
    frame is searched as tiles, a tile face is kept only if a closer look centred on it scores SURE or
    more, and zoom follows it from there.
    """
    mode = SECOND_LOOK if second_look is _DEFAULT else second_look
    if mode not in (None, "zoom", "tiles", "seek"):
        raise ValueError(f"unknown second look {mode!r}")
    with _finder() as finder:
        first = [_find(finder, frame) for frame in frames]
        if mode is None:
            return first
        out = []
        for frame, faces in zip(frames, first):
            sure = [f for f in faces if f["score"] >= SURE]
            unsure = [f for f in faces if f["score"] < SURE]
            if sure and not unsure:
                out.append(faces)  # nothing to check: exactly as found
                continue
            if mode in ("zoom", "seek"):
                found = [g for f in unsure for g in _find(finder, *_window(frame, f["box"])) if g["score"] >= CLOSER]
            elif unsure or not sure:
                found = [g for tile in _tiles(frame) for g in _find(finder, *tile) if g["score"] >= CLOSER]
            else:
                found = []
            out.append(_merge(sure + found))
        if mode in ("zoom", "seek"):
            _follow(finder, frames, out)
        if mode == "seek":
            seeded = set()
            while True:
                gaps, start = [], None  # stretches with no face: (first, last)
                for i, faces in enumerate(out + [[1]]):
                    if not faces and start is None:
                        start = i
                    elif faces and start is not None:
                        gaps.append((start, i - 1))
                        start = None
                whole = len(gaps) == 1 and gaps[0] == (0, len(out) - 1)
                long = [(a, b) for a, b in gaps if b - a + 1 > NEAR or whole]
                grew = False
                for a, b in long:
                    for i in range(a, b + 1, SEED_EVERY):
                        if i in seeded:
                            continue
                        seeded.add(i)
                        confirmed = []
                        for face in _merge([g for tile in _tiles(frames[i]) for g in _find(finder, *tile) if g["score"] >= CLOSER]):
                            confirmed += [g for g in _find(finder, *_window(frames[i], face["box"]))
                                          if g["score"] >= SURE and _overlap(g, face) > 0.3]
                        if confirmed:
                            out[i] = _merge(confirmed)
                            grew = True
                            break  # one confirmed face is enough to follow this stretch
                if not grew:
                    break
                _follow(finder, frames, out)
        return out


def centre(face):
    x, y, w, h = face["box"]
    return np.array([x + w / 2, y + h / 2])


def expected(seen, index):
    """Where this person should be now, from how they were moving."""
    known = sorted(seen)
    last = known[-1]
    if len(known) < 2 or index - last > 5:
        return centre(seen[last])
    first = known[-5:][0]
    speed = (centre(seen[last]) - centre(seen[first])) / (last - first)
    return centre(seen[last]) + speed * (index - last)


def track(detections):
    """Join detections into one track per person, largest and longest first.

    A face joins the closest track whose last sighting is within 0.75 face widths,
    however long ago, so a gap does not turn one person into two.
    """
    tracks = []  # each: {frame index: face}
    for index, faces in enumerate(detections):
        pairs = []
        for f, face in enumerate(faces):
            for t, seen in enumerate(tracks):
                last = max(seen)
                gap = np.linalg.norm(centre(face) - expected(seen, index))
                if gap <= 0.75 * max(face["box"][2], seen[last]["box"][2]):
                    pairs.append((gap, f, t))
        used_faces, used_tracks = set(), set()
        for _, f, t in sorted(pairs):
            if f not in used_faces and t not in used_tracks:
                tracks[t][index] = faces[f]
                used_faces.add(f)
                used_tracks.add(t)
        tracks += [{index: face} for f, face in enumerate(faces) if f not in used_faces]
    return sorted(tracks, key=lambda s: -sum(f["box"][2] * f["box"][3] for f in s.values()))


def fill(seen, count):
    """(count,4,2) points; gaps are interpolated, ends held."""
    known = sorted(seen)
    values = np.array([seen[i]["points"] for i in known], dtype=float).reshape(len(known), 8)
    columns = [np.interp(np.arange(count), known, values[:, c]) for c in range(8)]
    return np.stack(columns, axis=1).reshape(count, 4, 2)


# ---------- alignment ----------

def reference_points():
    """Right eye, left eye, nose tip, mouth centre of the mean face, in 256x256."""
    mean = np.load(MEAN_FACE)
    return np.array([mean[a:b].mean(axis=0) for a, b in ((36, 42), (42, 48), (31, 36), (48, 68))])


def fit_lmeds(source, target):
    """Upstream's fit."""
    matrix = cv2.estimateAffinePartial2D(source, target, method=cv2.LMEDS)[0]
    return matrix


def fit_least_squares(source, target):
    """Rotation, scale and shift minimising squared error over all four points."""
    a, b = source - source.mean(axis=0), target - target.mean(axis=0)
    spread = (a ** 2).sum()
    if spread < 1e-9:
        return None
    cos = (a * b).sum() / spread
    sin = (a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]).sum() / spread
    linear = np.array([[cos, -sin], [sin, cos]])
    shift = target.mean(axis=0) - linear @ source.mean(axis=0)
    return np.column_stack([linear, shift])


def window(index, count):
    half = min(WINDOW, index, count - 1 - index)
    return slice(index - half, index + half + 1)


def despike(points):
    """Replace a point that leaps away from its neighbours in time (a detector slip).

    Only very large leaps: tighter limits mistook real head movement for slips.
    """
    out = points.copy()
    face = np.linalg.norm(points[:, 1] - points[:, 0], axis=1).mean()
    for i in range(len(points)):
        around = points[window_around(i, len(points), 2)]
        middle = np.median(around, axis=0)
        spread = np.median(np.abs(around - middle), axis=0)
        jumped = np.abs(points[i] - middle) > np.maximum(6 * spread, 0.45 * face)
        out[i][jumped] = middle[jumped]
    return out


def noise_level(values):
    """Frame-to-frame detector noise, from third differences (which real movement barely has)."""
    if len(values) < 4:
        return np.zeros(values.shape[1])
    return 1.4826 * np.median(np.abs(np.diff(values, 3, axis=0)), axis=0) / np.sqrt(20)


def trend(values, index, noise):
    """Value at index of a curve through the frames around it: smooths without much lag.

    Takes the widest window whose curve still fits to within the noise.
    """
    for half in POSITION_WINDOWS:
        around = window_around(index, len(values), half)
        x = np.arange(around.start, around.stop) - index
        design = np.vander(x, min(2, len(x) - 1) + 1)
        curve = np.linalg.lstsq(design, values[around], rcond=None)[0]
        missed = np.sqrt(((design @ curve - values[around]) ** 2).sum(axis=0) / max(len(x) - 3, 1))
        if np.all(missed <= FIT_LIMIT * noise):
            break
    return curve[-1]


def window_around(index, count, half=WINDOW):
    """A full-width window where possible, one-sided at the ends of the clip."""
    width = min(2 * half + 1, count)
    start = min(max(index - half, 0), count - width)
    return slice(start, start + width)


def transforms(points, method):
    """One 2x3 matrix per frame, mapping the frame onto the 96x96 mouth crop.

    "upstream": smooth the shape over time, take position from this frame, LMEDS fit.
    "least_squares": the same smoothing, least-squares fit.
    "steady": remove single-frame slips, smooth the shape, and smooth the position
    along its own trend so detector noise does not shake the crop.
    """
    target = reference_points()
    fit = fit_lmeds if method == "upstream" else fit_least_squares
    out, previous = [], None
    if method == "steady":
        points = despike(points)
        centres = points.mean(axis=1)
        shapes = points - centres[:, None, :]
        noise = noise_level(centres)
    for i in range(len(points)):
        if method == "steady":
            smooth = shapes[window(i, len(points))].mean(axis=0) + trend(centres, i, noise)
        else:
            smooth = points[window(i, len(points))].mean(axis=0)
            smooth += points[i].mean(axis=0) - smooth.mean(axis=0)
        matrix = fit(smooth, target)
        if matrix is None or not np.isfinite(matrix).all():
            matrix = previous
        if matrix is None:
            raise ValueError("face points are unusable")
        previous = matrix.copy()
        matrix = matrix.copy()
        mouth = matrix[:, :2] @ smooth[3] + matrix[:, 2]
        matrix[:, 2] += SIZE / 2 - mouth
        out.append(matrix)
    return np.array(out)


# ---------- the whole step ----------

def shot_change(frames, lag=FPS // 2):
    """Largest change in the picture's colours across half a second, 0 to 1.

    Movement keeps the same colours in the picture; a cut or fade to another shot does not.
    A change of person against the same background and clothes colours is not caught.
    """
    lag = min(lag, len(frames) - 1)
    if lag < 1:
        return 0.0
    counts = np.stack([cv2.calcHist([f], [0, 1, 2], None, [8, 8, 8], [0, 256] * 3).ravel()
                       for f in frames])
    counts /= counts.sum(axis=1, keepdims=True)
    return float(np.abs(counts[lag:] - counts[:-lag]).sum(axis=1).max() / 2)


def warnings_for(seen, count, others):
    notes = []
    found = len(seen) / count
    if found < 0.6:
        notes.append(f"face found in only {found:.0%} of frames")
    known = sorted(seen)
    longest = max([b - a - 1 for a, b in zip(known, known[1:])] + [known[0], count - 1 - known[-1]])
    if longest > FPS / 2:
        notes.append(f"face missing for {longest / FPS:.1f} seconds in one stretch")
    width = float(np.median([f["box"][2] for f in seen.values()]))
    if width < 80:
        notes.append(f"face is small ({width:.0f} px wide)")
    points = np.array([f["points"] for f in seen.values()], dtype=float)
    eyes = np.linalg.norm(points[:, 1] - points[:, 0], axis=1)
    off = np.abs(points[:, 2, 0] - points[:, :2, 0].mean(axis=1))
    if np.median(eyes / width) < TURNED_EYES or np.median(off / np.maximum(eyes, 1)) > 0.5:
        notes.append("face is turned to the side")
    if others:
        notes.append(f"{others + 1} faces seen; check the chosen one is the speaker")
    return notes


def outside_share(matrix, shape):
    """Share of the crop that falls outside the source picture."""
    inverse = cv2.invertAffineTransform(matrix)
    grid = np.mgrid[0:SIZE:4, 0:SIZE:4].reshape(2, -1).T[:, ::-1] + 2.0
    x, y = (grid @ inverse[:, :2].T + inverse[:, 2]).T
    return float(np.mean((x < 0) | (y < 0) | (x > shape[1] - 1) | (y > shape[0] - 1)))


def people_in(detections):
    """Tracks long enough to be people, largest and longest first. Brief false detections are not people."""
    tracks = track(detections)
    if not tracks:
        raise ValueError("no face found in this clip")
    return [t for t in tracks if len(t) >= max(2, 0.2 * len(detections))] or tracks[:1]


def main_track(detections, face=None):
    """{frame index: face} for the person crop_mouths reads (face 0 by default)."""
    people = people_in(detections)
    chosen = 0 if face is None else face
    if not 0 <= chosen < len(people):
        raise ValueError(f"face must be 0 to {len(people) - 1}")
    return people[chosen]


def crop_mouths(frames, detections, face=None, method="upstream"):
    """(T,96,96,3) crops and a report. face: track number, 0 (default) is the main one."""
    count = len(frames)
    if len(detections) != count or not count:
        raise ValueError("need one detection list per frame")
    people = people_in(detections)
    chosen = 0 if face is None else face
    if not 0 <= chosen < len(people):
        raise ValueError(f"face must be 0 to {len(people) - 1}")
    seen = people[chosen]  # the same object as in people, which the overlap check below relies on
    matrices = transforms(fill(seen, count), method)
    crops = np.stack([cv2.warpAffine(f, m, (SIZE, SIZE), flags=cv2.INTER_LINEAR)
                      for f, m in zip(frames, matrices)])
    notes = warnings_for(seen, count, len(people) - 1)
    if shot_change(frames) > SHOT_CHANGE:
        notes.append("the picture changes to a different shot; trim the clip to one shot")
    outside = max(outside_share(m, frames.shape[1:3]) for m in matrices)
    if outside > 0.05:
        notes.append(f"mouth is at the edge of the picture; up to {outside:.0%} of the crop is cut off")
    if any(np.linalg.norm(centre(seen[i]) - centre(other[i])) < 0.75 * seen[i]["box"][2]
           for other in people if other is not seen for i in seen.keys() & other.keys()):
        notes.append("two faces overlap or cross; the track may have swapped people")
    report = dict(face=chosen, faces=len(people), found=round(len(seen) / count, 3),
                  warnings=notes)
    return crops, report


def main():
    parser = argparse.ArgumentParser(description="Cut mouth crops from a video.")
    parser.add_argument("video")
    parser.add_argument("out", nargs="?")
    parser.add_argument("--face", type=int)
    args = parser.parse_args()
    try:
        frames, info = load_frames(args.video)
        crops, report = crop_mouths(frames, detect(frames), args.face)
    except ValueError as exc:
        print(json.dumps({"error": str(exc)}))
        raise SystemExit(2)
    if args.out:
        np.save(args.out, crops)
    print(json.dumps({**info, **report}))


if __name__ == "__main__":
    main()
