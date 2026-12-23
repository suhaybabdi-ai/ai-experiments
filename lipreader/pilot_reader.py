"""Real readings for the pilots: one time window in, up to five guesses out, with word times. Text only, no frames.

window(model, crops, t0, t1, zoom, speed, mirror) -> [{"text", "score", "tokens": [{"w", "t", "low"}]}]
crops: (T,96,96,3) RGB uint8 at 25 fps, already cut (upstream or steady). "t" is when the word peaks, in seconds of the whole clip. "low" is the reader's
lowest log probability in the word; below visibility.UNSURE_WORD it is doubtful.
"""
import cv2
import numpy as np

import run_model

FPS = 25
ZOOM = {"normal": 1.0, "tight": 1.12, "wide": 0.9}


def view(crops, zoom="normal", speed=1, mirror=False):
    """The same mouth seen closer, wider, slower or flipped."""
    if ZOOM[zoom] != 1:
        matrix = cv2.getRotationMatrix2D((47.5, 47.5), 0, ZOOM[zoom])
        crops = np.stack([cv2.warpAffine(c, matrix, (96, 96), borderMode=cv2.BORDER_REPLICATE) for c in crops])
    if speed != 1:
        at = np.linspace(0, len(crops) - 1, max(1, round(len(crops) / speed)))
        low = np.floor(at).astype(int)
        part = (at - low)[:, None, None, None]
        crops = np.rint(crops[low] * (1 - part) + crops[np.minimum(low + 1, len(crops) - 1)] * part).astype(np.uint8)
    return crops[:, :, ::-1].copy() if mirror else crops


def piece_times(logp, pieces):
    """First and last frame of each piece on the best CTC path; None if the pieces do not fit in the frames."""
    seq = [0]
    for piece in pieces:
        seq += [piece, 0]
    emit, count = logp[:, seq], len(seq)
    best, back = np.full(count, -np.inf), []
    best[:2] = emit[0, :2]
    jump = np.array([s > 1 and seq[s] != 0 and seq[s] != seq[s - 2] for s in range(count)])
    for frame in emit[1:]:
        stay = best
        step = np.concatenate([[-np.inf], best[:-1]])
        skip = np.where(jump, np.concatenate([[-np.inf, -np.inf], best[:-2]]), -np.inf)
        options = np.stack([stay, step, skip])
        move = options.argmax(axis=0)
        back.append(move)
        best = options.max(axis=0) + frame
    state = count - 1 if best[-1] >= best[-2] else count - 2
    if not np.isfinite(best[state]):
        return None
    spans = [None] * len(pieces)
    for frame in range(len(emit) - 1, -1, -1):
        if state % 2:
            first = spans[state // 2]
            spans[state // 2] = (frame, first[1] if first else frame)
        if frame:
            state -= back[frame - 1][state]
    return spans


def window(model, crops, t0, t1, zoom="normal", speed=1, mirror=False, guesses=5):
    import torch

    module, search, transform = model
    start, end = round(t0 * FPS), min(round(t1 * FPS), len(crops))
    if end - start < 5:
        raise ValueError("window is shorter than 0.2 seconds")
    seen = view(crops[start:end], zoom, speed, mirror)
    out, texts = [], set()
    with torch.inference_mode():
        x = transform(torch.from_numpy(seen).permute(0, 3, 1, 2))
        encoded, _ = module.model.encoder(module.model.proj_encoder(module.model.frontend(x.unsqueeze(0))), None)
        logp = module.model.ctc.log_softmax(encoded)[0].numpy()
        for found in search(encoded.squeeze(0)):
            tokens = [int(t) for t in found.yseq[1:]]
            words = run_model.word_confidence(module, tokens, encoded)
            text = " ".join(w["w"] for w in words).lower()
            spans = piece_times(logp, tokens[:-1]) if words else None
            if not spans or text in texts:
                continue
            groups = []
            for piece, span in zip(tokens, spans):
                if module.token_list[piece].startswith("\u2581") or not groups:
                    groups.append([module.token_list[piece].lstrip("\u2581"), *span])
                else:
                    groups[-1][0] += module.token_list[piece]
                    groups[-1][2] = span[1]
            groups = [g for g in groups if g[0]]
            texts.add(text)
            out.append(dict(text=text, score=round(float(found.score) / len(tokens), 4),
                            tokens=[dict(w=g[0].lower(), t=round((start + (g[1] + g[2] + 1) / 2 * speed) / FPS, 2), low=round(w["low"], 3))
                                    for g, w in zip(groups, words)]))
            if len(out) == guesses:
                break
    return out
