"""Read clips with the model alone (arm A): video in, words out, timed.

py -B run_model.py OUT.json CLIP [CLIP ...]     (build venv; .npy crops are accepted too)

Refuses to overwrite OUT.json, so a scored run cannot be quietly repeated.
"score" is the beam search total (log likelihood); "per_token" divides it by its length.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

import crop

CODE = crop.ROOT / "code"
WEIGHTS = crop.ROOT / "model/vsr_trlrs2lrs3vox2avsp_base.pth"


def share_video(layer):
    """Same attention as upstream, but the video side is worked out once per clip, not once per guess per word.

    The search hands every guess the same video features (an expanded tensor, stride 0), so their
    keys and values are identical. Anything else falls through to the upstream code.
    """
    import torch

    upstream, kept = layer.forward, {}

    def forward(query, key, value, mask, rtn_attn=False):
        count, steps = query.shape[:2]
        if mask is not None or rtn_attn or key is not value or count < 2 or key.stride(0) != 0:
            return upstream(query, key, value, mask, rtn_attn)
        # "source" is held, so its memory cannot be reused by another clip while we compare addresses.
        if "source" not in kept or kept["source"].data_ptr() != key.data_ptr() or kept["source"].shape[1:] != key.shape[1:]:
            _, k, v = layer.forward_qkv(key[:1, :1], key[:1], value[:1])
            kept.update(source=key, k=k.transpose(-2, -1), v=v)
        q = layer.linear_q(query).view(1, count * steps, layer.h, layer.d_k).transpose(1, 2)
        weights = torch.softmax(torch.matmul(q, kept["k"]) / layer.d_k ** 0.5, dim=-1)
        x = torch.matmul(weights, kept["v"]).transpose(1, 2).reshape(count, steps, layer.h * layer.d_k)
        return layer.linear_out(x)

    layer.forward = forward


def load(fast=True):
    """The network and its search, built once. Upstream defaults: beam 40, CTC weight 0.1, no LM."""
    import torch

    sys.path.insert(0, str(CODE))
    from datamodule.transforms import VideoTransform
    from lightning import ModelModule, get_beam_search_decoder

    module = ModelModule(argparse.Namespace(modality="video", ctc_weight=0.1)).eval()
    state = torch.load(WEIGHTS, map_location="cpu", weights_only=True)
    module.model.load_state_dict(state, strict=True)
    if fast:
        for block in module.model.decoder.decoders:
            share_video(block.src_attn)
    search = get_beam_search_decoder(module.model, module.token_list)
    return module, search, VideoTransform("test")


def word_confidence(module, tokens, encoded):
    """[{"w": word, "low": lowest decoder log probability of its pieces}], in order. tokens end with <eos>."""
    import torch

    model, names = module.model, module.token_list
    start = torch.tensor([[model.sos] + tokens[:-1]])
    mask = torch.tril(torch.ones(len(tokens), len(tokens), dtype=torch.bool)).unsqueeze(0)
    logits = model.decoder(start, mask, encoded, None)[0][0]
    chance = torch.log_softmax(logits, dim=-1)[range(len(tokens)), tokens].tolist()
    words = []
    for token, low in list(zip(tokens, chance))[:-1]:
        piece = names[token]
        if piece.startswith("\u2581") or not words:
            words.append(dict(w="", low=0.0))
        words[-1]["w"] += piece.lstrip("\u2581")
        words[-1]["low"] = min(words[-1]["low"], low)
    return [word for word in words if word["w"]]


def read(model, crops):
    """crops: (T,96,96,3) RGB uint8."""
    import torch

    module, search, transform = model
    with torch.inference_mode():
        x = transform(torch.from_numpy(crops).permute(0, 3, 1, 2))
        x = module.model.proj_encoder(module.model.frontend(x.unsqueeze(0)))
        encoded, _ = module.model.encoder(x, None)
        best = search(encoded.squeeze(0))[0]
        tokens = [int(t) for t in best.yseq[1:]]
        words = word_confidence(module, tokens, encoded)
    text = module.text_transform.post_process(torch.tensor(tokens)).replace("<eos>", "").strip()
    score = float(best.score)
    return dict(text=text, score=round(score, 3), per_token=round(score / max(len(tokens), 1), 4), words=words)


def crops_of(path, method="upstream"):
    if path.suffix == ".npy":
        return np.load(path), []
    frames, _ = crop.load_frames(path)
    crops, report = crop.crop_mouths(frames, crop.detect(frames), method=method)
    return crops, report["warnings"]


def main():
    parser = argparse.ArgumentParser(description="Model alone on each clip.")
    parser.add_argument("out")
    parser.add_argument("clips", nargs="+")
    parser.add_argument("--window", type=int, default=crop.WINDOW)
    args = parser.parse_args()
    out = Path(args.out)
    if out.exists():
        parser.error(f"{out} already exists")
    crop.WINDOW = args.window
    model = load()
    results = {}
    for name in args.clips:
        path = Path(name)
        start = time.time()
        try:
            crops, warnings = crops_of(path)
            result = dict(**read(model, crops), warnings=warnings, frames=len(crops))
        except ValueError as exc:
            result = dict(text="", error=str(exc))
        result["seconds"] = round(time.time() - start, 1)
        results[path.stem] = result
        print(path.stem, json.dumps(result), flush=True)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(results, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
