# Lip reader (experiment)

Reads words from a silent video of someone talking to the camera, on your own computer. It is a research experiment, **not a finished product**, and it is often wrong.

> Only use this on video you have the right to use, with permission from the people in it. Not for reading strangers. Output is a guess, not proof of what anyone said.

The reading is done by the [auto_avsr](https://github.com/mpc001/auto_avsr) visual speech model. We did not train it. This repository is the code around it: finding and cropping the mouth, a local web page, warnings about doubtful words, scoring and tests.

## How well it does

| Check | Words right | What it is |
|---|---|---|
| 9 clips, 3 people speaking clearly to camera | 113 of 132 (86%) | One scored test. Small, and captions were not checked by ear |
| 2 people new to us, long videos read in 20-second pieces | 515 of 720 (72%; 76% and 68% each) | Practice run with the rule fixed first, not a final test |
| 12 short command phrases on small, old video | 26 of 72 (36%) | Practice run |

Things that do not work yet:

- Clips longer than about 23 seconds lose words. Keep them short. (The long-video figure above came from a test script, not the web page.)
- It makes up words and usually does not know it has.
- Results vary a lot from person to person.
- The "are the lips moving?" check is unreliable and can miss everything in dim video.
- A small model we trained for that job failed on real videos, so it is not used.
- The doubt marks flag too many correct words.

## Ideas for improving it

1. A better face finder for people standing further from the camera.
2. A reliable "nobody is speaking" check that works in dim light.
3. Better doubt marks.
4. Choosing from a short list of set phrases, with "not sure" as an answer.

## Setup

For people comfortable with Python. Tested on Windows with Python 3.14.

1. Make a data folder and set `LIPREADER_ROOT` to it (default: `./lipreader-data`).
2. Clone auto_avsr into `LIPREADER_ROOT/code` (we used commit `182b628`).
3. Put these in `LIPREADER_ROOT/model`:
   - `vsr_trlrs2lrs3vox2avsp_base.pth`, from the link in auto_avsr's model table (about 955 MB). **Read the licence note below first.**
   - `blaze_face_short_range.tflite`, MediaPipe's short-range face detector.
4. `pip install torch torchvision torchaudio mediapipe==1.5.0 opencv-contrib-python av numpy sentencepiece pytorch-lightning`
5. `python server.py --port 8765`, then open the address it prints.

Tests: `python -m unittest discover -p "test_*.py"` (100 tests; they need the packages and the auto_avsr code).

## Licence

The code here is Apache 2.0 (see `LICENSE`). The mouth crop follows the geometry in auto_avsr's `video_process.py` (Apache 2.0, Imperial College London).

**The model weights are not included and are not covered by this licence.** Their authors state no clear licence for them, and they were trained on datasets with non-commercial research terms. Treat them as research use only, and do not charge for anything built on them.

Nothing is sent over the internet while reading. The separate pilot tools, which let an AI assistant review a guess, pass text to that assistant's provider.

Built with AI coding agents (Claude and Codex).
