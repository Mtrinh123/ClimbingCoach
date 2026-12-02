# 🧗 Climbing Coach

[![CI](https://github.com/Mtrinh123/ClimbingCoach/actions/workflows/ci.yml/badge.svg)](https://github.com/Mtrinh123/ClimbingCoach/actions/workflows/ci.yml)

Upload a climbing video and get technique feedback. Free, local pose detection tracks your body on the wall and flags habits like resting on bent arms.

> **Status:** early prototype. The pose tracking works; the coaching rules are being refined.

## How it works

1. **Sample frames** from the video (2 per second by default) with OpenCV.
2. **Find the body** in each frame with [MediaPipe Pose](https://ai.google.dev/edge/mediapipe/solutions/vision/pose_landmarker): 33 points such as shoulders, elbows, hips and ankles.
3. **Skip frames that aren't climbing.** The video is filmed from behind, so a climber facing the camera has stepped off the wall.
4. **Measure body shape in torso lengths** from the hips, so how close the camera is and where it points don't matter.
5. **Give coaching tips:**

   | Tip | When it triggers |
   |---|---|
   | **Resting on bent arms** | Holding still for 1+ second with an elbow under 120°. Bent arms mid-move are fine |
   | **Feet low on a big reach** | A hand well above the shoulders while the legs are straight |
   | **Hands overhead too long** | Both hands above the shoulders for 3+ seconds |
   | **Feet off the wall** | Both hands high, legs straight, feet hanging together under the hips |
   | **Long pause** | Holding still in any position for 3+ seconds 

6. **Save the results:** annotated frames with the skeleton drawn on, plus a `report.json` with the tips.

## First results

On a 35-second bouldering video filmed from behind:

- The body was found in **65 of 70 frames (92%)**, and the skeleton lined up with the climber throughout the climb.
- **57 frames** were climbing; the walk away from the wall afterwards was skipped.
- **4 tips**, all confirmed by watching the video: both hands overhead at 8.5–14.5s, feet off the wall at 11.5s, resting on a bent arm at 16–17s, and a big reach with straight legs at 24s.

## Web app

Pick a video in the browser. Pose detection runs **in the browser** with MediaPipe, and only the body points (never the video) go to a C# API that returns the tips. Click a tip to jump to that moment, with the skeleton drawn over the video.

| Folder | What it is |
|---|---|
| `web/` | React + TypeScript (Vite) frontend, MediaPipe Tasks Vision |
| `api/` | ASP.NET Core (.NET 9) API: `POST /analyze`. `Coach.cs` is a port of `coach.py` |

Run both, then open http://localhost:5173:

```bash
cd api && dotnet run --urls http://localhost:5080
cd web && npm install && npm run dev
```

On the sample video the C# API gives the same 4 tips as the Python version. In the browser, MediaPipe's points differ slightly, which currently adds one extra "feet off" at 18.5s; requiring the shape in 2 frames in a row should filter that out.

## Setup (Python prototype)

Needs **Python 3.10+**.

```bash
python -m venv .venv
.venv\Scripts\activate          # macOS/Linux: source .venv/bin/activate
pip install mediapipe opencv-python
```

Download the pose model (about 9 MB) into this folder:

```bash
curl -L -o pose_landmarker_full.task https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_full/float16/latest/pose_landmarker_full.task
```

## Usage

```bash
python analyze.py path/to/climb.mov        # 2 frames per second
python analyze.py path/to/climb.mov 4      # 4 frames per second
```

Results go to `out/`:

| File | What it is |
|---|---|
| `frame_000.jpg` … | Sampled frames with the skeleton drawn on. Elbow angles in red are bent arms |
| `report.json` | Per-frame measurements and the coaching tips with their times |

## Project layout

| File | What it does |
|---|---|
| `analyze.py` | Reads the video, runs MediaPipe, draws the skeleton, writes the results |
| `coach.py` | Measurements and coaching rules. Plain Python, no video libraries |
| `test_coach.py` | Tests for `coach.py` using made-up body positions |
| `api/` | C# API with the same rules (`Coach.cs`) |
| `web/` | React + TypeScript app with in-browser pose detection |

## Tests

```bash
python test_coach.py
dotnet test api.tests
```

Both run the real body points from the sample video (`fixtures/sample_climb.json`) and check for the same 4 tips, so the Python and C# rules can't drift apart. CI also builds `web/`.

## Roadmap

- [x] Pose tracking on climbing video
- [x] Ignore frames that aren't climbing (uses which way the climber faces)
- [x] Flag bent arms only while holding still
- [x] Tip: feet low on a big reach
- [x] Tips: hands overhead too long, feet off the wall, long pause
- [ ] Side-on videos (needs a different way to tell climbing from standing)
- [x] Web app: React + TypeScript frontend with pose detection in the browser, ASP.NET Core (C#) API
- [ ] Filter one-frame tracking wobbles (feet off at 18.5s in the browser)
- [x] C# tests and CI for `api/` and `web/`
- [x] Tests and CI
- [ ] Live demo
