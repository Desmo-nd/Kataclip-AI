# Kataclip AI - Local AI Video Editing Workspace

Kataclip AI scans downloaded interviews, podcasts, and lifestyle videos locally on your Windows PC, detects camera cuts, extracts clean, **solo, in-focus** clips of your target person, and prepares timelines for **Filmora**.

The app includes a local web dashboard, a Workstation for clip extraction, and a multi-track Editor for voiceover alignment. Documentary Mode has its own queue and output folders for subject clips, OCR-readable evidence, and script-to-voiceover evidence suggestions.

## Folder Layout

- `reference_faces/` — Drop **1–5 clear photos** of the person you are covering (front-facing + 3/4 podcast angle gives the best accuracy).
- `raw_videos/` — Drop your downloaded `.mp4`, `.mov`, `.mkv`, or `.webm` videos here.
- `solo_clips/` — Clean, muted, Filmora-ready `.mp4` solo clips of your subject appear here automatically.
- `broll_clips/` — Lifestyle B-roll clips automatically sorted into topic subfolders (e.g. `broll_clips/private_jets/`, `broll_clips/cars/`).

## Two Ways to Run

### Option 1: Local Web Dashboard (Visual UI)
Double-click **`run_dashboard.bat`** (or run `.venv\Scripts\python.exe -m uvicorn director.server:app --host 127.0.0.1 --port 8765`).

- Drag & drop reference photos and click **Verify Faces** to confirm the AI sees your subject clearly.
- Drag & drop raw videos (or place them directly in `raw_videos/` and click **Refresh**).
- Tune sliders for **Face Match Strictness**, **Min Face Size %**, **Clip Length**, **Strict Solo Only**, and **Blur Filter**.
- Toggle **Extract Solo Person** and **Extract Lifestyle B-Roll**, click topic chips (**Private Jets**, **Luxury Cars**, **Mansions**, **Bedrooms**, **Yachts**, **Watches**) or add any custom topic (e.g. `helicopter`, `penthouse`).
- Watch live progress, filter clips by category tab, preview every clip inline, delete any clip you don't want, and click **Open solo_clips** or **Open broll_clips** to drag into Filmora.

### Option 2: Double-Click CLI / Folder Processor
Drop files into `reference_faces/` and `raw_videos/`, then double-click **`run_cli.bat`**.

Or run from a terminal with optional overrides:
```powershell
.venv\Scripts\python.exe extract_solo.py --similarity 0.40 --min-face 2.0 --max-duration 8
```

Run `.venv\Scripts\python.exe extract_solo.py --help` to see all CLI options.

## Tuning Tips (After Your First 1–2 Test Videos)

- **Missing good side-angle podcast shots?** Add 2–3 screenshots of the person at a 3/4 angle into `reference_faces/` and lower `similarity_threshold` slightly (e.g. `0.38`).
- **Wide / distant shots sneaking through?** Increase `Min Face Size %` from `2.0%` to `3.5%–5.0%`.
- **Want more clips from long solo monologues?** Keep `Long Unbroken Shots = Split into chunks` and raise `Max Chunks / Scene`.
- **Want the fastest possible export?** Switch `Export Mode` to `Instant Stream Copy` (note: `Frame-Accurate H.264` is recommended for Filmora so clips never start on frozen frames).
