# Skianalys

Desktop app for analyzing alpine skiing video: frame-accurate playback, drawing tools,
run comparison, gate/split timing and pose-based ski metrics.

## Setup (Windows)

```powershell
python -m venv .venv
.\.venv\Scripts\python -m pip install -e ".[dev]"
.\.venv\Scripts\python -m skianalys          # run the app
.\.venv\Scripts\python -m pytest             # run tests
.\.venv\Scripts\python -m ruff check .       # lint
```

You can also open a video directly: `.\.venv\Scripts\python -m skianalys "C:\path\to\run.mp4"`

## Build a Windows .exe

```powershell
.\build.ps1             # -> dist\Skianalys\Skianalys.exe  (folder build, starts fast)
.\build.ps1 -OneFile    # -> dist\Skianalys.exe            (single file, slower start)
```

For the folder build, copy or zip the whole `dist\Skianalys` folder; the .exe needs the
`_internal` folder next to it. If PowerShell blocks the script, run
`powershell -ExecutionPolicy Bypass -File .\build.ps1`.

## Layout

- `src/skianalys/core/` – pure Python (no Qt): video decoding, project model, analysis
- `src/skianalys/ui/` – PySide6 widgets

## Player shortcuts

| Key | Action |
|---|---|
| Ctrl+O | Open video (File → Open recent for the last 10) |
| Space | Play / pause |
| L / K / J | Play forward / pause / play backwards (press L or J again: faster) |
| Up / Down | Faster / slower (0.05× – 2×) |
| Left / Right | Step one frame |
| Shift+Left / Shift+Right | Step 10 frames |
| Home / End | First / last frame |
| I / O | Set loop in / out point (loop turns on when both are set) |
| P / X | Loop on/off / clear loop |
| Mouse wheel | Zoom around the pointer (Ctrl+Plus / Ctrl+Minus zoom the centre) |
| Drag (zoomed) | Pan |
| F or double-click | Fit to window |

Click or drag on the timeline to scrub.
