# Repository Guidelines

## Project Structure

- `mine.py` contains OpenCV board recognition, route scoring, tool selection, and the ADB execution loop. `live.py` decodes Android video frames.
- `desktop.py` launches the PySide6 client. `glass.py` defines UI components and styling.
- `history.py` writes local JSONL logs and cropped screenshots. `review.py` replays recorded runs.
- Root PNGs include recognition templates and README previews. Store regression fixtures in `samples/` with descriptive names such as `dark_reveal4.png`.

## Setup and Development

Prefix every shell command with `rtk`. Run these commands from the repository root on macOS. The Python application runs directly without a build step.

- `rtk uv venv --python 3.12` creates the virtual environment.
- `rtk uv pip install -r requirements.txt` installs pinned dependencies.
- `rtk adb devices` lists connected devices. Authorize USB debugging and keep the Android mine screen visible in portrait orientation.
- `rtk .venv/bin/python mine.py` previews the board without tapping. Add `--serial DEVICE_ID` when multiple phones are connected.
- `rtk .venv/bin/python desktop.py` starts the desktop client.

Positive `--steps` values trigger real taps and spend inventory. Never run CLI and desktop mining concurrently.

## Coding Style

Use four spaces, `snake_case` functions and variables, `PascalCase` classes, and `UPPER_CASE` constants. Explain recognition thresholds and game mechanics in Chinese comments. Keep changes focused and preserve existing local edits. Ruff is optional. Use `rtk git diff --check` to catch whitespace errors.

## Testing

Reproduce bugs with a failing `unittest` case first. Name methods `test_<behavior>`. Use `test_mine.py` for recognition and routing, `test_history.py` for execution and recovery, and `test_desktop.py` for desktop behavior. Mock ADB calls and check that retries never duplicate taps.

Run `rtk .venv/bin/python -m unittest test_mine` for focused checks and `rtk .venv/bin/python -m unittest discover` for the full offline suite.

## Log Analysis Workflow

Review `~/Library/Logs/MineHelper/` for failures, missed resources, route costs, tool savings, and timing. Replay suspicious steps, implement evidence-backed improvements, and test them. Restart the idle client, restore its step limit, and verify read-only preview.

## Commits and Pull Requests

Use short, descriptive subjects such as `Add MIT License`. History establishes no mandatory prefix. Describe the behavior change, link relevant issues, list tests, and include cropped screenshots for visual changes. Never push to GitHub without explicit user instructions.
