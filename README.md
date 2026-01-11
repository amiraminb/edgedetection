# Edge Detection

Python package for Canny edge detection and Hough line detection with a simple CLI.

## Features
- Pure Python/Numpy implementation of Canny with configurable thresholds
- Hough transform for line detection with optional line overlays
- CLI entrypoint (`edge-detection`) for quick processing

## Setup
```bash
python -m venv .venv
source .venv/bin/activate  # or .venv\Scripts\activate on Windows
pip install -r requirements.txt
pip install -e .
```

## Usage
Run Canny edge detection:
```bash
edge-detection canny path/to/input.jpg --output edges.png --sigma 1.2 --low 0.1 --high 0.25
```

Run Hough line detection (automatically applies Canny unless `--skip-canny` is set):
```bash
edge-detection hough path/to/input.jpg \
  --output lines.png \
  --theta-step 1.0 --rho-step 1.0 --threshold 80 --max-lines 20
```

Show visualizations interactively (requires GUI backend):
```bash
edge-detection canny path/to/input.jpg --show
edge-detection hough path/to/input.jpg --show
```

## Testing
```bash
pip install -r requirements-dev.txt
pytest
```

