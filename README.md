# Digit Recognizer

Draw a digit on an HTML5 canvas, get it classified by a CNN trained on MNIST.

- **Backend**: FastAPI + PyTorch, serves a `/predict` endpoint.
- **Frontend**: Plain HTML5 Canvas + vanilla JS, no build step.

## Setup

```bash
cd backend
python3 -m venv venv
./venv/bin/pip install -r requirements.txt
```

## Train the model

`model.pt` is not tracked in the repo — train it locally first.

```bash
./scripts/train.sh
```

Trains a small CNN on MNIST for 5 epochs (~2-3 min on CPU), printing loss every
50 batches and test accuracy at the end of each epoch. Saves weights to
`backend/model.pt`.

## Run

```bash
cd backend
./venv/bin/uvicorn main:app --reload --port 8000
```

Then open `frontend/index.html` in a browser (or serve it: `python3 -m http.server 5500`
from the `frontend/` folder, then visit `http://localhost:5500`).

Draw a digit, click **Predict**.

## How it works

1. Canvas stroke gets exported as a base64 PNG (`toDataURL`) and sent to `/predict`.
2. Backend composites it onto a white background (canvas is transparent, not
   white — losing this step collapses background and stroke to the same value
   after grayscale conversion).
3. Crops to the ink's bounding box, resizes to fit a 20x20 box and centers it
   in a 28x28 canvas — matching MNIST's own preprocessing, since raw
   uncentered strokes look too different from the training distribution.
4. Runs the tensor through the CNN and returns the predicted digit + confidence.
