import base64
import io

import numpy as np
import torch
import torch.nn as nn
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from PIL import Image, ImageOps

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


class DigitCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 32, 3)
        self.conv2 = nn.Conv2d(32, 64, 3)
        self.pool = nn.MaxPool2d(2)
        self.dropout = nn.Dropout(0.3)
        self.fc1 = nn.Linear(64 * 5 * 5, 128)
        self.fc2 = nn.Linear(128, 10)

    def forward(self, x):
        x = self.pool(torch.relu(self.conv1(x)))
        x = self.pool(torch.relu(self.conv2(x)))
        x = x.flatten(1)
        x = torch.relu(self.fc1(x))
        x = self.dropout(x)
        return self.fc2(x)


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = DigitCNN().to(device)
model.load_state_dict(torch.load("model.pt", map_location=device))
model.eval()


class ImagePayload(BaseModel):
    image: str  # data URL: "data:image/png;base64,...."


def preprocess(data_url: str) -> torch.Tensor:
    header, encoded = data_url.split(",", 1)
    img_bytes = base64.b64decode(encoded)
    img = Image.open(io.BytesIO(img_bytes)).convert("RGBA")

    # convert("L") ignora el canal alpha: un canvas con fondo transparente
    # colapsa fondo y trazo al mismo gris. Componemos sobre blanco opaco antes.
    white_bg = Image.new("RGBA", img.size, (255, 255, 255, 255))
    img = Image.alpha_composite(white_bg, img).convert("L")

    # Canvas: trazo negro sobre fondo blanco. MNIST: trazo blanco sobre fondo negro.
    img = ImageOps.invert(img)

    # MNIST centra el dígito en un box de 20x20 dentro del cuadro de 28x28.
    # Sin este paso el modelo ve trazos crudos (offset, tamaño libre) muy
    # distintos a su distribución de entrenamiento y predice mal/con poca confianza.
    arr = np.array(img)
    ys, xs = np.where(arr > 20)
    if len(xs) == 0:
        tensor = torch.zeros(1, 1, 28, 28)
        return tensor

    x0, x1 = xs.min(), xs.max()
    y0, y1 = ys.min(), ys.max()
    digit = img.crop((x0, y0, x1 + 1, y1 + 1))

    w, h = digit.size
    scale = 20.0 / max(w, h)
    new_w, new_h = max(1, round(w * scale)), max(1, round(h * scale))
    digit = digit.resize((new_w, new_h), Image.LANCZOS)

    canvas = Image.new("L", (28, 28), color=0)
    paste_x = (28 - new_w) // 2
    paste_y = (28 - new_h) // 2
    canvas.paste(digit, (paste_x, paste_y))

    tensor = torch.tensor(np.array(canvas), dtype=torch.float32) / 255.0
    tensor = tensor.reshape(1, 1, 28, 28)
    return tensor


@app.post("/predict")
def predict(payload: ImagePayload):
    tensor = preprocess(payload.image).to(device)
    with torch.no_grad():
        logits = model(tensor)
        probs = torch.softmax(logits, dim=1)[0]
    digit = int(torch.argmax(probs).item())
    return {"digit": digit, "confidence": float(probs[digit].item())}
