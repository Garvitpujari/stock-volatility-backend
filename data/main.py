import os
import requests
import torch
import torch.nn as nn
import numpy as np
import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel
from einops import rearrange

app = FastAPI()

# ================= CONFIG =================
SEQ_LEN = 90
N_FEATURES = 5
PATCH_LEN = 10
D_MODEL = 128
N_HEADS = 4
N_LAYERS = 4
N_CLASSES = 2

MODEL_PATH = os.path.join("data", "epoch.pth")
ALPHA_KEY = os.getenv("ALPHA_KEY")

if not ALPHA_KEY:
    raise ValueError("ALPHA_KEY not set.")

# ================= LOAD PATCHTST =================
class PatchEmbedding(nn.Module):
    def __init__(self):
        super().__init__()
        self.proj = nn.Linear(PATCH_LEN * N_FEATURES, D_MODEL)

    def forward(self, x):
        x = rearrange(x, 'b (n p) f -> b n (p f)', p=PATCH_LEN)
        return self.proj(x)

class PatchTST(nn.Module):
    def __init__(self):
        super().__init__()
        self.patch_embed = PatchEmbedding()
        encoder = nn.TransformerEncoderLayer(
            d_model=D_MODEL,
            nhead=N_HEADS,
            batch_first=True
        )
        self.encoder = nn.TransformerEncoder(encoder, num_layers=N_LAYERS)
        self.head = nn.Linear(D_MODEL, N_CLASSES)

    def forward(self, x):
        x = self.patch_embed(x)
        x = self.encoder(x)
        x = x.mean(dim=1)
        return self.head(x)

model = PatchTST()
model.load_state_dict(torch.load(MODEL_PATH, map_location="cpu"))
model.eval()

# ================= REQUEST MODEL =================
class StockRequest(BaseModel):
    stock_name: str

# ================= HELPERS =================
def resolve_symbol(query):
    url = "https://query1.finance.yahoo.com/v1/finance/search"
    params = {"q": query, "quotesCount": 1, "newsCount": 0}
    headers = {"User-Agent": "Mozilla/5.0"}
    response = requests.get(url, params=params, headers=headers)
    data = response.json()
    if "quotes" not in data or len(data["quotes"]) == 0:
        return None
    return data["quotes"][0]["symbol"]

def fetch_data(symbol):
    url = (
        f"https://www.alphavantage.co/query?"
        f"function=TIME_SERIES_DAILY&symbol={symbol}"
        f"&outputsize=compact&apikey={ALPHA_KEY}"
    )
    response = requests.get(url)
    data = response.json()
    if "Time Series (Daily)" not in data:
        return None

    ts = data["Time Series (Daily)"]
    df = pd.DataFrame.from_dict(ts, orient="index").astype(float)
    df = df.rename(columns={
        "1. open": "Open",
        "2. high": "High",
        "3. low": "Low",
        "4. close": "Close",
        "5. volume": "Volume"
    })
    df = df.sort_index()
    return df[["Open", "High", "Low", "Close", "Volume"]]

def preprocess(df):
    df = df.tail(SEQ_LEN)
    features = df.values
    features = (features - features.mean(axis=0)) / (features.std(axis=0) + 1e-6)
    return torch.tensor(features, dtype=torch.float32).unsqueeze(0)

# ================= API ENDPOINT =================
@app.post("/predict")
def predict(request: StockRequest):

    symbol = resolve_symbol(request.stock_name)
    if not symbol:
        return {"error": "Symbol not found"}

    df = fetch_data(symbol)
    if df is None:
        return {"error": "Alpha API error"}

    x = preprocess(df)

    with torch.no_grad():
        logits = model(x)
        probs = torch.softmax(logits, dim=1).numpy()[0]

    label = "HIGH Volatility" if np.argmax(probs) == 1 else "LOW Volatility"
    confidence = float(np.max(probs))

    return {
        "symbol": symbol,
        "regime": label,
        "confidence": confidence
    }

# ================= RENDER ENTRYPOINT =================
if __name__ == "__main__":
    import uvicorn
    port = int(os.environ.get("PORT", 8000))
    uvicorn.run(app, host="0.0.0.0", port=port)
