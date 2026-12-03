import torch
import torch.nn as nn
import pandas as pd
import numpy as np
import joblib

print("Loading regime dataset...")

df = pd.read_csv("data/regime_dataset.csv")

features = ["returns", "volatility", "ma50", "ma200"]

X = df[features].values

# Load scaler
scaler = joblib.load("models/regime_scaler.pkl")

X_scaled = scaler.transform(X)

# Take last row for prediction (latest market state)
X_live = torch.tensor(X_scaled[-1], dtype=torch.float32).unsqueeze(0)

# ---------------------------
# Transformer Model Definition
# ---------------------------

class RegimeTransformer(nn.Module):

    def __init__(self):

        super().__init__()

        input_dim = 4
        hidden_dim = 64
        num_layers = 2
        num_classes = 3

        self.embedding = nn.Linear(input_dim, hidden_dim)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim,
            nhead=4,
            batch_first=True
        )

        self.transformer = nn.TransformerEncoder(
            encoder_layer,
            num_layers=num_layers
        )

        self.fc = nn.Linear(hidden_dim, num_classes)

    def forward(self, x):

        x = self.embedding(x)

        x = x.unsqueeze(1)

        x = self.transformer(x)

        x = x.mean(dim=1)

        out = self.fc(x)

        return out


# Initialize model
model = RegimeTransformer()

# Load trained weights
model.load_state_dict(torch.load("models/regime_transformer.pth"))

model.eval()

# Predict regime
with torch.no_grad():

    outputs = model(X_live)

    prediction = torch.argmax(outputs, dim=1).item()

regime_map = {
    0: "Bear",
    1: "Sideways",
    2: "Bull"
}

print("\nCurrent Market Regime:", regime_map[prediction])