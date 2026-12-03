import pandas as pd
import numpy as np
import torch
import torch.nn as nn
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import joblib
import os

print("Loading regime dataset...")

# ----------------------------
# LOAD DATA
# ----------------------------

df = pd.read_csv("regime/regime_dataset.csv")

print("Original dataset shape:", df.shape)

# ----------------------------
# CLEAN REGIME LABELS
# ----------------------------

df = df.dropna(subset=["regime"])

# Convert regime (-1,0,1) → (0,1,2)
df["regime"] = df["regime"].map({-1: 0, 0: 1, 1: 2})

df["regime"] = df["regime"].astype(int)

# ----------------------------
# REMOVE NON NUMERIC COLUMNS
# ----------------------------

# Only keep numeric features
X = df.select_dtypes(include=["number"]).drop(columns=["regime"], errors="ignore")

y = df["regime"]

print("Feature columns:", X.columns.tolist())

# ----------------------------
# SCALE FEATURES
# ----------------------------

scaler = StandardScaler()

X_scaled = scaler.fit_transform(X)

# ----------------------------
# TRAIN TEST SPLIT
# ----------------------------

X_train, X_test, y_train, y_test = train_test_split(
    X_scaled,
    y.values,
    test_size=0.2,
    random_state=42
)

# Convert to tensors
X_train = torch.tensor(X_train, dtype=torch.float32)
X_test = torch.tensor(X_test, dtype=torch.float32)

y_train = torch.tensor(y_train, dtype=torch.long)
y_test = torch.tensor(y_test, dtype=torch.long)

print("Training samples:", X_train.shape)
print("Testing samples:", X_test.shape)

# ----------------------------
# TRANSFORMER MODEL
# ----------------------------

class RegimeTransformer(nn.Module):

    def __init__(self, input_dim):

        super().__init__()

        self.embedding = nn.Linear(input_dim, 64)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=64,
            nhead=4,
            batch_first=True
        )

        self.transformer = nn.TransformerEncoder(
            encoder_layer,
            num_layers=2
        )

        self.fc = nn.Linear(64, 3)

    def forward(self, x):

        x = x.unsqueeze(1)

        x = self.embedding(x)

        x = self.transformer(x)

        x = x.mean(dim=1)

        return self.fc(x)

# Initialize model
model = RegimeTransformer(X_train.shape[1])

print("\nModel initialized")

# ----------------------------
# TRAINING SETUP
# ----------------------------

criterion = nn.CrossEntropyLoss()

optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

epochs = 20

print("\nStarting training...\n")

# ----------------------------
# TRAIN LOOP
# ----------------------------

for epoch in range(epochs):

    model.train()

    outputs = model(X_train)

    loss = criterion(outputs, y_train)

    optimizer.zero_grad()

    loss.backward()

    optimizer.step()

    print(f"Epoch {epoch+1}/{epochs} | Loss: {loss.item():.4f}")

# ----------------------------
# EVALUATION
# ----------------------------

model.eval()

with torch.no_grad():

    preds = model(X_test)

    predicted = torch.argmax(preds, dim=1)

    accuracy = (predicted == y_test).float().mean()

print("\nRegime Model Accuracy:", round(float(accuracy), 4))

# ----------------------------
# SAVE MODEL
# ----------------------------

os.makedirs("models", exist_ok=True)

torch.save(model.state_dict(), "models/regime_transformer.pth")

joblib.dump(scaler, "models/regime_scaler.pkl")

print("\nModel saved successfully")

print("Saved files:")
print("models/regime_transformer.pth")
print("models/regime_scaler.pkl")