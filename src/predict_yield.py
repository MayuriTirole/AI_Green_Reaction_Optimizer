import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow import keras
from rdkit import Chem
from rdkit.Chem import AllChem
import joblib
import os

MODEL_PATH = "models/yield_predictor_model.keras"
SCALER_PATH = "models/scaler.pkl"

# --- Load model & scaler ---
print("🔹 Loading model and scaler...")
model = keras.models.load_model(MODEL_PATH)
scaler = joblib.load(SCALER_PATH)

# --- Helper: Convert SMILES to fingerprint ---
def smiles_to_fingerprint(smiles, n_bits=2048):
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError(f"Invalid SMILES string: {smiles}")
    fp = AllChem.GetMorganFingerprintAsBitVect(mol, radius=2, nBits=n_bits)
    return np.array(fp)

# --- Input prompt ---
print("\n🔹 Please enter reaction parameters:\n")
temperature = float(input("Temperature (°C): "))
catalyst = float(input("Catalyst_%: "))
solvent_smiles = input("Solvent_SMILES (e.g., CCO, CCCO, CCN): ")

try:
    fp = smiles_to_fingerprint(solvent_smiles)
except Exception as e:
    print(f"❌ Error processing SMILES: {e}")
    exit()

# --- Combine all inputs ---
X_input = np.concatenate(([temperature, catalyst], fp))

# --- Scale and predict ---
X_scaled = scaler.transform([X_input])
predicted_yield = model.predict(X_scaled)[0][0]

# --- Limit yield range ---
predicted_yield = max(0, min(100, predicted_yield))

print(f"\n✅ Predicted Yield: {predicted_yield:.2f}%")
