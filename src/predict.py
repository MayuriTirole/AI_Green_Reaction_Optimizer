import numpy as np
import pandas as pd
import joblib
from tensorflow import keras
from rdkit import Chem
from rdkit.Chem import AllChem

# === File paths ===
MODEL_PATH = "models/yield_predictor_model.keras"
SCALER_PATH = "models/scaler.pkl"

def smiles_to_fingerprint(smiles):
    """Convert SMILES string into a numerical fingerprint."""
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError(f"Invalid SMILES: {smiles}")
    fp = AllChem.GetMorganFingerprintAsBitVect(mol, 2, nBits=128)
    return np.array(fp)

def get_user_input():
    """Collect user input interactively."""
    print("\n🔹 Please enter reaction parameters:\n")
    temp = float(input("Temperature (°C): "))
    catalyst = float(input("Catalyst_%: "))
    smiles = input("Solvent_SMILES (e.g., CCO, CCCO, CCN): ")

    # Convert SMILES to fingerprint
    fingerprint = smiles_to_fingerprint(smiles)

    # Combine numeric features with fingerprint
    features = np.concatenate([[temp, catalyst], fingerprint])
    return features.reshape(1, -1)

def main():
    print("🔹 Loading trained model and scaler...")
    model = keras.models.load_model(MODEL_PATH)
    scaler = joblib.load(SCALER_PATH)

    # Get input and scale
    X_input = get_user_input()
    X_scaled = scaler.transform(X_input)

    # Predict yield
    prediction = model.predict(X_scaled)
    predicted_yield = np.clip(prediction[0][0] ,0,100)

    print(f"\n✅ Predicted Yield: {predicted_yield:.2f}%")

if __name__ == "__main__":
    main()
