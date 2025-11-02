import pandas as pd
import numpy as np
from rdkit import Chem
from rdkit.Chem import AllChem
from sklearn.preprocessing import StandardScaler
import joblib
from tqdm import tqdm
import os

RAW_DATA_PATH = "data/reaction_data.csv"  # use your expanded or base dataset
PROCESSED_PATH = "data/processed_reaction_data.csv"
SCALER_PATH = "models/scaler.pkl"

os.makedirs("models", exist_ok=True)

def smiles_to_fingerprint(smiles, n_bits=2048):
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError(f"Invalid SMILES: {smiles}")
    fp = AllChem.GetMorganFingerprintAsBitVect(mol, 2, nBits=n_bits)
    return np.array(fp)

print("🔹 Loading dataset...")
df = pd.read_csv(RAW_DATA_PATH)

print("🔹 Generating molecular fingerprints (2048 bits each)...")
fingerprints = []
for smi in tqdm(df["Solvent_SMILES"]):
    try:
        fingerprints.append(smiles_to_fingerprint(smi))
    except Exception:
        fingerprints.append(np.zeros(2048))  # handle invalid SMILES safely

fingerprints = np.array(fingerprints)

# Combine numerical features
numeric_features = df[["Temperature", "Catalyst_%"]].values
X = np.concatenate([numeric_features, fingerprints], axis=1)
y = df["Yield_%"].values.reshape(-1, 1)

# Combine X and y back into one DataFrame for saving
processed_df = pd.DataFrame(np.concatenate([X, y], axis=1))

print("🔹 Scaling features...")
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)
joblib.dump(scaler, SCALER_PATH)

processed_df.to_csv(PROCESSED_PATH, index=False)
print(f"✅ Saved processed data to: {PROCESSED_PATH}")
print(f"✅ Saved scaler to: {SCALER_PATH}")
