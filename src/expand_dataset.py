import pandas as pd
import numpy as np
import random

# File paths
RAW_PATH = "data/reaction_data.csv"
EXPANDED_PATH = "data/reaction_data_expanded.csv"

# Load your existing dataset
df = pd.read_csv(RAW_PATH)
print(f"✅ Loaded original dataset: {df.shape}")

# Expanded solvent library (organic + inorganic + ionic)
solvents = [
    "CCO", "CCCO", "CCN", "O", "CO", "CCl", "CCCl", "CCCC", "CN", "CCOCC", "C=O",
    "H2O", "NH3", "H2SO4", "HNO3", "NaOH", "KOH", "HCl", "NaCl", "CO2", "CH4",
    "C2H6O", "C6H6", "C6H5OH", "C6H5CH3", "CH3COOH", "C2H5OH", "C3H7OH",
    "C8H18", "C5H12", "C2H2", "C6H14", "C7H16", "C9H20", "C10H22", "[EMIM]+", "[BMIM]+", "[NO3]-"
]

# Generate synthetic samples
new_data = []
for _ in range(1000):
    temp = random.uniform(-200, 4000)  # in Celsius
    catalyst = random.uniform(0.1, 10.0)
    solvent = random.choice(solvents)
    # More realistic yield generation formula
    yield_percent = max(0, min(100, np.random.normal(60 + 0.005 * temp - 2 * np.exp(-catalyst), 10)))
    new_data.append([temp, catalyst, solvent, yield_percent])

df_new = pd.DataFrame(new_data, columns=["Temperature", "Catalyst_%", "Solvent_SMILES", "Yield_%"])

# Combine and save
df_combined = pd.concat([df, df_new], ignore_index=True)
df_combined.to_csv(EXPANDED_PATH, index=False)

print(f"✅ Expanded dataset saved to {EXPANDED_PATH}")
print(f"📊 New dataset shape: {df_combined.shape}")
