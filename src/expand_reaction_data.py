import pandas as pd
import numpy as np
from tqdm import tqdm
import random

# File paths
DATA_PATH = "data/reaction_data.csv"

# Load existing dataset
print("🔹 Loading existing reaction data...")
df = pd.read_csv(DATA_PATH)
print(f"✅ Existing data shape: {df.shape}")

# Define broader parameter space
organic_solvents = ["CCO", "CCCO", "CCN", "CCl4", "CH3OH", "CH3CH2OH", "C6H6", "C7H8"]
inorganic_solvents = ["H2O", "NH3", "H2SO4", "HNO3", "NaCl", "[Cl-]", "[NO3-]", "[OH-]"]
solvents = organic_solvents + inorganic_solvents

# Generate synthetic reactions
num_new_samples = 5000  # you can increase to 10000 if needed
new_data = []

print(f"🔹 Generating {num_new_samples} new synthetic reactions...")
for _ in tqdm(range(num_new_samples)):
    temp = np.round(np.random.uniform(-50, 400), 2)          # °C
    catalyst = np.round(np.random.uniform(0.1, 10.0), 2)     # %
    solvent = random.choice(solvents)

    # Simulate yield (bounded between 0 and 100)
    # More realistic trend: moderate temp + optimal catalyst improves yield
    base_yield = np.clip(
        50 + 20 * np.sin(temp / 100) + 10 * np.log1p(catalyst) + np.random.normal(0, 10),
        0, 100
    )

    new_data.append([temp, catalyst, solvent, base_yield])

# Create DataFrame
new_df = pd.DataFrame(new_data, columns=["Temperature", "Catalyst_%", "Solvent_SMILES", "Yield_%"])

# Merge with old dataset
expanded_df = pd.concat([df, new_df], ignore_index=True)
print(f"✅ Expanded dataset shape: {expanded_df.shape}")

# Save updated dataset
expanded_df.to_csv(DATA_PATH, index=False)
print(f"📁 Updated dataset saved to: {DATA_PATH}")
print("🎉 Dataset successfully expanded with more solvents and reactions!")
