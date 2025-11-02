import pandas as pd
import numpy as np
import random
import os
from tqdm import tqdm

# ==========================================================
# CONFIG
# ==========================================================
OUTPUT_PATH = "data/reaction_data.csv"   # will overwrite or create new
N_SAMPLES = 100_000                     # number of synthetic reactions to generate
random.seed(42)
np.random.seed(42)

# Create folder if missing
os.makedirs("data", exist_ok=True)

# ==========================================================
# SAMPLE CHEMICAL LIBRARY
# ==========================================================
solvent_smiles_list = [
    "CCO", "CCCO", "CCCCO", "CCN", "CCCN", "CCCl", "CCOCC", "COC", "CCBr",
    "OCCO", "CNC", "CCOC", "CCOCCO", "COCCO", "CNO", "CCCOC", "CN(C)C", "CCS", "CO",
    "C1CCCCC1", "CC(C)O", "CC(C)C", "CC(C)CO", "CC(C)N"
]

# Catalyst types (encoded as numeric percentages)
catalyst_range = np.linspace(0.1, 5.0, 20)  # 0.1% → 5%

# Temperature range
temperature_range = np.linspace(25, 400, 100)  # °C

# ==========================================================
# SYNTHETIC YIELD GENERATION FUNCTION
# ==========================================================
def simulate_yield(temp, catalyst, solvent):
    """
    Generate a synthetic yield (%) with realistic patterns.
    Higher temperature & moderate catalyst improves yield,
    but extreme values or wrong solvents can reduce it.
    """

    # Base yield influenced by temperature (Gaussian-like optimum)
    temp_effect = np.exp(-((temp - 250) ** 2) / (2 * (60 ** 2))) * 100

    # Catalyst effect — optimal between 1–3%
    catalyst_effect = np.exp(-((catalyst - 2.0) ** 2) / (2 * (0.8 ** 2))) * 100

    # Solvent modifier — map each solvent to a multiplier
    solvent_effect = 0.6 + 0.8 * (solvent_smiles_list.index(solvent) / len(solvent_smiles_list))

    # Combine effects
    yield_percent = (0.4 * temp_effect + 0.4 * catalyst_effect) * solvent_effect

    # Add some random noise
    noise = np.random.normal(0, 5)
    yield_percent = np.clip(yield_percent + noise, 0, 100)
    return round(yield_percent, 2)

# ==========================================================
# DATA GENERATION LOOP
# ==========================================================
data = {
    "Temperature": [],
    "Catalyst_%": [],
    "Solvent_SMILES": [],
    "Yield_%": []
}

print(f"🔹 Generating {N_SAMPLES:,} synthetic reaction data points...")

for _ in tqdm(range(N_SAMPLES)):
    temp = float(random.choice(temperature_range))
    catalyst = float(random.choice(catalyst_range))
    solvent = random.choice(solvent_smiles_list)

    yld = simulate_yield(temp, catalyst, solvent)

    data["Temperature"].append(temp)
    data["Catalyst_%"].append(catalyst)
    data["Solvent_SMILES"].append(solvent)
    data["Yield_%"].append(yld)

# ==========================================================
# SAVE DATA
# ==========================================================
df = pd.DataFrame(data)
df.to_csv(OUTPUT_PATH, index=False)

print(f"✅ Generated dataset saved to: {OUTPUT_PATH}")
print(f"📊 Total entries: {len(df):,}")
print(f"🔬 Columns: {list(df.columns)}")
print("\nSample preview:")
print(df.head())
