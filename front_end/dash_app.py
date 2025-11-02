import dash
from dash import html, dcc, Input, Output, State
import plotly.express as px
import numpy as np
import pandas as pd
import joblib
from tensorflow.keras.models import load_model
from rdkit import Chem
from rdkit.Chem import AllChem
from functools import lru_cache
import webbrowser
from threading import Timer

# ==============================
# Load model and scaler
# ==============================
MODEL_PATH = "models/yield_predictor_model.keras"
SCALER_PATH = "models/scaler.pkl"

print("🔹 Loading model and scaler...")
model = load_model(MODEL_PATH)
scaler = joblib.load(SCALER_PATH)

# ==============================
# Helper functions
# ==============================

def smiles_to_fingerprint(smiles, n_bits=2048):
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return np.zeros(n_bits)
    fp = AllChem.GetMorganFingerprintAsBitVect(mol, 2, nBits=n_bits)
    return np.array(fp)


@lru_cache(maxsize=10000)
def predict_yield(temp, catalyst, smiles):
    """Cached prediction for smoother UI."""
    fp = smiles_to_fingerprint(smiles)
    X_input = np.concatenate(([temp, catalyst], fp))
    X_scaled = scaler.transform([X_input])
    pred = model.predict(X_scaled, verbose=0)
    return float(pred[0][0])


def generate_graph(graph_type, temp, catalyst, smiles):
    """Generate the graph with minimal recomputation."""
    if graph_type == "temp":
        temps = np.linspace(0, 1000, 30)
        inputs = np.array([[t, catalyst] + smiles_to_fingerprint(smiles).tolist() for t in temps])
        X_scaled = scaler.transform(inputs)
        preds = model.predict(X_scaled, verbose=0).flatten()
        preds = np.clip(preds, 0, 100)
        df = pd.DataFrame({"Temperature (°C)": temps, "Yield (%)": preds})
        fig = px.line(df, x="Temperature (°C)", y="Yield (%)",
                      title="Temperature vs Predicted Yield", template="plotly_dark")
    else:
        cats = np.linspace(0.1, 10, 30)
        inputs = np.array([[temp, c] + smiles_to_fingerprint(smiles).tolist() for c in cats])
        X_scaled = scaler.transform(inputs)
        preds = model.predict(X_scaled, verbose=0).flatten()
        preds = np.clip(preds, 0, 100)
        df = pd.DataFrame({"Catalyst (%)": cats, "Yield (%)": preds})
        fig = px.line(df, x="Catalyst (%)", y="Yield (%)",
                      title="Catalyst% vs Predicted Yield", template="plotly_dark")

    fig.update_traces(line=dict(color="#66fcf1", width=3))
    fig.update_layout(transition_duration=500)
    return fig


# ==============================
# Dash App Layout
# ==============================
app = dash.Dash(__name__)
app.title = "AI Green Reaction Optimizer"

app.layout = html.Div(
    style={"backgroundColor": "#0b0c10", "color": "#66fcf1", "fontFamily": "Arial", "padding": "20px"},
    children=[
        html.H1("🧪 AI Green Reaction Optimizer", style={"textAlign": "center", "color": "#45a29e"}),

        html.Div([
            html.Label("Temperature (°C):"),
            dcc.Slider(0, 1000, 10, value=250, marks=None,
                       tooltip={"placement": "bottom", "always_visible": True}, id="temp-slider"),

            html.Label("Catalyst (%)"),
            dcc.Slider(0.1, 10, 0.1, value=2.0, marks=None,
                       tooltip={"placement": "bottom", "always_visible": True}, id="cat-slider"),

            html.Label("Solvent SMILES:"),
            dcc.Input(id="solvent-input", type="text", placeholder="e.g., CCO", value="CCO",
                      style={"width": "30%", "marginBottom": "20px"}),

            html.Button("🔍 Predict Yield", id="predict-btn", n_clicks=0,
                        style={"backgroundColor": "#45a29e", "color": "white", "border": "none",
                               "padding": "10px 20px", "borderRadius": "8px", "cursor": "pointer"}),

            html.Div(id="output-yield", style={"marginTop": "20px", "fontSize": "22px", "textAlign": "center"}),

            html.Hr(),

            html.Label("📊 Choose Graph Type:"),
            dcc.Dropdown(
                id="graph-type",
                options=[
                    {"label": "Temperature vs Yield", "value": "temp"},
                    {"label": "Catalyst% vs Yield", "value": "cat"},
                ],
                value="temp", clearable=False,
                style={"width": "50%", "margin": "auto", "color": "black"},
            ),

            dcc.Graph(id="yield-graph", style={"height": "500px", "marginTop": "30px"}),
        ], style={"maxWidth": "800px", "margin": "auto"})
    ]
)

# ==============================
# Callbacks
# ==============================

@app.callback(
    Output("output-yield", "children"),
    Output("yield-graph", "figure"),
    Input("predict-btn", "n_clicks"),
    State("temp-slider", "value"),
    State("cat-slider", "value"),
    State("solvent-input", "value"),
    State("graph-type", "value"),
)
def update_prediction(n_clicks, temp, catalyst, smiles, graph_type):
    if n_clicks == 0:
        raise dash.exceptions.PreventUpdate

    predicted_yield = predict_yield(temp, catalyst, smiles)
    predicted_yield = np.clip(predicted_yield, 0, 100)
    fig = generate_graph(graph_type, temp, catalyst, smiles)

    return f"✅ Predicted Yield: {predicted_yield:.2f}%", fig


# ==============================
# Auto Open in Browser
# ==============================
def open_browser():
    webbrowser.open_new("http://127.0.0.1:8050")

if __name__ == "__main__":
    Timer(1, open_browser).start()
    app.run(debug=False, port=8050)
