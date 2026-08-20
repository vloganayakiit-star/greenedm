# =============================================================================
# GreenEDM -- Step 4: Carbon Tracking & GreenScore Computation
# File: step4_carbon_greenscore.py
# =============================================================================

import numpy as np
import pandas as pd
import pickle, time, os
import warnings
warnings.filterwarnings("ignore")

from sklearn.metrics import f1_score
from codecarbon import EmissionsTracker

INDIA_GRID_INTENSITY = 0.708  # kgCO2eq per kWh
LAMBDA       = 1000
N_INFERENCE  = 10000


# =============================================================================
# STEP 4A: MEASURE INFERENCE ENERGY WITH CODECARBON
# =============================================================================
def measure_energy(model, X_test, model_name, n_calls=N_INFERENCE,
                   is_torch=False, is_keras=False):
    print(f"\n  Measuring energy for: {model_name}")

    os.makedirs("greenedm_outputs/carbon_logs", exist_ok=True)

    tracker = EmissionsTracker(
        project_name       = f"GreenEDM_{model_name}",
        output_dir         = "greenedm_outputs/carbon_logs",
        output_file        = f"{model_name}_emissions.csv",
        measure_power_secs = 0.5,
        log_level          = "warning",
        save_to_file       = True,
        tracking_mode      = "machine"
    )

    repeat = max(1, n_calls // len(X_test))
    X_inf  = np.tile(X_test, (repeat, 1))[:n_calls]

    start = time.time()
    tracker.start()

    if is_torch:
        import torch
        model.eval()
        with torch.no_grad():
            X_t = torch.FloatTensor(X_inf)
            _   = model(X_t)
    elif is_keras:
        _ = model.predict(X_inf, verbose=0, batch_size=256)
    else:
        _ = model.predict(X_inf)

    emissions_kg = tracker.stop()
    elapsed      = time.time() - start

    energy_kwh = emissions_kg / INDIA_GRID_INTENSITY
    e_inf      = energy_kwh / n_calls
    carbon_g   = emissions_kg * 1000
    carbon_per = carbon_g / n_calls
    latency_ms = (elapsed / n_calls) * 1000

    print(f"    E_inf (per pred) : {e_inf*10000:.4f} x 10-4 kWh")
    print(f"    Carbon (per pred): {carbon_per:.4f} gCO2eq")
    print(f"    Latency          : {latency_ms:.2f} ms")

    return {
        "energy_kwh_total" : energy_kwh,
        "e_inf_kwh"        : e_inf,
        "carbon_total_g"   : carbon_g,
        "carbon_per_inf_g" : carbon_per,
        "latency_ms"       : latency_ms,
    }


# =============================================================================
# STEP 4B: COMPUTE GREENSCORE
# =============================================================================
def compute_greenscore(f1, e_inf_kwh, lam=LAMBDA):
    gs = f1 / (1 + lam * e_inf_kwh)
    return round(gs, 4)


# =============================================================================
# STEP 4C: GET MODEL SIZE
# =============================================================================
def get_model_size_mb(model_name):
    paths = [
        f"greenedm_outputs/model_{model_name}.pkl",
        f"greenedm_outputs/nn_teacher.keras",
        f"greenedm_outputs/nn_quantized.pt",
    ]
    for p in paths:
        if os.path.exists(p):
            return round(os.path.getsize(p) / (1024 * 1024), 2)
    return 0.0


# =============================================================================
# STEP 4D: FULL EVALUATION
# =============================================================================
def full_evaluation(models_dict, X_test, y_test):
    results = []

    for model_name, info in models_dict.items():
        model    = info["model"]
        is_torch = info.get("is_torch", False)
        is_keras = info.get("is_keras", False)

        if is_torch:
            import torch
            model.eval()
            with torch.no_grad():
                X_t   = torch.FloatTensor(X_test)
                out   = model(X_t)
                preds = torch.argmax(out, dim=1).numpy()
        elif is_keras:
            preds = (model.predict(X_test, verbose=0) > 0.5).astype(int).flatten()
        else:
            preds = model.predict(X_test)

        f1 = f1_score(y_test, preds, zero_division=0)

        energy_info = measure_energy(
            model, X_test, model_name,
            n_calls=N_INFERENCE,
            is_torch=is_torch,
            is_keras=is_keras
        )

        gs = compute_greenscore(f1, energy_info["e_inf_kwh"])

        row = {
            "Model"         : model_name,
            "F1_score"      : round(f1, 4),
            "E_inf_kwh_e4"  : round(energy_info["e_inf_kwh"] * 10000, 4),
            "Carbon_gCO2eq" : round(energy_info["carbon_per_inf_g"], 4),
            "Latency_ms"    : round(energy_info["latency_ms"], 2),
            "Model_size_MB" : get_model_size_mb(model_name.replace("_c", "")),
            "GreenScore"    : gs,
        }
        results.append(row)
        print(f"    GreenScore: {gs:.4f}")

    return pd.DataFrame(results)


# =============================================================================
# STEP 4E: ANNUAL CARBON SAVINGS
# =============================================================================
def estimate_annual_savings(df_base, df_comp, daily_predictions=50000):
    print("\n" + "=" * 60)
    print("STEP 4E: Annual Carbon Savings at LMS Scale")
    print("=" * 60)

    for _, base_row in df_base.iterrows():
        name     = base_row["Model"]
        comp_row = df_comp[df_comp["Model"] == f"{name}_c"]
        if comp_row.empty:
            continue
        comp_row    = comp_row.iloc[0]
        base_annual = base_row["Carbon_gCO2eq"] * daily_predictions * 365 / 1000
        comp_annual = comp_row["Carbon_gCO2eq"] * daily_predictions * 365 / 1000
        reduction   = base_annual - comp_annual
        pct         = reduction / base_annual * 100
        print(f"  {name}: {reduction:,.1f} kg CO2eq saved/year ({pct:.1f}% reduction)")


# =============================================================================
# MAIN
# =============================================================================
if __name__ == "__main__":
    print("=" * 60)
    print("GREENEDM -- STEP 4: CARBON TRACKING & GREENSCORE")
    print("=" * 60)

    X_test = np.load("greenedm_outputs/X_test_sel.npy")
    y_test = np.load("greenedm_outputs/y_test.npy")

    import torch

    def load_pkl(name):
        with open(f"greenedm_outputs/model_{name}.pkl", "rb") as f:
            return pickle.load(f)

    models_dict = {
        "DT"        : {"model": load_pkl("DT"),        "is_torch": False, "is_keras": False},
        "DT_c"      : {"model": load_pkl("DT_c"),      "is_torch": False, "is_keras": False},
        "RF"        : {"model": load_pkl("RF"),        "is_torch": False, "is_keras": False},
        "RF_c"      : {"model": load_pkl("RF_c"),      "is_torch": False, "is_keras": False},
        "XGBoost"   : {"model": load_pkl("XGBoost"),   "is_torch": False, "is_keras": False},
        "XGBoost_c" : {"model": load_pkl("XGBoost_c"), "is_torch": False, "is_keras": False},
        "SVM"       : {"model": load_pkl("SVM"),       "is_torch": False, "is_keras": False},
        "SVM_c"     : {"model": load_pkl("SVM_c"),     "is_torch": False, "is_keras": False},
    }

    try:
        models_dict["NN"] = {"model": load_pkl("NN"), "is_torch": False, "is_keras": False}
    except Exception:
        print("  NN baseline .pkl not found -- skipping")

    try:
        from step3_model_compression import TorchMLP
        input_dim = X_test.shape[1]
        nn_quant  = TorchMLP(input_dim, hidden_sizes=(64, 32))
        nn_quant.load_state_dict(torch.load("greenedm_outputs/nn_quantized.pt"))
        models_dict["NN_c"] = {"model": nn_quant, "is_torch": True, "is_keras": False}
    except Exception as e:
        print(f"  NN_c not loaded: {e}")

    df_results = full_evaluation(models_dict, X_test, y_test)

    df_base = df_results[~df_results["Model"].str.endswith("_c")].reset_index(drop=True)
    df_comp = df_results[df_results["Model"].str.endswith("_c")].reset_index(drop=True)

    estimate_annual_savings(df_base, df_comp, daily_predictions=50000)

    df_results.to_csv("greenedm_outputs/results_energy_greenscore.csv", index=False)

    print("\n" + "=" * 60)
    print("STEP 4 COMPLETE")
    print(df_results.to_string(index=False))
    print("\nSaved: greenedm_outputs/results_energy_greenscore.csv")
    print("=" * 60)
