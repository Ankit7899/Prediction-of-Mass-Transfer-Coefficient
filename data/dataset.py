import numpy as np
import pandas as pd

def generate_synthetic_kla_data(n_samples: int = 2000, random_state: int = 42) -> pd.DataFrame:
    """Create a synthetic dataset that mimics physical dependencies for kLa prediction."""
    rng = np.random.RandomState(random_state)
    rpm = rng.uniform(100, 2000, size=n_samples)
    gas_flowrate = rng.uniform(0.1, 10.0, size=n_samples)
    reactor_volume = rng.uniform(1.0, 500.0, size=n_samples)
    temperature = rng.uniform(10, 50, size=n_samples)
    impeller_diameter = rng.uniform(0.05, 0.5, size=n_samples)
    baffle_width = rng.choice([0, 10, 20, 30], size=n_samples)
    sparger_type = rng.choice(["ring", "porous", "single-hole"], size=n_samples)
    Re = rpm * impeller_diameter**2 / 1e-3
    geometric_factor = (impeller_diameter / np.cbrt(reactor_volume + 1e-3))
    kla_base = 0.001 * (rpm ** 0.7) * (gas_flowrate ** 0.4) * (geometric_factor ** 0.5)
    temp_factor = np.exp(0.02 * (temperature - 25))
    sparger_map = {"ring": 1.0, "porous": 1.4, "single-hole": 0.8}
    sparger_effect = np.vectorize(sparger_map.get)(sparger_type)
    kla = kla_base * temp_factor * sparger_effect
    noise = rng.normal(scale=0.05 * kla.mean(), size=n_samples)
    kla_noisy = np.maximum(kla + noise, 1e-6)
    df = pd.DataFrame({
        "rpm": rpm,
        "gas_flowrate": gas_flowrate,
        "reactor_volume": reactor_volume,
        "temperature": temperature,
        "impeller_diameter": impeller_diameter,
        "baffle_width": baffle_width,
        "sparger_type": sparger_type,
        "kLa": kla_noisy,
    })
    return df

def load_csv_dataset(path: str) -> pd.DataFrame:
    """Load a dataset from a CSV file."""
    return pd.read_csv(path)
