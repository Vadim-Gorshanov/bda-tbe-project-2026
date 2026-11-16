from pathlib import Path
import pandas as pd
import numpy as np

DATA_PATH = Path(__file__).parent.parent / "data/tbe_finland.csv"

def load_data(reference_year=2010, include_2026=False):
    tbe = pd.read_csv(DATA_PATH)

    code_of_area = (tbe.dropna(subset=["area_code"])
                    .drop_duplicates("area")
                    .set_index("area")["area_code"])
    tbe["area_code"] = tbe["area"].map(code_of_area)
    assert tbe["area_code"].notna().all()

    recomputed = (1e5 * tbe["cases"] / tbe["population"]).round(2)
    assert np.allclose(recomputed, tbe["incidence_per_100k"])

    tbe["area_short"] = tbe["area"].str.removesuffix(" wellbeing services county")
    tbe["year_since_reference"] = tbe["year"] - reference_year

    return tbe if include_2026 else tbe[tbe["year"] <= 2025]
