"""Run two bundled LH2 releases with one wind and prioritize their equipment exposure."""
import argparse
from importlib.resources import files
import json
from pathlib import Path

import numpy as np
from swiftflow_dispersion.exposure_screen import exposure_summary, screen_exposures
from swiftflow_dispersion.scenario import run_hydrogen_case
from swiftflow_dispersion.wind_library import PreparedWind


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output_dir", type=Path)
    args = parser.parse_args()
    output = args.output_dir
    output.mkdir()
    case = json.loads(files("swiftflow_dispersion").joinpath("demo_data/synthetic_hydrogen.json").read_text())
    case["receptors"] = [{
        "id": "equipment-a", "lower_xyz_m": [11., 12., 0.], "upper_xyz_m": [12., 13., .75],
        "point_diagnostic_xyz_m": [11.5, 12.5, .375],
    }]
    wind = PreparedWind.build(case)
    wind.save(output / "wind.npz")
    outcomes = {}
    for label, scale in (("small", .5), ("larger", 1.)):
        inputs = dict(case, source=dict(case["source"], rates_kg_s=[
            scale * rate for rate in case["source"]["rates_kg_s"]
        ]))
        (output / f"{label}.json").write_text(json.dumps(inputs, indent=2) + "\n", encoding="utf-8")
        path = output / f"{label}.npz"
        run_hydrogen_case(inputs, path, prepared_wind=wind)
        with np.load(path, allow_pickle=False) as field:
            outcomes[label] = exposure_summary(field["volume_above_4volpct_m3"][None, :],
                                                field["receptor_point_volpct"][None, :, :],
                                                field["time_bounds_s"])
    for label, result in outcomes.items():
        print(label, result)
    print("Review order:", screen_exposures(outcomes, budget=1))


if __name__ == "__main__":
    main()
