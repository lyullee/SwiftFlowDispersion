"""Apply the same gas mass input at the BAM cryogenic vapor temperature in SwiftFlow."""
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from time import perf_counter

import numpy as np

from screen import ROOT,FROZEN,PROBES,OUTPUT_SECONDS,config,verify,write
sys.path.insert(0,str(FROZEN/"src"))


def run(case):
    from swiftflow_dispersion.scenario import run_hydrogen_case
    target=ROOT/"swift_cold"/case["id"]
    target.mkdir(parents=True,exist_ok=True)
    out=target/"summary.json"
    if out.exists():
        return json.loads(out.read_text())
    setup=config(case)
    setup["source"]["temperature_k_by_interval"]=[20.37]
    setup["plume_coupling"]={"ground_heat_w_m2_k":20.,"ground_temperature_k":293.15,
                            "buoyancy_length_m":.75,"buoyancy_model":"mixture_inertia"}
    write(target/"input.json",setup)
    start=perf_counter()
    result=run_hydrogen_case(setup,target/"fields.npz",profile=True)
    elapsed=perf_counter()-start
    assert abs(result["balance_error_kg"])<1.e-7
    assert abs(result["cold_enthalpy_balance_error_j"])<.05
    with np.load(target/"fields.npz") as a:
        probes=a["receptor_point_volpct"]
        peak=a["volume_above_4volpct_m3"]
        assert np.isfinite(probes).all()
    entry=dict(case,wall_s=elapsed,max_volume_m3=float(peak.max()),
               probe_peaks_volpct=dict(zip(PROBES,probes.max(axis=0).tolist(),strict=True)),
               critical_probe=bool((probes>=4.).any()),
               exceedance_probe_seconds=int((probes>=4.).sum()*OUTPUT_SECONDS),
               mass_balance_kg=result["balance_error_kg"],
               cold_residual_j=result["cold_enthalpy_balance_error_j"])
    write(out,entry)
    print(case["id"],round(elapsed,3),entry["max_volume_m3"],entry["critical_probe"],flush=True)
    return entry


if __name__=="__main__":
    verify()
    cases=json.loads((ROOT/"cases.json").read_text())
    start=perf_counter()
    with ProcessPoolExecutor(max_workers=4) as pool:
        values=list(pool.map(run,cases))
    write(ROOT/"swift_cold_results.json",dict(workers=4,wall_s=perf_counter()-start,results=values))
