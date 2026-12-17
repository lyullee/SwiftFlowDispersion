"""Freeze and screen the reduced BAM Trial 5 site with the current SwiftFlow."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import itertools
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from time import perf_counter

import numpy as np

STUDY=Path(__file__).resolve().parent
ROOT=Path(os.environ.get("SWIFTFLOW_BAM_OUTPUT_DIR", STUDY / "replay")).resolve()
ROOT.mkdir(parents=True, exist_ok=True)
REPO=STUDY.parent.parent/"GasDispersion3D"
FROZEN=ROOT/"swiftflow-frozen"
BOXES=((24,12,50,14,11),(24,50,50,14,11))
SPACING=(2.,2.,1.)
SIZE=(98,80,30)
CELLS=tuple(int(a/b) for a,b in zip(SIZE,SPACING,strict=True))
LIMIT_SECONDS=90
OUTPUT_SECONDS=5
END_SECONDS=45
TEMPERATURE=293.15
PRESSURE=101325.
LOCATIONS={"gap": (33.,33.,.5),"end": (77.,39.,.5)}
PROBES={"bay_west":(25.,33.,1.5),"bay_middle":(49.,39.,1.5),"bay_east":(69.,43.,1.5),
        "bay_exit":(81.,43.,1.5),"outer_walk":(81.,61.,1.5),"roof_level":(49.,39.,11.5)}
RATES=(.03246,.06492)


def write(p,data):
    p.write_text(json.dumps(data,indent=2,allow_nan=False)+"\n",encoding="utf-8")


def freeze():
    if FROZEN.exists():
        verify()
        return
    FROZEN.mkdir()
    shutil.copytree(REPO/"src",FROZEN/"src",ignore=shutil.ignore_patterns("__pycache__","*.pyc","*.nbc","*.nbi","*.egg-info"))
    shutil.copy2(REPO/"pyproject.toml",FROZEN/"pyproject.toml")
    files=sorted(p for p in FROZEN.rglob("*") if p.is_file())
    index={str(p.relative_to(FROZEN)).replace(os.sep,"/"):sha256(p.read_bytes()).hexdigest() for p in files}
    def git(*args):
        return subprocess.check_output(("git","-C",str(REPO),*args),encoding="utf-8").strip()
    write(ROOT/"freeze.json",dict(commit=git("rev-parse","HEAD"),status=git("status","--porcelain"),sha256=index))
    verify()


def verify():
    original=json.loads((ROOT/"freeze.json").read_text(encoding="utf-8"))
    for path,digest in original["sha256"].items():
        assert sha256((FROZEN/path).read_bytes()).hexdigest()==digest,path


def lattice():
    for d,s,p,q in itertools.product((15,70,135),(.5,1.),LOCATIONS,RATES):
        yield dict(id=f"w{d:03d}_u{round(10*s):02d}_{p}_q{round(100000*q):04d}",
                   wind_from_deg=d,wind_ref_m_s=s,position=LOCATIONS[p],position_id=p,
                   rate_kg_s=q,release_end_s=END_SECONDS,run_end_s=LIMIT_SECONDS)


def config(case):
    d=case["wind_from_deg"]
    velocity=case["wind_ref_m_s"]
    return dict(cells=CELLS,spacing_m=SPACING,boxes=BOXES,ambient={"temperature_k":TEMPERATURE,"pressure_pa":PRESSURE},
                wind={"speed_m_s":velocity,"from_deg":d,"reference_height_m":.9,"roughness_m":.01,
                      "grid_x_bearing_deg":0.,"wake_model":"deficit"},
                source={"mode":"prescribed_vapor","times_s":[0.,END_SECONDS],
                        "rates_kg_s":[case["rate_kg_s"]],"vapor_xyz_m":case["position"],
                        "temperature_k_by_interval":[TEMPERATURE],"minimum_temperature_k":20.37},
                plume_coupling={},duration_s=LIMIT_SECONDS,output_interval_s=OUTPUT_SECONDS,max_step_s=.25,
                compile_flux=True,output_mode="field",output_compression_level=1,
                receptors=[dict(id=k,point_diagnostic_xyz_m=v,
                    lower_xyz_m=[x-.1 for x in v],upper_xyz_m=[x+.1 for x in v]) for k,v in PROBES.items()])


def run(case):
    from swiftflow_dispersion.scenario import run_hydrogen_case
    directory=ROOT/"swift"/case["id"]
    directory.mkdir(parents=True,exist_ok=True)
    path=directory/"summary.json"
    if path.is_file():
        return json.loads(path.read_text(encoding="utf-8"))
    setup=config(case)
    write(directory/"input.json",setup)
    start=perf_counter()
    result=run_hydrogen_case(setup,directory/"fields.npz",profile=True)
    elapsed=perf_counter()-start
    assert abs(result["balance_error_kg"])<1.e-7
    with np.load(directory/"fields.npz") as archive:
        probes=archive["receptor_point_volpct"]
        peak=archive["volume_above_4volpct_m3"]
        assert np.isfinite(probes).all()
    entry=dict(case,wall_s=elapsed,max_volume_m3=float(max(peak)),
               probe_peaks_volpct=dict(zip(PROBES,probes.max(axis=0).tolist(),strict=True)),
               critical_probe=bool(np.any(probes>=4)),
               exceedance_probe_seconds=int((probes>=4.).sum()*OUTPUT_SECONDS),mass_balance_kg=result["balance_error_kg"])
    write(path,entry)
    print(case["id"],round(elapsed,2),entry["max_volume_m3"],entry["critical_probe"],flush=True)
    return entry


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--workers",type=int,default=4)
    p.add_argument("--freeze-only",action="store_true")
    args=p.parse_args()
    freeze()
    if args.freeze_only:
        return
    sys.path.insert(0,str(FROZEN/"src"))
    tasks=list(lattice())
    write(ROOT/"cases.json",tasks)
    start=perf_counter()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        results=list(pool.map(run,tasks))
    write(ROOT/"swift_results.json",dict(wall_s=perf_counter()-start,workers=args.workers,results=results))
    # Flag contact cases before ranking the others by flammable volume.
    ranks=sorted(results,key=lambda q:(-q["critical_probe"],-q["max_volume_m3"],q["id"]))
    n=len(ranks)
    split={"upper":[r["id"] for r in ranks[:n//3]],"boundary":[r["id"] for r in ranks[n//3:2*n//3]],
           "lower":[r["id"] for r in ranks[2*n//3:]]}
    write(ROOT/"selection.json",split)


if __name__=="__main__":
    main()
