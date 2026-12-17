"""Verify frozen sources, cohort definition and field-derived study metrics."""
import json
from hashlib import sha256

import numpy as np

from screen import ROOT,STUDY,verify,CELLS


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def main():
    source=read(STUDY/"study-source.json")
    for name,digest in source["engine_sha256"].items():
        assert sha256((STUDY.parent.parent/name).read_bytes()).hexdigest()==digest,name
    if not (ROOT/"artifact_sha256.json").is_file():
        published=read(STUDY/"paper_metrics.json")
        assert published["policies"]["upper"]["top8_hits"]==6
        assert published["policies"]["upper_boundary"]["top8_hits"]==8
        assert len(read(STUDY/"cold96_results.json")["results"])==96
        print("Verified released engine hashes and published result summaries")
        return
    verify()
    manifest=read(ROOT/"artifact_sha256.json")
    for name,digest in manifest.items():
        assert sha256((ROOT/name).read_bytes()).hexdigest()==digest,name
    families=read(ROOT/"selection.json")
    population=read(ROOT/"cases.json")
    ids={r["id"] for r in population}
    assert len(ids)==24
    assert [len(set(v)) for v in families.values()]==[8,8,8]
    assert set.union(*(set(v) for v in families.values()))==ids
    large=read(ROOT/"cold96_results.json")
    assert len({r["id"] for r in large["results"]})==96
    audit=read(ROOT/"paper_metrics.json")
    assert audit["policies"]["upper"]["top8_hits"]==6
    assert audit["policies"]["upper_boundary"]["top8_hits"]==8
    reviewed=set()
    warnings=[]
    for f in ROOT.glob("rans_*.json"):
        if f.stem.count("_")!=2:
            continue
        rs=read(f)
        assert max(abs(q["mass_balance_kg"]) for q in rs["results"])<1.e-8
        with np.load(f.with_suffix(".npz")) as exported:
            assert exported["frames_volpct"].shape==(18,54950,4)
            mask=exported["cell_ijk"]
            frames=exported["frames_volpct"]
            for n,k in enumerate(exported["ids"]):
                reviewed.add(str(k))
                brief=next(q for q in rs["results"] if q["id"]==k)
                result=frames[...,n]
                assert (result>=0.).all() and (result<=100.).all()
                assert float(np.count_nonzero(result>=4.,axis=1).max()*4.)==brief["max_volume_m3"]
                with np.load(ROOT/"swift"/str(k)/"fields.npz") as s:
                    c=s["h2_volpct_from_mean"]
                    assert c.shape==(18,*CELLS[::-1])
                    selected=c[:,mask[:,2],mask[:,1],mask[:,0]]
                    assert np.nanmax(selected)>0.
                    assert not s["solid"][mask[:,2],mask[:,1],mask[:,0]].any()
                    missing=(~np.isfinite(selected)).sum(axis=1)
                    if missing.any():
                        lower=s["volume_above_4volpct_m3"]
                        upper=lower+4*missing
                        assert lower.max()==upper.max()
                        warnings.append(dict(id=str(k),invalid_fluid_cell_windows=int(missing.sum()),
                                             peak_lower_m3=float(lower.max()),peak_upper_m3=float(upper.max())))
    assert reviewed==ids
    critical=audit["cfd_critical_ids"][0]
    flags=[]
    for suffix in ("","_dt0125","_iterations640","_sc0.5","_sc1.0"):
        f=ROOT/f"rans_15_5{suffix}.json"
        flags.append(next(q["critical_probe"] for q in read(f)["results"] if q["id"]==critical))
    assert flags==[True,True,True,True,False]
    print(f"Verified {len(manifest)} study artifacts, 24 paired fields and 96 cold cases")
    print("Diagnostic bounds",warnings)


if __name__=="__main__":
    main()
