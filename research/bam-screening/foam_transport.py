"""Conservative scalar transport on the actual exported OpenFOAM RANS face fluxes."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import math
import re
from time import perf_counter

import numpy as np
from scipy import sparse

from foam import CFD,VALUE,fields
from screen import (ROOT,SPACING,SIZE,CELLS,PROBES,PRESSURE,TEMPERATURE,OUTPUT_SECONDS,
                    END_SECONDS,LIMIT_SECONDS,write)

R=8.314462618
M_H2=.00201588
COEFF=100.*R*TEMPERATURE/(PRESSURE*M_H2)
V=np.prod(SPACING)
DM=7.2e-5
SC=.7


def numlist(path):
    raw=path.read_text(encoding="ascii")
    body=re.search(r"(?m)^\s*(\d+)\s*\(\s*([\d\s]+)\s*\)",raw)
    assert body,path
    numbers=np.fromstring(body.group(2),sep=" ",dtype=int)
    assert len(numbers)==int(body.group(1))
    return numbers


def boundary_flux(directory):
    mesh=(directory/"polyMesh/boundary").read_text(encoding="ascii")
    owners=numlist(directory/"polyMesh/owner")
    neighbors=numlist(directory/"polyMesh/neighbour")
    raw=(directory/"phi").read_text(encoding="ascii")
    phi=np.fromstring(VALUE.search(raw).group(1),sep=" ")
    assert len(neighbors)==len(phi)
    total=np.zeros(len(owners))
    total[:len(phi)]=phi
    for label,info in re.findall(r"(\w+)\s*\{([^{}]*startFace[^{}]+)\}",mesh,re.S):
        s=int(re.search(r"startFace\s+(\d+);",info).group(1))
        n=int(re.search(r"nFaces\s+(\d+);",info).group(1))
        block=re.search(rf"\b{label}\s*\{{([^{{}}]+)\}}",raw,re.S).group(1)
        m=re.search(r"value\s+nonuniform\s+List<scalar>\s+\d+\s*\((.*?)\)\s*;",block,re.S)
        if m:
            values=np.fromstring(m.group(1),sep=" ")
            assert len(values)==n
        else:
            values=float(re.search(r"value\s+uniform\s+([^;]+);",block).group(1))
        total[s:s+n]=values
    return owners,neighbors,total


def carrier(directory,sc=SC):
    centers=fields(directory/"C",3)
    dims=np.asarray(SPACING)
    ijk=np.rint(centers/dims-.5).astype(int)
    np.testing.assert_allclose((ijk+.5)*dims,centers,atol=1.e-9,rtol=0.)
    assert (ijk>=0).all() and (ijk<np.asarray(CELLS)).all()
    assert len(np.unique(ijk,axis=0))==len(ijk)
    owner,nei,phi=boundary_flux(directory)
    edge=len(nei)
    left=owner[:edge]
    right=nei
    flow=phi[:edge]
    exit_=phi[edge:]
    div=np.bincount(owner,phi,minlength=len(centers))-np.bincount(right,flow,minlength=len(centers))
    assert np.max(abs(div))/V<.005, np.max(abs(div))/V
    nu=fields(directory/"nut",1)
    assert np.min(nu)>=0.
    # Orthogonal finite volumes on the actual OpenFOAM faces. The harmonic
    # conductance contracts to the arithmetic value for equal material.
    a,b=DM+nu[left]/sc,DM+nu[right]/sc
    delta=np.linalg.norm(centers[left]-centers[right],axis=1)
    diffusion=(2*a*b/(a+b))*(V/delta**2)
    pos=np.maximum(flow,0.)+diffusion
    neg=np.maximum(-flow,0.)+diffusion
    outgoing=np.bincount(owner[edge:],np.maximum(exit_,0.),minlength=len(centers))
    n=len(centers)
    diag=outgoing+np.bincount(left,pos,minlength=n)+np.bincount(right,neg,minlength=n)
    ids=np.arange(n)
    op=sparse.coo_matrix((np.r_[pos,neg,-diag]/V,(np.r_[right,left,ids],np.r_[left,right,ids])),
                          shape=(n,n)).tocsr()
    return op,diag/V,centers,ijk,outgoing,dict(divergence_max_s_1=float(np.max(abs(div))/V),
                        divergence_l1_m3_s=float(np.abs(div).sum()),outflow_m3_s=float(outgoing.sum()),
                        dt_cfl_max=float(.75*V/diag.max()),sc_t=sc)


def discretized(op,diag,source,exits,supplying,*,cfl=.65,max_dt=.25,ends_s=None):
    """Return identical bin averages and verify the conservative mass ledger."""
    high=source.copy()
    ends=np.full(high.shape[-1],END_SECONDS) if ends_s is None else np.asarray(ends_s)
    if (ends.shape!=(high.shape[-1],) or not np.isfinite(ends).all()
            or np.any((ends<=0.)| (ends>LIMIT_SECONDS) | (ends % OUTPUT_SECONDS != 0.))):
        raise ValueError("Release times must be positive output-window boundaries")
    n=max(1,int(math.ceil(OUTPUT_SECONDS/(min(max_dt,cfl/diag.max())))))
    step=OUTPUT_SECONDS/n
    current=np.zeros_like(high)
    bins=[]
    escaped=np.zeros(high.shape[-1])
    dose=np.zeros_like(escaped)
    prepared=op*step
    for bin_time in range(0,LIMIT_SECONDS,OUTPUT_SECONDS):
        emission=high*(bin_time<ends)
        dose+=OUTPUT_SECONDS*emission.sum(axis=0)*V
        mean=np.zeros_like(high)
        for _ in range(n):
            prior=current
            escaped+=step*(exits@prior)
            current=prior+prepared@prior+step*emission
            mean+=.5*(prior+current)/n
        bins.append(mean)
    answer=np.stack(bins)
    assert answer.min()>-1.e-11
    residual=(current.sum(axis=0)*V+escaped-dose)
    np.testing.assert_allclose(dose,np.asarray(supplying)*ends,atol=1.e-9,rtol=0.)
    np.testing.assert_allclose(residual,0.,atol=1.e-8,rtol=0.)
    return answer,step,residual


def calculate(pair,cases,suffix="",*,sc=SC,cfl=.65,flow_override=None,max_dt=.25):
    angle,speed=pair
    flow=flow_override or CFD/f"logwind_{angle}_{round(speed*10)}"
    output=ROOT/f"rans_{angle}_{round(speed*10)}{suffix}.json"
    if output.exists():
        return json.loads(output.read_text())
    start=perf_counter()
    op,rate,centers,ijk,exits,checks=carrier(flow,sc)
    assert all(p in cases[0] for p in ("position","rate_kg_s"))
    selected=[c for c in cases if (c["wind_from_deg"],c["wind_ref_m_s"])==pair]
    q=np.asarray([c["rate_kg_s"] for c in selected])
    emission=np.zeros((len(centers),len(selected)))
    for j,case in enumerate(selected):
        hit=np.flatnonzero(np.linalg.norm(centers-case["position"],axis=1)<1.e-6)
        assert len(hit)==1,(hit,case["position"])
        emission[hit,j]=q[j]/V
    samples=[]
    for label,xyz in PROBES.items():
        found=np.flatnonzero(np.linalg.norm(centers-xyz,axis=1)<1.e-6)
        assert len(found)==1,label
        samples.extend(found)
    mass,dt,residual=discretized(op,rate,emission,exits,q,cfl=cfl,max_dt=max_dt)
    elapsed=perf_counter()-start
    C=np.clip(mass*COEFF,0.,100.)
    results=[]
    for j,case in enumerate(selected):
        concentration=C[:,:,j]
        at_probes=concentration[:,samples]
        volume=(concentration>=4.).sum(axis=1)*V
        results.append(dict(case,max_volume_m3=float(volume.max()),probe_peaks_volpct=dict(zip(
                     PROBES,at_probes.max(axis=0).tolist(),strict=True)),
                     critical_probe=bool((at_probes>=4.).any()),
                     exceedance_probe_seconds=int((at_probes>=4.).sum()*OUTPUT_SECONDS),
                     mass_balance_kg=float(residual[j])))
    setup=json.loads((flow/"flow.json").read_text(encoding="utf-8"))
    report=dict(flow=setup,scalar_batch_s=elapsed,scalar_steps=round(LIMIT_SECONDS/dt),dt_s=dt,
                **checks,results=results)
    write(output,report)
    np.savez_compressed(output.with_suffix(".npz"),cell_ijk=ijk,
                        frames_volpct=C.astype(np.float32),ids=[c["id"] for c in selected])
    print(output.name,round(elapsed,3),
          [(r["id"],r["max_volume_m3"],r["critical_probe"]) for r in results],flush=True)
    return report


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--one",action="store_true")
    p.add_argument("--policy",choices=("full","upper","upper_boundary"))
    p.add_argument("--sensitivity",action="store_true")
    args=p.parse_args()
    cases=json.loads((ROOT/"cases.json").read_text(encoding="utf-8"))
    choices=sorted({(r["wind_from_deg"],r["wind_ref_m_s"]) for r in cases})
    if args.policy:
        selection=json.loads((ROOT/"selection.json").read_text())
        if args.policy!="full":
            keep=set(selection["upper"]+ (selection["boundary"] if args.policy=="upper_boundary" else []))
            cases=[c for c in cases if c["id"] in keep]
        active=sorted({(r["wind_from_deg"],r["wind_ref_m_s"]) for r in cases})
        first=perf_counter()
        reports=[calculate(pair,cases,f"_policy_{args.policy}") for pair in active]
        write(ROOT/f"cost_{args.policy}.json",dict(
            scalar_serial_wall_s=perf_counter()-first,labels=[r["id"] for r in cases],
            wind_groups=active,ran_case_count=len(cases),
            wind_task_seconds=sum(r["flow"]["wall_s"] for r in reports),
            scalar_task_seconds=sum(r["scalar_batch_s"] for r in reports)))
        return
    if args.sensitivity:
        for sc in (.5,1.):
            calculate(choices[0],cases,f"_sc{sc}",sc=sc,cfl=.325)
        calculate(choices[0],cases,"_dt0125",max_dt=.125)
        return
    active=choices[:1] if args.one else choices
    with ThreadPoolExecutor(max_workers=2) as pool:
        list(pool.map(lambda pair:calculate(pair,cases),active))


if __name__=="__main__":
    main()
