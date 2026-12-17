"""Audit publication figures and ranking metrics from the frozen BAM pilot."""
import csv
from hashlib import sha256
import json
from pathlib import Path
import re

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np
from scipy.stats import spearmanr,kendalltau

from screen import ROOT,BOXES,SIZE,LOCATIONS,PROBES,verify,write


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def rank(cases):
    return sorted(cases,key=lambda row:(-row["critical_probe"],-row["max_volume_m3"],row["id"]))


def measure(cohort,truth,important,extended):
    selected=set(cohort)
    return dict(retained=len(selected),critical_hits=len(selected&truth),
                critical_misses=sorted(truth-selected),top8_hits=len(selected&important),
                top8_misses=sorted(important-selected),top_with_ties_hits=len(selected&extended),
                top_with_ties_misses=sorted(extended-selected))


def geometry_model():
    payload={"provenance":"BAM Drachhausen Trial 5 literature plan, simplified buildings",
             "units":"m","axis":"+x north, +y west (facility-coordinate convention)",
             "extent":SIZE,"boxes_xy_length_width_height":BOXES,"source_cases_xyz":LOCATIONS,
             "virtual_probes_xyz":PROBES}
    write(ROOT/"facility_geometry.json",payload)
    vnames=[]
    faces=((1,2,3,4),(5,8,7,6),(1,5,6,2),(2,6,7,3),(3,7,8,4),(4,8,5,1))
    with (ROOT/"facility.obj").open("w",encoding="ascii") as f:
        f.write("# BAM literature geometry in metres; grid-aligned reduced representation\n")
        for i,(x,y,w,d,h) in enumerate(BOXES):
            f.write(f"o Building_{i+1}\n")
            for z in (0,h):
                for p,q in ((x,y),(x+w,y),(x+w,y+d),(x,y+d)):
                    f.write(f"v {p} {q} {z}\n")
            for face in faces:
                f.write("f "+" ".join(str(j+i*8) for j in face)+"\n")


def paper_figures(comparisons, strata, record, value):
    plt.rcParams.update({"font.family":"DejaVu Sans","axes.spines.top":False,"axes.spines.right":False})
    fig,ax=plt.subplots(1,2,figsize=(11.0,4.3),layout="constrained")
    a=ax[0]
    for i,(x,y,w,d,h) in enumerate(BOXES):
        a.add_patch(Rectangle((x,y),w,d,facecolor="#aab5bf",edgecolor="#566675"))
        a.text(x+w/2,y+d/2,f"Building {i+1}",ha="center",va="center")
    for name,(x,y,z) in LOCATIONS.items():
        a.scatter(x,y,marker="*",s=95,color="#ba5835",zorder=3)
        a.annotate(name,(x,y),xytext=(4,-12),textcoords="offset points",fontsize=8)
    for i,(name,(x,y,z)) in enumerate(PROBES.items(),1):
        a.scatter(x,y,marker="s",s=23,color="#166d72")
        if i!=6:
            a.annotate("2/6" if i==2 else str(i),(x,y),xytext=(5,5),textcoords="offset points",fontsize=7)
    a.annotate("+x north",xy=(90,72),xytext=(72,72),arrowprops={"arrowstyle":"->","color":"#41494d"},fontsize=8)
    a.set(xlim=(0,SIZE[0]),ylim=(0,SIZE[1]),title="BAM Trial 5 reduced outdoor layout",
          xlabel="Local x (m)",ylabel="Local y (m)",aspect="equal")
    a.grid(alpha=.15)
    a=ax[1]
    colours={"upper":"#ba5835","boundary":"#247478","lower":"#627386"}
    for step,group in strata.items():
        rows=[r for r in comparisons if r["stratum"]==step]
        a.scatter([r["swift_m3"] for r in rows],[r["rans_m3"] for r in rows],
                  color=colours[step],s=35,label=step.capitalize(),alpha=.88)
    r=next(r for r in comparisons if r["rans_critical"])
    a.scatter(r["swift_m3"],r["rans_m3"],s=106,facecolors="none",edgecolors="#252525",linewidths=1.3)
    a.annotate("RANS: probe exceeds 4 vol%",(r["swift_m3"],r["rans_m3"]),xytext=(-140,28),
               textcoords="offset points",arrowprops={"arrowstyle":"-","color":"#454545"},fontsize=8)
    a.plot([0,350],[0,350],color="#999999",linestyle="--",linewidth=.8)
    a.set(xlim=(0,350),ylim=(0,285),xlabel="SwiftFlow peak 4 vol% cloud (m³)",
          ylabel="RANS-reference peak 4 vol% cloud (m³)",title="Same-input passive transport pilot")
    a.grid(alpha=.2)
    a.legend(frameon=False,loc="upper left",fontsize=8)
    for f in ("png","pdf"):
        fig.savefig(ROOT/f"figure_facility_ranking.{f}",dpi=185)
    plt.close(fig)

    fig=plt.figure(figsize=(8.1,5.2),layout="constrained")
    ax=fig.add_subplot(projection="3d")
    for x,y,w,d,h in BOXES:
        ax.bar3d(x,y,0,w,d,h,color="#a4b3c0",shade=False,alpha=.25)
    ident=value["id"]
    key=f"rans_{value['wind_from_deg']}_{round(value['wind_ref_m_s']*10)}.npz"
    pal=(("SwiftFlow (isothermal)",ROOT/"swift"/ident/"fields.npz","#bc6240"),
         ("RANS-reference",ROOT/key,"#19858a"))
    for tag,path,color in pal:
        with np.load(path) as data:
            if tag.startswith("Swift"):
                a=data["h2_volpct_from_mean"]
                counts=(a>=4.).sum(axis=(1,2,3))
                j=int(np.argmax(counts))
                indices=np.argwhere(a[j]>=4.)[:,::-1]
            else:
                a=data["frames_volpct"][:,:,list(data["ids"]).index(ident)]
                j=int(np.argmax((a>=4.).sum(axis=1)))
                indices=data["cell_ijk"][a[j]>=4.]
        coords=(indices+.5)*np.array([2.,2.,1.])
        ax.scatter(*coords.T,c=color,s=15,alpha=.75,label=f"{tag}, peak window {5*j}–{5*(j+1)} s")
    ax.set(xlabel="Local x (m)",ylabel="Local y (m)",zlabel="Height (m)",zlim=(0,16),xlim=(0,92),ylim=(8,72),
           title="Example 3D cloud cells at or above 4 vol%")
    ax.set_box_aspect((69,64,25))
    ax.view_init(elev=38,azim=-128)
    ax.legend(frameon=False,fontsize=8,loc="upper left")
    for f in ("png","pdf"):
        fig.savefig(ROOT/f"figure_cloud_example.{f}",dpi=185)
    plt.close(fig)


def main():
    verify()
    records=read(ROOT/"swift_results.json")
    sw={r["id"]:r for r in records["results"]}
    cold={r["id"]:r for r in read(ROOT/"swift_cold_results.json")["results"]}
    cf={}
    for path in ROOT.glob("rans_*.json"):
        if path.stem.count("_")==2:
            cf.update({r["id"]:r for r in read(path)["results"]})
    assert len(cf)==len(sw)==len(cold)==24 and set(cf)==set(sw)==set(cold)
    strata=read(ROOT/"selection.json")
    truth={r["id"] for r in cf.values() if r["critical_probe"]}
    reference=rank(cf.values())
    importance={r["id"] for r in reference[:8]}
    extended={r["id"] for r in reference if r["critical_probe"] or r["max_volume_m3"]>=reference[7]["max_volume_m3"]}
    volume={r["id"] for r in sorted(cf.values(),key=lambda r:(-r["max_volume_m3"],r["id"]))[:8]}
    assert list(r["id"] for r in rank(sw.values())[:8]) == strata["upper"]
    policies={}
    full=read(ROOT/"cost_full.json")
    baseline=full["wind_task_seconds"]+full["scalar_serial_wall_s"]
    for mode,keep in (("upper",strata["upper"]),("upper_boundary",strata["upper"]+strata["boundary"])):
        cost=read(ROOT/f"cost_{mode}.json")
        assert set(cost["labels"])==set(keep)
        total=cost["wind_task_seconds"]+cost["scalar_serial_wall_s"]+records["wall_s"]
        policies[mode]=dict(measure(keep,truth,importance,extended),rans_winds=len(cost["wind_groups"]),
                            baseline_cost_index_s=baseline,screen_and_reference_cost_index_s=total,
                            modeled_cost_change_pct=(total/baseline-1)*100,
                            volume_top8_hits=len(set(keep)&volume))
    summary=dict(swift_screen_wall_s=records["wall_s"],baseline_rans_cost_index_s=baseline,
                 policies=policies,strata={name:measure(ids,truth,importance,extended) for name,ids in strata.items()},
                 cfd_critical_ids=sorted(truth),cfd_top8_ids=sorted(importance),
                 cfd_tie_extended_ids=sorted(extended),top_cutoff_volume_m3=reference[7]["max_volume_m3"])
    ref_vol=[cf[id]["max_volume_m3"] for id in sw]
    report=[]
    for id,row in sw.items():
        s=next(name for name,entries in strata.items() if id in entries)
        report.append(dict(id=id,stratum=s,swift_m3=row["max_volume_m3"],cold_swift_m3=cold[id]["max_volume_m3"],
                           rans_m3=cf[id]["max_volume_m3"],swift_peak=max(row["probe_peaks_volpct"].values()),
                           cold_peak=max(cold[id]["probe_peaks_volpct"].values()),
                           rans_peak=max(cf[id]["probe_peaks_volpct"].values()),rans_critical=id in truth,
                           rans_high=id in importance,swift_case_wall_s=row["wall_s"]))
    for name,rows in (("swift",sw),("cold_swift",cold)):
        vals=[rows[id]["max_volume_m3"] for id in sw]
        summary[name]=dict(spearman=float(spearmanr(vals,ref_vol).statistic),
                           kendall=float(kendalltau(vals,ref_vol).statistic),
                           volume_mae_m3=float(np.mean(abs(np.subtract(vals,ref_vol)))),
                           flagged=sum(r["critical_probe"] for r in rows.values()),
                           top_policy=measure([r["id"] for r in rank(rows.values())[:8]],truth,importance,extended))
    if (ROOT/"cold96_results.json").exists():
        scaled=read(ROOT/"cold96_results.json")
        rows=scaled.pop("results")
        scaled.update(count=len(rows),flagged=sum(r["critical_probe"] for r in rows),
                      min_volume_m3=min(r["max_volume_m3"] for r in rows),
                      max_volume_m3=max(r["max_volume_m3"] for r in rows))
        summary["cold96"]=scaled
    with (ROOT/"scenario_comparison.csv").open("w",newline="",encoding="utf-8") as stream:
        writer=csv.DictWriter(stream,fieldnames=report[0])
        writer.writeheader()
        writer.writerows(report)
    geometry_model()
    paper_figures(report,strata,summary,reference[0])
    write(ROOT/"paper_metrics.json",summary)
    print(json.dumps(summary,indent=2))
    artifact_files=[path for path in ROOT.iterdir() if path.is_file() and path.name!="artifact_sha256.json"
                    and path.suffix not in (".log",)]
    write(ROOT/"artifact_sha256.json",{p.name:sha256(p.read_bytes()).hexdigest() for p in artifact_files})


if __name__=="__main__":
    main()
