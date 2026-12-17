"""Render archived cloud cells at identical times without spatial interpolation."""
from pathlib import Path
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from screen import ROOT
CASE="w015_u05_gap_q6492"
NAMES=("SwiftFlow · isothermal","OpenFOAM RANS · isothermal","SwiftFlow · 20.37 K source")
COLORS=("#de6632","#168c96","#7e55a7")
SPACING=np.array([2.,2.,1.])
VERT=np.array(((0,0,0),(1,0,0),(1,1,0),(0,1,0),(0,0,1),(1,0,1),(1,1,1),(0,1,1)))
FACES=((0,4,7,3),(1,2,6,5),(0,1,5,4),(3,7,6,2),(0,3,2,1),(4,5,6,7))
STEPS=((-1,0,0),(1,0,0),(0,-1,0),(0,1,0),(0,0,-1),(0,0,1))


def load():
    with np.load(ROOT/"swift"/CASE/"fields.npz") as a, \
         np.load(ROOT/"swift_cold"/CASE/"fields.npz") as b, \
         np.load(ROOT/"rans_15_5.npz") as r:
        times=a["time_bounds_s"]
        np.testing.assert_array_equal(times,b["time_bounds_s"])
        np.testing.assert_array_equal(times,np.c_[np.arange(0,90,5),np.arange(5,91,5)])
        index=list(r["ids"]).index(CASE)
        choices=([np.argwhere(f>=4.)[:,::-1] for f in a["h2_volpct_from_mean"]],
                 [r["cell_ijk"][f>=4.] for f in r["frames_volpct"][...,index]],
                 [np.argwhere(f>=4.)[:,::-1] for f in b["h2_volpct_from_mean"]])
    return times,choices


def exposed(cells):
    occupied=set(map(tuple,cells))
    result=[]
    for xyz in cells:
        points=(xyz+VERT)*SPACING
        for face,step in zip(FACES,STEPS,strict=True):
            if tuple(xyz+step) not in occupied:
                result.append(points[list(face)])
    return np.array(result).reshape(-1,4,3)


def buildings():
    site=json.loads((ROOT/"facility_geometry.json").read_text(encoding="utf-8"))
    output=[]
    for x,y,w,d,h in site["boxes_xy_length_width_height"]:
        corners=np.array([x,y,0])+VERT*np.array([w,d,h])
        output.extend(corners[list(f)] for f in FACES)
    return np.array(output),site


def mesh(polys,color,opacity,name):
    points=polys.reshape(-1,3)
    p=np.arange(0,len(points),4)
    return go.Mesh3d(x=points[:,0],y=points[:,1],z=points[:,2],
                     i=np.r_[p,p],j=np.r_[p+1,p+2],k=np.r_[p+2,p+3],
                     color=color,opacity=opacity,flatshading=True,name=name,hoverinfo="skip",
                     lighting={"ambient":.8,"diffuse":.65,"specular":.05},showlegend=False)


def run():
    t,choices=load()
    boxes,site=buildings()
    frames=[]
    default=10
    origin=site["source_cases_xyz"]["gap"]
    probe=site["virtual_probes_xyz"]["bay_west"]
    subplot=make_subplots(rows=1,cols=3,specs=[[{"type":"scene"}]*3],subplot_titles=NAMES)
    poly=[[exposed(c) for c in by_time] for by_time in choices]
    title="BAM outdoor trial geometry · 4 vol% hydrogen cloud cells"
    def foot(frame):
        values=[4*len(a[frame]) for a in choices]
        return (f"Same {t[frame,0]:.0f}–{t[frame,1]:.0f} s average · threshold volumes "
                f"{values[0]} / {values[1]} / {values[2]} m³")
    for j,name in enumerate(NAMES):
        subplot.add_trace(mesh(boxes,"#8b9bab",.32,"Buildings"),row=1,col=j+1)
        subplot.add_trace(mesh(poly[j][default],COLORS[j],.88,name),row=1,col=j+1)
        subplot.add_trace(go.Scatter3d(x=[origin[0],probe[0]],y=[origin[1],probe[1]],z=[origin[2],probe[2]],
              mode="markers",marker={"size":4,"symbol":["diamond","circle"],"color":["#bf592a","#202832"]},
              text=["Release cell center","West virtual probe"],hovertemplate="%{text}<extra></extra>",
              showlegend=False),row=1,col=j+1)
    for i,row in enumerate(t):
        frames.append(go.Frame(name=str(i),data=[mesh(poly[j][i],COLORS[j],.88,NAMES[j]) for j in range(3)],
                               traces=[1,4,7],layout={"title_text":title+"<br><sup>"+foot(i)+"</sup>"}))
    subplot.frames=frames
    subplot.update_scenes(xaxis={"title":"x north (m)","range":[8,83]},
                          yaxis={"title":"y west (m)","range":[10,67]},
                          zaxis={"title":"z (m)","range":[0,16]},aspectmode="manual",
                          aspectratio={"x":1.0,"y":.76,"z":.32},
                          camera={"eye":{"x":-1.32,"y":-.90,"z":1.64}})
    subplot.update_layout(height=615,margin={"l":0,"r":0,"t":130,"b":55},paper_bgcolor="white",
        title={"text":title+"<br><sup>"+foot(default)+"</sup>","x":.5},
        sliders=[{"active":default,"currentvalue":{"prefix":"5 s window: "},"pad":{"t":35},
                  "steps":[{"label":f"{a:.0f}–{b:.0f}","method":"animate",
                            "args":[[str(i)],{"mode":"immediate","frame":{"duration":0,"redraw":True},
                                              "transition":{"duration":0}}]} for i,(a,b) in enumerate(t)]}])
    subplot.write_html(ROOT/"bam_3d_interactive.html",include_plotlyjs=True,config={"displaylogo":False})

    fig=plt.figure(figsize=(13.2,4.9),layout="constrained")
    fig.suptitle("BAM outdoor test layout  |  Hydrogen concentration ≥ 4 vol%\n"+foot(default),fontsize=14)
    for j,label in enumerate(NAMES):
        ax=fig.add_subplot(1,3,j+1,projection="3d")
        ax.add_collection3d(Poly3DCollection(boxes,facecolors="#8b9bab",edgecolors="#536477",
                                            linewidths=.5,alpha=.23))
        ax.add_collection3d(Poly3DCollection(poly[j][default],facecolors=COLORS[j],
                                            edgecolors=COLORS[j],linewidths=.30,alpha=.63))
        ax.scatter(*origin,marker="D",s=18,c="#ca5425",depthshade=False)
        ax.scatter(*probe,marker="o",s=18,c="#282c31",depthshade=False)
        ax.view_init(elev=49,azim=-131)
        ax.set(xlim=(8,83),ylim=(10,67),zlim=(0,16),title=label,xlabel="x (m)",ylabel="y (m)",zlabel="z (m)")
        ax.set_box_aspect((75,57,24))
        ax.set_zticks([0,5,10,15])
        ax.tick_params(axis="z",labelsize=8,pad=0)
    fig.legend(handles=[Patch(color="#8b9bab",label="Buildings"),
                        plt.Line2D([],[],linestyle="none",marker="D",color="#ca5425",label="Release cell center"),
                        plt.Line2D([],[],linestyle="none",marker="o",color="#282c31",label="West virtual probe")],
               loc="outside lower center",ncols=3,frameon=False)
    fig.savefig(ROOT/"bam_3d_matched_window.png",dpi=175)
    fig.savefig(ROOT/"bam_3d_matched_window.pdf")
    print("50-55 s volumes (m3):", [4*len(a[default]) for a in choices])


if __name__=="__main__":
    run()
