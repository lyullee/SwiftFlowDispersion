"""Build OpenFOAM 1912 RANS meshes and independent transient scalar cases."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import math
from pathlib import Path
import re
import subprocess
from time import perf_counter

import numpy as np

from screen import ROOT,SIZE,BOXES,SPACING,OUTPUT_SECONDS,END_SECONDS,LIMIT_SECONDS,PROBES

CFD=ROOT/"foam"
CONTAINER="swiftflow-bam-foam"
R=8.314462618
M_H2=.00201588
T=293.15
P=101325.
NAMES=("west","east","south","north","ground","top","buildings")
VALUE=re.compile(r"internalField\s+nonuniform\s+List<scalar>\s+\d+\s*\((.*?)\)\s*;",re.S)
VECTOR=re.compile(r"internalField\s+nonuniform\s+List<vector>\s+\d+\s*\((.*?)\)\s*;",re.S)


def header(name,kind="dictionary",location=""):
    return 'FoamFile { version 2.0; format ascii; class '+kind+'; object '+name+'; }\n'


def put(path,text):
    path.write_text(header(path.name)+text,encoding="ascii")


def blockmesh(directory, *, spacing=SPACING, top=SIZE[2]):
    axes=([0,24,74,98],[0,12,26,50,64,80],[0,11,top])
    vertices=[]
    def idx(i,j,k): return (k*6+j)*4+i
    for z in axes[2]:
        for y in axes[1]:
            for x in axes[0]:
                vertices.append((x,y,z))
    def valid(i,j,k):
        return 0<=i<3 and 0<=j<5 and 0<=k<2 and (k!=0 or i!=1 or j not in (1,3))
    faces={key:[] for key in NAMES}
    blocks=[]
    fidx=((0,4,7,3),(1,2,6,5),(0,1,5,4),(3,7,6,2),(0,3,2,1),(4,5,6,7))
    pos=((-1,0,0),(1,0,0),(0,-1,0),(0,1,0),(0,0,-1),(0,0,1))
    def entry(sequence): return "("+" ".join(map(str,sequence))+")"
    for k in range(2):
        for j in range(5):
            for i in range(3):
                if not valid(i,j,k): continue
                section=(idx(i,j,k),idx(i+1,j,k),idx(i+1,j+1,k),idx(i,j+1,k),
                         idx(i,j,k+1),idx(i+1,j,k+1),idx(i+1,j+1,k+1),idx(i,j+1,k+1))
                size=[round((a[q+1]-a[q])/d) for a,q,d in zip(axes,(i,j,k),spacing,strict=True)]
                blocks.append("hex "+entry(section)+" "+entry(size)+" simpleGrading (1 1 1)")
                for face,offset,name in zip(fidx,pos,NAMES,strict=False):
                    p,q,r=(i+offset[0],j+offset[1],k+offset[2])
                    if valid(p,q,r): continue
                    surface=name if not(0<=p<3 and 0<=q<5 and 0<=r<2) else "buildings"
                    faces[surface].append(entry([section[v] for v in face]))
    bcs=[]
    for name,faces_here in faces.items():
        kind="wall" if name in ("ground","buildings") else "patch"
        bcs.append(f"{name} {{ type {kind}; faces ("+" ".join(faces_here)+"); }")
    put(directory/"system/blockMeshDict","convertToMeters 1;\nvertices ("+" ".join(map(entry,vertices))+
        ");\nblocks (\n"+"\n".join(blocks)+"\n);\nboundary (\n"+"\n".join(bcs)+"\n);\nmergePatchPairs ();\n")


def field(path,name,kind,dim,internal,bcs):
    fmt=" ".join(f"{k} {{ {v} }}" for k,v in bcs.items())
    (path/name).write_text(header(name,kind)+f"dimensions [{dim}];\ninternalField uniform {internal};\n"
                           f"boundaryField {{ {fmt} }}\n",encoding="ascii")


def solver_control(directory,application,end,dt,write_step):
    put(directory/"system/controlDict",f"""application {application};
startFrom startTime; startTime 0; stopAt endTime; endTime {end};
deltaT {dt}; writeControl timeStep; writeInterval {write_step};
purgeWrite 0; writeFormat ascii; writePrecision 9; writeCompression off;
timeFormat general; timePrecision 8; runTimeModifiable false;
""")


def make_wind(directory,direction,speed, *, spacing=SPACING, top=SIZE[2]):
    for name in ("0","constant","system"):
        (directory/name).mkdir(parents=True,exist_ok=True)
    blockmesh(directory, spacing=spacing, top=top)
    # BAM local +x is north, local +y is west.
    az=math.radians(direction)
    u=-speed*math.cos(az)
    v=speed*math.sin(az)
    uv=f"({u:.9g} {v:.9g} 0)"
    inlet={"west":u>0,"east":u<0,"south":v>0,"north":v<0}
    wall={"ground","buildings"}
    bcs={}
    pressure={}
    for side in NAMES:
        if side in wall:
            bcs[side]="type noSlip;"
        elif side=="top":
            bcs[side]="type slip;"
        elif inlet[side]:
            bcs[side]=(f"type atmBoundaryLayerInletVelocity; flowDir ({u/speed:.9g} {v/speed:.9g} 0); "
                       f"zDir (0 0 1); Uref {speed}; Zref .9; z0 uniform .01; d uniform 0; "
                       f"zGround uniform 0; value uniform {uv};")
        else:
            bcs[side]=f"type inletOutlet; inletValue uniform {uv}; value uniform {uv};"
        pressure[side]="type fixedValue; value uniform 0;" if side in inlet and not inlet[side] else "type zeroGradient;"
    field(directory/"0","U","volVectorField","0 1 -1 0 0 0 0",uv,bcs)
    field(directory/"0","p","volScalarField","0 2 -2 0 0 0 0","0",pressure)
    ke=1.5*(.10*speed)**2
    eps=.09**.75*ke**1.5/1.
    for f,dim,val,func in (("k","0 2 -2 0 0 0 0",ke,"kqRWallFunction"),
                          ("epsilon","0 2 -3 0 0 0 0",eps,"epsilonWallFunction"),
                          ("nut","0 2 -1 0 0 0 0",0.,"nutkWallFunction")):
        boundary={}
        for side in NAMES:
            if side in wall:
                boundary[side]=f"type {func}; value uniform {val:.9g};"
            elif side=="top" or f=="nut":
                boundary[side]="type zeroGradient;" if f!="nut" else "type calculated; value uniform 0;"
            elif inlet[side]:
                boundary[side]=f"type fixedValue; value uniform {val:.9g};"
            else:
                boundary[side]=f"type inletOutlet; inletValue uniform {val:.9g}; value uniform {val:.9g};"
        field(directory/"0",f,"volScalarField",dim,f"{val:.9g}",boundary)
    put(directory/"constant/transportProperties","transportModel Newtonian;\nnu [0 2 -1 0 0 0 0] 1.5e-5;\n")
    put(directory/"constant/turbulenceProperties","simulationType RAS;\nRAS { RASModel kEpsilon; turbulence on; printCoeffs on; }\n")
    solver_control(directory,"simpleFoam",320,1,320)
    put(directory/"system/fvSchemes","""ddtSchemes { default steadyState; }
gradSchemes { default Gauss linear; }
divSchemes { default none; div(phi,U) bounded Gauss upwind; div(phi,k) bounded Gauss upwind;
div(phi,epsilon) bounded Gauss upwind; div((nuEff*dev2(T(grad(U))))) Gauss linear; }
laplacianSchemes { default Gauss linear orthogonal; }
interpolationSchemes { default linear; }
snGradSchemes { default orthogonal; }
wallDist { method meshWave; }
""")
    put(directory/"system/fvSolution","""solvers {
p { solver GAMG; tolerance 1e-8; relTol 0.05; smoother GaussSeidel; }
"(U|k|epsilon)" { solver smoothSolver; smoother symGaussSeidel; tolerance 1e-8; relTol .05; }
}
SIMPLE { nNonOrthogonalCorrectors 0; }
relaxationFactors { fields { p .3; } equations { U .7; k .6; epsilon .6; } }
""")


def fields(path,axis):
    text=path.read_text(encoding="ascii")
    match=(VECTOR if axis==3 else VALUE).search(text)
    if match:
        return np.fromstring(match.group(1).replace("("," ").replace(")"," "),sep=" ").reshape(-1,axis) if axis==3 else np.fromstring(match.group(1),sep=" ")
    uniform=re.search(r"internalField\s+uniform\s+([^;]+);",text)
    assert uniform,(path,text[:400])
    return float(uniform.group(1))


def execute(directory,name,run):
    # Transfer case files by name to a Linux-native directory for consistent timings.
    remote="/work/"+directory.name
    def shell(*args):
        return subprocess.run(("docker",*args),capture_output=True,text=True,encoding="utf-8",errors="replace",check=True)
    shell("exec",CONTAINER,"mkdir","-p",remote)
    shell("cp",str(directory)+"/.",f"{CONTAINER}:{remote}/")
    env='source /usr/share/openfoam/etc/bashrc >/dev/null 2>&1; cd '+remote+'; '+run
    t=perf_counter()
    result=subprocess.run(("docker","exec",CONTAINER,"bash","-lc",env),capture_output=True,text=True,encoding="utf-8",errors="replace")
    wall=perf_counter()-t
    (directory/f"{name}.log").write_text(result.stdout+"\n"+result.stderr,encoding="utf-8")
    if result.returncode:
        raise RuntimeError(f"{directory.name} / {name}: {result.stdout[-1500:]} {result.stderr[-1500:]}")
    return wall,remote


def fetch(remote,source,dest):
    subprocess.run(("docker","cp",f"{CONTAINER}:{remote}/{source}",str(dest)),check=True,
                   stdout=subprocess.DEVNULL,stderr=subprocess.PIPE)


def wind_task(pair):
    i,s=pair
    directory=CFD/f"logwind_{i}_{round(s*10)}"
    directory.mkdir(parents=True,exist_ok=True)
    if (directory/"flow.json").exists():
        return pair
    make_wind(directory,i,s)
    wall,remote=execute(directory,"flow","blockMesh > mesh.log 2>&1 && simpleFoam > flow.txt 2>&1 && postProcess -func writeCellCentres -time 320 && echo solved; status=$?; tail -30 flow.txt; exit $status")
    for name in ("320/U","320/nut","320/C","320/phi","constant/polyMesh","mesh.log"):
        fetch(remote,name,directory/Path(name).name)
    flow=fields(directory/"U",3)
    c=fields(directory/"C",3)
    assert len(c)==len(flow) and np.isfinite(flow).all()
    (directory/"flow.json").write_text(json.dumps(dict(wall_s=wall,cells=len(c),max_speed_m_s=float(np.linalg.norm(flow,axis=1).max())),indent=2),encoding="utf-8")
    print("wind",pair,wall,len(c),flush=True)
    return pair


def main():
    args=argparse.ArgumentParser(description=__doc__)
    args.add_argument("--one",action="store_true")
    args.add_argument("--remaining",action="store_true")
    opt=args.parse_args()
    CFD.mkdir(exist_ok=True)
    cases=json.loads((ROOT/"cases.json").read_text(encoding="utf-8"))
    winds=sorted({(c["wind_from_deg"],c["wind_ref_m_s"]) for c in cases})
    with ThreadPoolExecutor(max_workers=3) as pool:
        list(pool.map(wind_task,winds[:1] if opt.one else winds[1:] if opt.remaining else winds))


if __name__=="__main__":
    main()
