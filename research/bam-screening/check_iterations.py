"""Repeat the criticality check after doubling the RANS flow iterations."""
import json

from foam import CFD,ROOT,fetch
from foam_transport import calculate
from screen import write


def main():
    folder=CFD/"logwind_15_5_i640"
    folder.mkdir(exist_ok=True)
    remote="/work/logwind_15_5_i640"
    for field in ("640/U","640/nut","640/C","640/phi","flow640.txt","constant/polyMesh"):
        output=folder / field.split("/")[-1]
        if not output.exists():
            fetch(remote,field,output)
    write(folder/"flow.json",dict(solver="simpleFoam",iterations=640,reference_case="logwind_15_5",
                                  wall_s=None,intermediate_step=320))
    cases=json.loads((ROOT/"cases.json").read_text())
    calculate((15,.5),cases,"_iterations640",flow_override=folder)


if __name__=="__main__":
    main()
