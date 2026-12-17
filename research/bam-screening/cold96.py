"""Expand the frozen cryogenic-vapor screening on the same two-building geometry."""
from concurrent.futures import ProcessPoolExecutor
from itertools import product
import json
from time import perf_counter

from screen import END_SECONDS,LIMIT_SECONDS,LOCATIONS,RATES,ROOT,verify,write
from cold import run

DIRECTIONS=(15,45,70,100,135,180,225,270)
SPEEDS=(.5,1.,1.5)


def main():
    verify()
    cases=[]
    for d,u,loc,q in product(DIRECTIONS,SPEEDS,LOCATIONS,RATES):
        index=f"w{d:03d}_u{round(10*u):02d}_{loc}_q{round(q*100000):04d}"
        cases.append(dict(id=index,wind_from_deg=d,wind_ref_m_s=u,position=LOCATIONS[loc],
                          position_id=loc,rate_kg_s=q,release_end_s=END_SECONDS,run_end_s=LIMIT_SECONDS))
    write(ROOT/"cold96_cases.json",cases)
    existing={c["id"] for c in cases if (ROOT/"swift_cold"/c["id"]/"summary.json").exists()}
    assert (ROOT/"swift_cold_results.json").is_file(), "Complete the initial 24 cold scenarios first."
    start=perf_counter()
    with ProcessPoolExecutor(max_workers=4) as pool:
        rows=list(pool.map(run,cases))
    write(ROOT/"cold96_results.json",dict(batch_wall_s=perf_counter()-start,
               workers=4,reused_summary_count=len(existing),new_cases=len(rows)-len(existing),results=rows))


if __name__=="__main__":
    main()
