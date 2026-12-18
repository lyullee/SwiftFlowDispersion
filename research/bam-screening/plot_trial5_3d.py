"""Plot the same BAM Trial 5 time window with and without plume drift."""
import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np


def draw(root, time_s):
    fig = plt.figure(figsize=(11, 7.6), layout="constrained")
    for index, (bearing, drift) in enumerate(((0, 0), (0, 1), (330, 0), (330, 1)), start=1):
        folder = root / f"trial5_axis{bearing:03d}"
        case = json.loads((root / f"trial5_axis{bearing:03d}_input.json").read_text())
        with np.load(folder / f"rans_feedback_{drift}.npz") as a:
            hit = np.flatnonzero(np.isclose(a["time_bounds_s"].mean(axis=1), time_s))
            if len(hit) != 1:
                raise ValueError("Requested time must be a saved window midpoint")
            values = a["h2_volpct_from_mean"][hit[0]].transpose(2, 1, 0)
            x, y, z = [a[k] for k in ("x", "y", "z")]
        axes = fig.add_subplot(2, 2, index, projection="3d")
        axes.view_init(22, -65)
        xmax, ymin, ymax, zmax = 64., 10., 67., 14.
        for x0, y0, width, length, height in case["boxes"]:
            axes.bar3d(x0, max(ymin, y0), 0, min(xmax, x0 + width) - x0,
                       min(ymax, y0 + length) - max(ymin, y0), height,
                       color="#798d9c", alpha=.25, shade=True)
        visible = ((x <= xmax)[:, None, None] & ((y >= ymin) & (y <= ymax))[None, :, None]
                   & (z <= zmax)[None, None, :])
        i, j, k = np.where((values >= 4.) & visible)
        data = axes.scatter(x[i], y[j], z[k], c=values[i, j, k], cmap="plasma", vmin=4, vmax=14,
                            s=16, alpha=.83, depthshade=False)
        receptor = np.asarray([r["point_diagnostic_xyz_m"] for r in case["receptors"]])
        axes.scatter(*receptor.T, color="#253c57", s=19, marker="+", depthshade=False)
        axes.scatter(*case["source"]["vapor_xyz_m"], color="#06432b", s=34, marker="*", depthshade=False)
        axes.set(xlim=(0, xmax), ylim=(ymin, ymax), zlim=(0., zmax),
                 xlabel="Local x (m)", ylabel="Local y (m)",
                 zlabel="z (m)" if index % 2 else "", title=f"Reconstructed axis {bearing:03d}°  |  "
                                      + ("Buoyancy drift on" if drift else "Buoyancy drift off"))
        axes.set_box_aspect((64,57,24))
    fig.suptitle(f"BAM Trial 5 reconstruction  |  {time_s:.1f} s window midpoint", fontsize=15)
    fig.colorbar(data, ax=fig.axes, shrink=.62, pad=.015, label="Hydrogen (vol%)")
    fig.legend(handles=[Line2D([0], [0], marker="+", linestyle="", color="#253c57", label="Reconstructed probe"),
                        Line2D([0], [0], marker="*", linestyle="", color="#06432b", label="Vapor source")],
               loc="outside lower center", ncol=2, frameon=False)
    fig.savefig(root / "trial5_3d_clouds.png", dpi=180)
    fig.savefig(root / "trial5_3d_clouds.pdf")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--time", type=float, default=82.5)
    args = parser.parse_args()
    draw(args.output, args.time)
