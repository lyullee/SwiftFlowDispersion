"""Score facility screening, frozen carrier sensitivity, and published cold comparisons."""
import argparse
import csv
from hashlib import sha256
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import spearmanr

from screen import OUTPUT_SECONDS, PROBES, LIMIT_SECONDS, write
from swiftflow_dispersion.exposure_screen import exposure_summary, screen_exposures

FLAVORS = ("swift_base", "rans", "swift_mix", "rans_mix", "rans_reference_0.7")
LABELS = ("SwiftFlow", "RANS wind only", "RANS mixing only", "RANS wind + mixing", "Reference")
SCS = (.5, .7, 1.)
COLORS = ("#667789", "#137f85", "#f39042", "#244da1", "#101820")


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def rmse(a, b):
    return float(np.sqrt(np.mean((a - b) ** 2)))


def compare(path, rows):
    cuts = {}
    for sc in SCS:
        truth = {k: q[f"rans_reference_{sc}"] for k, q in rows.items()}
        important = sorted(truth, key=lambda k: (-truth[k]["volume_m3"], k))
        top = set(important[:8])
        cutoff = truth[important[7]]["volume_m3"]
        strict = {name for name, r in truth.items() if r["volume_m3"] > cutoff}
        tied = {name for name, r in truth.items() if r["volume_m3"] >= cutoff}
        positive = {name for name, r in truth.items() if r["site_duration_s"] > 0.}
        cuts[str(sc)] = dict(top8=sorted(top), strictly_above_cutoff=sorted(strict), top_with_ties=sorted(tied), positive=sorted(positive))
    ref = np.array([q["rans_reference_0.7"]["volume_m3"] for q in rows.values()])
    ref_trace = np.array([q["rans_reference_0.7"]["trace_volpct"] for q in rows.values()])
    ref_peak = np.array([q["rans_reference_0.7"]["site_peak_volpct"] for q in rows.values()])
    accuracy = {}
    for model in FLAVORS:
        volume = np.array([q[model]["volume_m3"] for q in rows.values()])
        trace = np.array([q[model]["trace_volpct"] for q in rows.values()])
        peak = np.array([q[model]["site_peak_volpct"] for q in rows.values()])
        accuracy[model] = dict(volume_mae_m3=float(np.abs(volume-ref).mean()),
                               volume_rank_spearman=float(spearmanr(volume, ref).statistic),
                               trace_rmse_volpct=rmse(trace, ref_trace),
                               site_peak_mae_volpct=float(np.abs(peak-ref_peak).mean()),
                               positive_cases=sorted(k for k, r in rows.items() if r[model]["site_duration_s"] > 0.))
    time = np.arange(0., LIMIT_SECONDS, OUTPUT_SECONDS)
    bounds = np.c_[time, time+OUTPUT_SECONDS]
    modes = {"baseline": ("swift_base",), "mixing_only": ("swift_mix",),
             "cached_nominal": ("rans_mix",), "two_winds": ("swift_mix", "rans_mix"),
             "closure_envelope": tuple(f"rans_reference_{sc}" for sc in SCS)}
    policies = {}
    for label, family in modes.items():
        cases = {name: exposure_summary(
            [[quant[tag]["volume_m3"]] * len(time) for tag in family],
            [quant[tag]["trace_volpct"] for tag in family], bounds,
        ) for name, quant in rows.items()}
        for budget in (8, 16):
            kept = screen_exposures(cases, budget)
            scores = {sc: {key: len(set(kept) & set(wanted))
                           for key, wanted in target.items()} for sc, target in cuts.items()}
            policies[f"{label}_{budget}"] = dict(selected=kept, retained=len(kept), validation=scores,
                                                 review_cases=sorted(k for k, e in cases.items() if e.needs_review),
                                                 wind_disagreement=sorted(k for k, e in cases.items() if e.unresolved))
    target_id = "w015_u05_gap_q6492"
    with (path / "screening_comparison.csv").open("w", encoding="utf8", newline="") as stream:
        columns = ["case", "model", "max_volume_m3", "site_peak_volpct", "site_exceedance_s"]
        writer = csv.writer(stream)
        writer.writerow(columns)
        for key, entry in rows.items():
            for model, value in entry.items():
                writer.writerow([key, model, value["volume_m3"], value["site_peak_volpct"], value["site_duration_s"]])
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.2), layout="constrained")
    ax = axes[0]
    lim = max(float(ref.max()), max(v["swift_base"]["volume_m3"] for v in rows.values())) * 1.12
    ax.plot([0, lim], [0, lim], "--", color="0.7", lw=1)
    for model, label, color in zip(FLAVORS[:-1], LABELS[:-1], COLORS, strict=False):
        ax.scatter(ref, [q[model]["volume_m3"] for q in rows.values()], s=23, label=label, color=color, alpha=.75)
    ax.set(xlabel="Reference cloud volume (m$^3$)", ylabel="SwiftFlow cloud volume (m$^3$)",
           title="24 equal-input isothermal scenarios")
    ax.legend(loc="upper left", fontsize=8)
    ax = axes[1]
    for model, label, color in zip(FLAVORS, LABELS, COLORS, strict=True):
        v = np.asarray(rows[target_id][model]["trace_volpct"])
        ax.step(np.r_[time, LIMIT_SECONDS], np.r_[v[:, 0], v[-1, 0]],
                where="post", label=label, lw=1.6, color=color, ls="--" if label == "Reference" else "-")
    ax.axhline(4., ls=":", color=".35", lw=1)
    ax.legend(loc="upper right", fontsize=7)
    ax.set(xlabel="Time since release (s)", ylabel="Hydrogen at bay west (vol%)",
           title="Previously missed virtual probe")
    fig.savefig(path / "wind_and_mixing.png", dpi=180)
    fig.savefig(path / "wind_and_mixing.pdf")
    return dict(accuracy=accuracy, reference_cases=cuts, policies=policies,
                focal_case={key: {k: v[k] for k in ("volume_m3", "site_peak_volpct", "site_duration_s")}
                            for key, v in rows[target_id].items()})


def cold_scores(path):
    results = load(path / "trial5_cold_comparison.json")
    common = set.intersection(*(set((p["sensor"], p["time_s"]) for p in r["paired"]
                                      if p["prediction"] is not None) for r in results))
    assert common
    score = []
    for row in results:
        pairs = [p for p in row["paired"] if (p["sensor"], p["time_s"]) in common]
        obs, flacs, values = np.array([(p["observed"], p["flacs"], p["prediction"]) for p in pairs]).T
        positive = obs >= 4.
        one = {k: row[k] for k in ("axis_deg", "wind", "drift", "peak_volume_m3", "total_wall_s")}
        one.update(predicted_rmse=rmse(obs, values), flacs_rmse=rmse(obs, flacs), against_flacs=rmse(flacs, values),
                   hit=int(np.sum(positive & (values >= 4.))), miss=int(np.sum(positive & (values < 4.))),
                   false=int(np.sum(~positive & (values >= 4.))),
                   observed_positive=int(positive.sum()), flacs_hit=int(np.sum(positive & (flacs >= 4.))),
                   flacs_false=int(np.sum(~positive & (flacs >= 4.))),
                   paired_windows=len(pairs), observed_window_s=float(5. * positive.sum()),
                   predicted_window_s=float(5. * (values >= 4.).sum()),
                   mass_residual_kg=row["summary"]["balance_error_kg"],
                   cold_residual_j=row["summary"]["cold_enthalpy_balance_error_j"])
        for source, name in ((values, "swift"), (obs, "observed"), (flacs, "flacs")):
            stations = {}
            for sensor in sorted({p["sensor"] for p in pairs}):
                indices = [i for i, p in enumerate(pairs) if p["sensor"] == sensor]
                samples = [pairs[i]["time_s"] for i in indices if source[i] >= 4.]
                stations[sensor] = dict(duration_s=5. * len(samples), first_s=min(samples, default=None))
            one[name + "_probes"] = stations
        score.append(one)
    fig, panels = plt.subplots(2, 2, figsize=(10, 6.2), sharex=True, sharey=True, layout="constrained")
    for (bearing, sensor), ax in zip(((0, "1"), (0, "18"), (330, "1"), (330, "18")), panels.flat, strict=True):
        on = next(r for r in results if r["axis_deg"] == bearing and r["wind"] == "rans" and r["drift"])
        off = next(r for r in results if r["axis_deg"] == bearing and r["wind"] == "rans" and not r["drift"])
        pairs = sorted((s for s in on["paired"] if s["sensor"] == sensor), key=lambda s: s["time_s"])
        before = sorted((s for s in off["paired"] if s["sensor"] == sensor), key=lambda s: s["time_s"])
        t = [r["time_s"] for r in pairs]
        for series, name, color in (([r["observed"] for r in pairs], "Observed", COLORS[4]),
                                    ([r["flacs"] for r in pairs], "Published FLACS", COLORS[0]),
                                    ([r["prediction"] for r in before], "Frozen wind", COLORS[2]),
                                    ([r["prediction"] for r in pairs], "RANS wind + drift", COLORS[3])):
            ax.plot(t, series, lw=1.5, label=name, color=color)
        ax.axhline(4., ls=":", color=".45")
        ax.set(title=f"Reconstructed axis {bearing:03d}\u00b0, sensor {sensor}")
    panels[0, 0].legend(loc="upper right", fontsize=7)
    fig.supxlabel("Time since release (s)")
    fig.supylabel("Hydrogen concentration (vol%)")
    fig.savefig(path / "trial5_cold.png", dpi=180)
    fig.savefig(path / "trial5_cold.pdf")
    return score


def other_scores(path):
    source = path / "ffi_downward_comparison.json"
    if not source.exists():
        return None
    rows = []
    data = load(source)
    for case in data:
        selected = case["paired"]
        obs, flacs, values = np.array([(p["observed"], p["flacs"], p["predicted"]) for p in selected]).T
        rows.append(dict(test=case["test"], drift=case["drift"], count=len(obs), wall_s=case["wall_s"],
                         observed_rmse=rmse(obs, values), flacs_rmse=rmse(obs, flacs),
                         against_flacs=rmse(flacs, values), peak=max(case["peak_volpct"].values()),
                         predicted_duration_s=max(case["duration_s"].values()),
                         positive_sensors={k: v for k, v in case["duration_s"].items() if v > 0.}))
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    path = args.output
    rows = {k: v for artifact in sorted(path.glob("cross_*.json"))
            for k, v in load(artifact)["cases"].items()}
    assert len(rows) == 24
    artifacts = sorted((path / "winds").glob("*.npz"))
    write(path / "wind_sha256.json", {p.name: sha256(p.read_bytes()).hexdigest() for p in artifacts})
    output = compare(path, rows)
    output["cold_trial5"] = cold_scores(path)
    output["ffi_downward"] = other_scores(path)
    if (path / "reuse_summary.json").is_file():
        output["reuse"] = load(path / "reuse_summary.json")
    write(path / "combined_scores.json", output)


if __name__ == "__main__":
    main()
