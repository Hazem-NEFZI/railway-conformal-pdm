"""Build REPORT.md and its figures from the result files.

Every number in the report is a placeholder ``{{key}}`` in ``docs/report_template.md``
filled from ``results/**``, so the text cannot drift from the experiments.  Tables
are generated here.  Unknown placeholders make the script fail.

Usage:  python experiments/make_report.py
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from railcp.conformal.anomaly import aggregate_pvalues  # noqa: E402
from railcp.data.metropt import METROPT2_FAILURES, METROPT3_FAILURES  # noqa: E402
from railcp.rul_uq import TWO_SIDED_METHODS, lower_bound_methods, two_sided_methods  # noqa: E402

FIG = ROOT / "results/figures"
PRED = ROOT / "results/cmapss/predictions"
ALPHA_FC = 0.1  # target miscoverage of the forecasting experiments
INK, BLUE, RED, GREY = "#10131a", "#0b4f8a", "#c1121f", "#8a909c"
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#888",
                     "axes.grid": True, "grid.color": "#eceef1", "figure.dpi": 150, "savefig.bbox": "tight"})

SHORT = {"MC dropout (Gaussian)": "MC dropout", "Deep ensemble (Gaussian)": "Deep ensemble",
         "Quantile regression (raw)": "Quantile regression", "Split CP (pooled windows)": "Split CP, pooled windows",
         "Unit-level CP": "Unit-level CP", "Unit-level normalized CP": "Unit-level normalized CP",
         "Unit-level CQR": "Unit-level CQR", "Unit-level Mondrian normalized CP": "Unit-level Mondrian CP"}


def pct(x, d=1):
    return "n/a" if x is None or (isinstance(x, float) and not np.isfinite(x)) else f"{100 * x:.{d}f} %"


def num(x, d=1):
    if x is None:
        return "n/a"
    if isinstance(x, float) and np.isinf(x):
        return "∞"
    return f"{x:.{d}f}"


def md_table(header, rows, align=None):
    align = align or ["l"] + ["r"] * (len(header) - 1)
    sep = ["---:" if a == "r" else "---" for a in align]
    return "\n".join(["| " + " | ".join(header) + " |", "| " + " | ".join(sep) + " |"] +
                     ["| " + " | ".join(str(c) for c in r) + " |" for r in rows])


# ----------------------------------------------------------------------------------- C-MAPSS
def cmapss(V: dict) -> None:
    ev = json.loads((ROOT / "results/cmapss/evaluation.json").read_text())
    tr = json.loads((ROOT / "results/cmapss/train_summary.json").read_text())
    subsets = list(ev)
    V["cmapss_subsets"] = ", ".join(subsets)

    # point accuracy
    rows = []
    for s in subsets:
        p = tr[s]["test_last_point_metrics"]
        n = tr[s]["n_units"]
        rows.append([s, n["train"], n["val"], n["cal"], n["test"], num(p["ensemble"]["rmse_capped"], 2), num(p["ensemble"]["rmse"], 2),
                     num(p["single_member"]["rmse_capped"], 2), num(p["ensemble"]["phm08_score"], 0)])
        V[f"rmse_capped.{s}"] = num(p["ensemble"]["rmse_capped"], 2)
        V[f"rmse.{s}"] = num(p["ensemble"]["rmse"], 2)
        V[f"n_cal.{s}"] = n["cal"]
    V["table.point"] = md_table(["Subset", "Train eng.", "Val. eng.", "Cal. eng.", "Test eng.", "RMSE (capped truth)",
                                 "RMSE (true RUL)", "RMSE, one member", "PHM08 score"], rows)

    # variance heads
    rows = []
    for s in subsets:
        logs = tr[s]["train_logs"]
        vh = [logs[f"member_{k}"]["variance_head"] for k in range(5) if "variance_head" in logs.get(f"member_{k}", {})]
        if vh:
            rows.append([s, num(np.mean([v["val_mean_sigma_cycles"] for v in vh]), 1),
                         pct(np.mean([v["val_coverage_gauss90"] for v in vh]))])
    V["table.varhead"] = md_table(["Subset", "Mean σ on validation engines (cycles)", "Gaussian 90 % coverage, validation"], rows)
    low = [(r[0], r[2]) for r in rows if float(r[2].split()[0]) < 87.0]
    near = [(r[0], r[2]) for r in rows if float(r[2].split()[0]) >= 87.0]
    def enum(items):
        parts = [f"{a} ({b})" for a, b in items]
        return parts[0] if len(parts) == 1 else ", ".join(parts[:-1]) + " and " + parts[-1]

    sent = []
    if low:
        sent.append("The Gaussian intervals are already over-confident on the held-out validation engines of "
                    + enum(low) + ", before any test data is seen.")
    if near:
        sent.append(("On " if low else "On the validation engines of ") + enum(near) + " they are close to the target.")
    V["varhead_sentence"] = " ".join(sent)

    # E3 two-sided + lower at alpha 0.1
    for kind, key in [("two_sided", "table.e3"), ("lower", "table.e3_lower")]:
        rows = []
        for m in TWO_SIDED_METHODS:
            row = [SHORT[m]]
            for s in subsets:
                d = ev[s]["resplit"]["0.1"][kind].get(m)
                if d is None:
                    row.append("n/a")
                    continue
                c = d["unit_avg_coverage"]
                cell = f"{100 * c['mean']:.1f} ({100 * c['q05']:.0f}–{100 * c['q95']:.0f})"
                if kind == "two_sided":
                    cell += f", {num(d['mean_width']['mean'], 0)}"
                    fi = d.get("frac_infinite", {}).get("mean", 0.0)
                    if fi > 0:
                        cell += f" ({pct(fi, 0)} ∞)"
                row.append(cell)
                V[f"e3.{kind}.{s}.{SHORT[m]}"] = pct(c["mean"])
                V[f"e3q05.{kind}.{s}.{SHORT[m]}"] = pct(c["q05"])
                if kind == "two_sided":
                    V[f"e3w.{s}.{SHORT[m]}"] = num(d["mean_width"]["mean"], 1)
                    V[f"e3pool.{s}.{SHORT[m]}"] = pct(d["pooled_coverage"]["mean"])
            rows.append(row)
        V[key] = md_table(["Method"] + subsets, rows)

    # E1 / E2 official test
    for proto, key in [("E1_test_last", "table.e1"), ("E2_test_all", "table.e2")]:
        rows = []
        for m in TWO_SIDED_METHODS:
            row = [SHORT[m]]
            for s in subsets:
                d = ev[s]["two_sided"]["0.1"][proto].get(m)
                if d is None:
                    row.append("n/a")
                    continue
                w = "∞" if d["frac_infinite"] == 1 else num(d["mean_width"], 0) + (f" ({pct(d['frac_infinite'], 0)} ∞)" if d["frac_infinite"] > 0 else "")
                row.append(f"{100 * d['coverage']:.1f}, {w}")
                V[f"{proto}.{s}.{SHORT[m]}"] = pct(d["coverage"])
            rows.append(row)
        V[key] = md_table(["Method"] + subsets, rows)

    # MC dropout repeatability (experiments/mc_dropout_repeatability.py)
    rp = ROOT / "results/cmapss/mc_dropout_repeatability.json"
    if rp.exists():
        rep = json.loads(rp.read_text())
        V["mcrep.ratio_med"] = f"{min(r['sigma_ratio_max_over_min']['median'] for r in rep.values()):.1f} to " \
                               f"{max(r['sigma_ratio_max_over_min']['median'] for r in rep.values()):.1f}"
        top = max(rep, key=lambda k: rep[k]["sigma_ratio_max_over_min"]["max"])
        V["mcrep.ratio_max"] = f"{rep[top]['sigma_ratio_max_over_min']['max']:.0f} on {top}"
        V["mcrep.cov"] = "; ".join(f"{s} {100 * min(r['e1_coverage_by_seed']):.0f}–{100 * max(r['e1_coverage_by_seed']):.0f} %"
                                   for s, r in rep.items())

    # finite-sample level of the unit-level quantile on a half split, and Mondrian bin sizes
    for s in subsets:
        n_half = tr[s]["n_units"]["cal"] // 2
        V[f"half.{s}"] = f"{n_half}"
        V[f"qlevel.{s}"] = pct(min(1.0, 0.9 * (n_half + 1) / n_half))
        cal_s = pd.read_parquet(PRED / f"{s}_cal.parquet")
        w = 1.0 / cal_s.groupby("unit")["unit"].transform("size")
        eq = w.groupby(pd.cut(cal_s.ens_mu, [-np.inf, 30, 60, 90, np.inf], right=False), observed=False).sum().to_numpy()
        V[f"mond_eq.{s}"] = f"{eq[:3].min():.1f}–{eq[:3].max():.1f}"
        V[f"mond_share30.{s}"] = pct(eq[0] / eq.sum(), 0)
        V[f"mond_inf_e1.{s}"] = pct(ev[s]["two_sided"]["0.1"]["E1_test_last"]["Unit-level Mondrian normalized CP"]["frac_infinite"], 0)

    # lower bounds on the official test set (E1)
    rows = []
    for m in TWO_SIDED_METHODS:
        row = [SHORT[m]]
        for s in subsets:
            d = ev[s]["lower"]["0.1"]["E1_test_last"].get(m)
            row.append("n/a" if d is None else f"{100 * d['coverage']:.1f}, {num(d['mean_conservatism'], 0)}")
            if d is not None:
                V[f"lowE1.{s}.{SHORT[m]}"] = pct(d["coverage"])
                V[f"lowE1u.{s}.{SHORT[m]}"] = num(d["mean_conservatism"], 1)
        rows.append(row)
    V["table.lower_e1"] = md_table(["Method"] + subsets, rows)

    # conditional coverage FD001 (E2)
    s0 = subsets[0]
    cc = ev[s0]["conditional"]["two_sided_by_true_rul"]
    bins = [r["bin"] for r in next(iter(cc.values()))]
    rows = [[SHORT[m]] + [pct(r["coverage"], 0) for r in recs] for m, recs in cc.items()]
    V["table.conditional"] = md_table(["Method"] + [f"true RUL {b}" for b in bins], rows)
    for m, recs in cc.items():
        for r in recs:
            V[f"cond.{SHORT[m]}.{r['bin']}"] = pct(r["coverage"], 0)
    base = ["MC dropout (Gaussian)", "Deep ensemble (Gaussian)", "Quantile regression (raw)"]
    V["baseline_sentence"] = "MC dropout, the deep ensemble and quantile regression cover " + "; ".join(
        f"{', '.join(pct(ev[s]['resplit']['0.1']['two_sided'][m]['unit_avg_coverage']['mean']) for m in base)} on {s}"
        for s in subsets) + "."
    V["cond_subset"] = s0

    # Figure 1: E3 coverage dot plot
    fig, ax = plt.subplots(figsize=(8, 4.2))
    ms = TWO_SIDED_METHODS[::-1]
    off = np.linspace(-0.27, 0.27, len(subsets))
    colors = [BLUE, "#2a9d8f", "#7a5cc2", "#b07d2b"]
    for j, s in enumerate(subsets):
        for i, m in enumerate(ms):
            d = ev[s]["resplit"]["0.1"]["two_sided"].get(m)
            if d is None:
                continue
            c = d["unit_avg_coverage"]
            ax.plot([c["q05"], c["q95"]], [i + off[j]] * 2, color=colors[j], lw=1.2)
            ax.plot(c["mean"], i + off[j], "o", color=colors[j], ms=4.5, label=s if i == 0 else None)
    ax.axvline(0.9, color=RED, ls="--", lw=1)
    ax.set_yticks(range(len(ms)), [SHORT[m] for m in ms])
    ax.set_xlabel("engine-averaged coverage over 200 calibration re-splits (dot: mean, bar: 5–95 %)")
    ax.set_xlim(0.4, 1.0)
    ax.legend(loc="lower left", frameon=False, ncol=4)
    ax.set_title("Two-sided 90 % intervals: only engine-level conformal calibration reaches the target on every fleet",
                 loc="left", fontsize=10)
    fig.savefig(FIG / "cmapss_e3_coverage.png")
    plt.close(fig)

    # Figure 2: one engine
    cal = pd.read_parquet(PRED / f"{s0}_cal.parquet")
    ta = pd.read_parquet(PRED / f"{s0}_test_all.parquet")
    u = ta.groupby("unit").size().idxmax()
    e = ta[ta.unit == u].sort_values("cycle")
    lo, hi = two_sided_methods(cal, e, 0.1)["Unit-level normalized CP"]
    lb = lower_bound_methods(cal, e, 0.1)["Unit-level normalized CP"]
    glo, ghi = two_sided_methods(cal, e, 0.1)["Deep ensemble (Gaussian)"]
    fig, ax = plt.subplots(figsize=(8, 3.6))
    ax.fill_between(e.cycle, lo, hi, color=BLUE, alpha=0.16, lw=0, label="unit-level normalized CP, 90 %")
    ax.plot(e.cycle, glo, color=GREY, lw=0.8, ls=":", label="deep ensemble Gaussian, 90 %")
    ax.plot(e.cycle, ghi, color=GREY, lw=0.8, ls=":")
    ax.plot(e.cycle, e.ens_mu, color=BLUE, lw=1.8, label="predicted RUL")
    ax.plot(e.cycle, np.maximum(lb, 0), color=RED, lw=1.6, ls="--", label="90 % lower bound on true RUL")
    ax.plot(e.cycle, e.y, color=INK, lw=1.2, ls=(0, (5, 3)), label="true RUL, capped")
    ax.plot(e.cycle, e.rul_true, color=GREY, lw=0.8, label="true RUL")
    ax.set_xlabel("cycle")
    ax.set_ylabel("RUL (cycles)")
    ax.set_ylim(0, None)
    ax.legend(frameon=False, fontsize=8, ncol=2)
    ax.set_title(f"{s0} official test engine {u}: conformal band and lower bound", loc="left", fontsize=10)
    fig.savefig(FIG / "cmapss_engine_example.png")
    plt.close(fig)
    V["example_engine"] = f"{s0} engine {u}"
    n_e = len(e)
    V["example.n"] = f"{n_e}"
    V["example.cp_miss"] = f"{int(((e.y < lo) | (e.y > hi)).sum())}"
    V["example.g_miss"] = f"{int(((e.y < glo) | (e.y > ghi)).sum())}"
    V["example.lb_fail"] = f"{int((e.rul_true < lb).sum())}"
    V["example.cp_w"] = num(float(np.mean(np.asarray(hi) - np.asarray(lo))), 0)
    V["example.g_w"] = num(float(np.mean(np.asarray(ghi) - np.asarray(glo))), 0)
    cm, lf, gm = int(V["example.cp_miss"]), int(V["example.lb_fail"]), int(V["example.g_miss"])
    V["example_sentence"] = (
        "The unit-level normalized band widens where the ensemble is uncertain and "
        + ("covers the capped RUL at every cycle" if cm == 0 else f"misses the capped RUL on {cm} cycles")
        + "; its lower bound " + ("stays below the true RUL throughout" if lf == 0 else f"exceeds the true RUL on {lf} cycles")
        + f". The Gaussian ensemble band is narrower ({V['example.g_w']} cycles on average, against {V['example.cp_w']}) and "
        + ("never misses." if gm == 0 else f"misses on {gm} cycles."))


# ----------------------------------------------------------------------------------- MetroPT anomaly
def anomaly(V: dict) -> None:
    rule_names = ["train-quantile (raw)", "static CP (raw p)", "static CP (1h Vovk-Wang)", "recalibrated CP (1h Vovk-Wang)",
                  "censored recal. CP (1h Vovk-Wang)"]
    for ds in ["metropt3", "metropt2"]:
        j = json.loads((ROOT / f"results/{ds}/anomaly_evaluation.json").read_text())
        rows = []
        for det, d in j["detectors"].items():
            for rn in rule_names:
                r = d["rules"]["0.01"][rn]
                h = r["detection"]["24h"]
                leads = [e["lead_time_hours"] for e in h["events"] if e["detected"]]
                rows.append([d["name"], rn, pct(r["window_far_normal"], 2), pct(r["window_far_normal_without_failure_signature"], 2),
                             f"{h['n_detected']} / {h['n_events']}", num(h["false_episodes_per_30d"], 1),
                             ", ".join(f"{x:+.1f}" for x in leads) or "–"])
                key = f"{ds}.{det}.{rn}"
                V[f"far.{key}"] = pct(r["window_far_normal"], 2)
                V[f"farns.{key}"] = pct(r["window_far_normal_without_failure_signature"], 2)
                V[f"det.{key}"] = f"{h['n_detected']}/{h['n_events']}"
                V[f"eps.{key}"] = num(h["false_episodes_per_30d"], 1)
                V[f"det72.{key}"] = f"{r['detection']['72h']['n_detected']}/{r['detection']['72h']['n_events']}"
            sc = d["failure_signature_check"]
            if sc.get("frac_signature_in_normal_alarm_windows") is not None:
                V[f"sig_alarm.{ds}.{det}"] = pct(sc["frac_signature_in_normal_alarm_windows"], 0)
            V[f"sig_nonalarm.{ds}.{det}"] = pct(sc["frac_signature_in_normal_nonalarm_windows"], 1)
            V[f"sig_fail.{ds}"] = pct(sc["frac_signature_in_reported_failure_windows"], 1)
            for mode, u in d["pvalue_uniformity_normal"].items():
                V[f"p01.{ds}.{det}.{mode}"] = pct(u["frac_le_0.01"], 2)
                V[f"p05.{ds}.{det}.{mode}"] = pct(u["frac_le_0.05"], 2)
        V[f"table.anomaly.{ds}"] = md_table(["Detector", "Rule (α = 0.01)", "Alarm rate, normal", "… without leak signature",
                                             "Failures alarmed ≤ 24 h", "False episodes / 30 d", "Lead times (h)"], rows,
                                            ["l", "l", "r", "r", "r", "r", "l"])
        raw = [d["rules"]["0.01"]["static CP (raw p)"]["window_far_normal"] for d in j["detectors"].values()]
        V[f"raw_far_range.{ds}"] = f"{100 * min(raw):.0f} to {100 * max(raw):.0f} %"
        V[f"unreported.{ds}"] = ", ".join(f"{k} ({pct(v, 0)} of windows)" for k, v in j.get("unreported_signature_days", {}).items()) or "none"
        V[f"n_windows.{ds}"] = ", ".join(f"{k} {v:,}" for k, v in j["n_windows"].items())

    # Figure 3: MetroPT-3 timeline
    a = pd.read_parquet(ROOT / "results/metropt3/anomaly_stream.parquet")
    t = pd.to_datetime(a["time"])
    fig, axs = plt.subplots(3, 1, figsize=(9, 5.6), sharex=True, gridspec_kw={"height_ratios": [2, 2, 1]})
    for ax, (mode, lab) in zip(axs[:2], [("static", "static calibration (March)"), ("cens", "delayed-label recalibration + censoring")]):
        g = aggregate_pvalues(a[f"mahalanobis_p_{mode}"].to_numpy(), 6, "mean2")
        ax.plot(t, np.maximum(g, 1e-4), color=BLUE, lw=0.5)
        al = g <= 0.01
        ax.plot(t[al], np.maximum(g[al], 1e-4), ".", color=RED, ms=2)
        ax.axhline(0.01, color=RED, ls="--", lw=0.8)
        ax.set_yscale("log")
        ax.set_ylim(1e-4, 1.2)
        ax.set_ylabel("p-value")
        ax.set_title(f"Mahalanobis detector, 1 h Vovk–Wang combination, {lab}", loc="left", fontsize=9)
    axs[2].plot(t, a["feat_duty"], color=INK, lw=0.4)
    axs[2].set_ylabel("duty")
    for ax in axs:
        for e in METROPT3_FAILURES:
            ax.axvspan(e.start, e.end, color=RED, alpha=0.15, lw=0)
    fig.suptitle("MetroPT-3: alarms (red dots) vs reported air leaks (red bands)", x=0.01, ha="left", fontsize=10)
    fig.savefig(FIG / "metropt3_alarms.png")
    plt.close(fig)


# ----------------------------------------------------------------------------------- forecasting
def forecast(V: dict) -> None:
    fig, axs = plt.subplots(1, 2, figsize=(9, 3.4), sharey=True)
    for ax, ds, events in zip(axs, ["metropt3", "metropt2"], [METROPT3_FAILURES, METROPT2_FAILURES]):
        j = json.loads((ROOT / f"results/{ds}/forecast_evaluation.json").read_text())
        p = j["point_forecast"]
        V[f"fc_rmse.{ds}"] = num(p["rmse"], 2)
        V[f"fc_persist.{ds}"] = num(p["rmse_persistence"], 2)
        V[f"fc_n.{ds}"] = f"{j['n_test']:,}"
        rows = []
        for m, d in j["methods"].items():
            isc = "∞" if not np.isfinite(d["interval_score"]) else num(d["interval_score"], 2)
            rows.append([m, pct(d["coverage"]), f"{100 * d['weekly_coverage_min']:.0f}–{100 * d['weekly_coverage_max']:.0f} %",
                         num(d["mean_width"], 2), isc + (f" ({num(d['interval_score_finite'], 2)} on bounded)" if "interval_score_finite" in d and not np.isfinite(d["interval_score"]) else ""),
                         pct(d["frac_infinite"], 2), pct(d["coverage_failures"]) if d.get("coverage_failures") is not None else "–"])
            k = m.split(" (")[0]
            V[f"fc_cov.{ds}.{k}"] = pct(d["coverage"])
            V[f"fc_wk.{ds}.{k}"] = f"{100 * d['weekly_coverage_min']:.0f}–{100 * d['weekly_coverage_max']:.0f} %"
            V[f"fc_w.{ds}.{k}"] = num(d["mean_width"], 2)
            if k == "ACI":
                gam, dly, T = 0.005, 3, j["n_test"]
                V[f"aci_bound.{ds}"] = f"{100 * (max(ALPHA_FC, 1 - ALPHA_FC) + (dly + 1) * gam) / (gam * (T - dly)):.1f} points"
            V[f"fc_inf.{ds}.{k}"] = f"{round(d['frac_infinite'] * d['n'])}"
        V[f"table.forecast.{ds}"] = md_table(["Method", "Coverage", "Weekly coverage", "Mean width (°C)", "Interval score",
                                              "Unbounded", "Coverage during failures"], rows)
        s = pd.read_parquet(ROOT / f"results/{ds}/forecast_stream.parquet")
        wk = pd.to_datetime(s["time"]).dt.to_period("W")
        for m, c in [("static_split_cp", GREY), ("rolling_split_cp", "#b07d2b"), ("aci", BLUE), ("quantile_tracker", "#2a9d8f")]:
            cov = (s.y >= s[f"{m}_lo"]) & (s.y <= s[f"{m}_hi"])
            g = cov.groupby(wk.to_numpy()).agg(["mean", "size"])
            g = g[g["size"] >= 144]
            ax.plot(g.index.to_timestamp(), g["mean"], "-o", ms=2.5, lw=1.2, color=c, label=m.replace("_", " "))
        ax.axhline(0.9, color=RED, ls="--", lw=0.8)
        ax.set_title(ds, loc="left", fontsize=9)
        ax.tick_params(axis="x", rotation=30)
    axs[0].set_ylabel("weekly coverage (target 90 %)")
    axs[1].legend(frameon=False, fontsize=8)
    fig.savefig(FIG / "forecast_weekly_coverage.png")
    plt.close(fig)


def main() -> None:
    FIG.mkdir(parents=True, exist_ok=True)
    V: dict = {}
    import subprocess
    out = subprocess.run([sys.executable, "-m", "pytest", "--collect-only", "-q", str(ROOT / "tests")], capture_output=True, text=True).stdout
    V["n_tests"] = re.search(r"(\d+) tests? collected", out).group(1)
    cmapss(V)
    anomaly(V)
    forecast(V)
    tpl = (ROOT / "docs/report_template.md").read_text()
    missing = sorted(set(re.findall(r"\{\{([^{}]+)\}\}", tpl)) - set(V))
    if missing:
        raise SystemExit("unknown placeholders:\n  " + "\n  ".join(missing) + "\navailable keys include:\n  " +
                         "\n  ".join(sorted(V)[:400]))
    out = re.sub(r"\{\{([^{}]+)\}\}", lambda m: str(V[m.group(1)]), tpl)
    (ROOT / "REPORT.md").write_text(out)
    (ROOT / "results/report_values.json").write_text(json.dumps(V, indent=1, ensure_ascii=False))
    print(f"wrote REPORT.md ({len(out.splitlines())} lines) and {len(list(FIG.glob('*.png')))} figures")


if __name__ == "__main__":
    main()
