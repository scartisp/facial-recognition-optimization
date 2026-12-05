"""Build the figures of the final report from the committed processed/raw results.

Run from the repository root with the project venv:
    Version1/.venv/Scripts/python.exe finalReport/make_figures.py   (Windows)
    Version1/.venv/bin/python finalReport/make_figures.py           (Linux)

Every number drawn here is read from Version1/results/; nothing is typed in except labels.
Figures go to finalReport/figures/.
"""

import csv
import statistics as st
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "Version1" / "results"
PROC = RES / "processed"
RAW = RES / "raw"
OUT = Path(__file__).resolve().parent / "figures"
OUT.mkdir(exist_ok=True)

# One colour per precision, used in every figure.
COL = {
    "fp32": "#4d4d4d",
    "int8pt": "#b8b8b8",
    "int8pc": "#e07b39",
    "int8nodw": "#2a6fdb",
}
NAME = {
    "fp32": "FP32",
    "int8pt": "INT8 per-tensor",
    "int8pc": "INT8 per-channel",
    "int8nodw": "INT8 except depthwise",
}

plt.rcParams.update({
    "font.size": 10,
    "axes.titlesize": 11,
    "axes.labelsize": 10,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "axes.grid.axis": "y",
    "grid.color": "#e4e4e4",
    "grid.linewidth": 0.8,
    "axes.axisbelow": True,
    "legend.frameon": False,
    "savefig.dpi": 200,
    "savefig.bbox": "tight",
})


def rows(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def save(fig, name):
    fig.savefig(OUT / name)
    plt.close(fig)
    print("wrote", OUT / name)


# ---------------------------------------------------------------- Figure 2: model-only latency
def fig_latency():
    data = rows(PROC / "bench_isolated_pi.csv")
    variants = ["fp32", "int8pt", "int8pc", "int8nodw"]
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
    for ax, model, title in zip(axes, ["recognizer", "liveness"],
                                ["Recognizer (MobileFaceNet)", "Liveness (MiniFASNetV2-SE)"]):
        sel = {r["variant"]: r for r in data if r["model"] == model and r["threads"] == "default"}
        p50 = [float(sel[v]["p50"]) for v in variants]
        p95 = [float(sel[v]["p95"]) for v in variants]
        x = np.arange(len(variants))
        ax.bar(x, p50, color=[COL[v] for v in variants], width=0.62)
        ax.errorbar(x, p50, yerr=[np.zeros(len(x)), np.array(p95) - np.array(p50)],
                    fmt="none", ecolor="#222", capsize=3, lw=1)
        for xi, a, b in zip(x, p50, p95):
            ax.text(xi, b + max(p95) * 0.02, f"{a:.1f}", ha="center", va="bottom", fontsize=9)
        ax.axhline(p50[0], color=COL["fp32"], lw=0.8, ls="--")
        ax.set_xticks(x, ["FP32", "INT8\nper-tensor", "INT8\nper-channel", "INT8 except\ndepthwise"])
        ax.set_ylim(0, max(p95) * 1.18)
        ax.set_title(title, loc="left")
        ax.set_ylabel("ms per inference (p50; whisker to p95)")
    fig.suptitle("Only INT8 except depthwise beats FP32 on the Pi 4 (model-only, 4 threads, 500 runs)",
                 x=0.01, ha="left", fontsize=11.5)
    fig.tight_layout()
    save(fig, "fig2_model_latency_pi.png")


# ---------------------------------------------------------------- Figure 3: energy per precision at 640/K1
def fig_energy_precision():
    a = {r["cell"]: r for r in rows(PROC / "power_pi.csv")}
    b = {r["cell"]: r for r in rows(PROC / "power_pi_nodw.csv")}
    items = [  # label, cell, run table
        ("INT8 except depthwise\n(both models)", "rec-int8nodw_live-int8nodw", b, "int8nodw"),
        ("INT8 per-tensor\n(both models)", "rec-int8pt_live-int8pt", a, "int8pt"),
        ("INT8 per-channel\n(both models), run A", "rec-int8pc_live-int8pc", a, "int8pc"),
        ("INT8 per-channel\n(both models), run B", "rec-int8pc_live-int8pc", b, "int8pc"),
    ]
    fig, ax = plt.subplots(figsize=(8, 3.2))
    for i, (label, cell, tab, v) in enumerate(items):
        ref = float(tab["rec-fp32_live-fp32"]["energy_mJ_per_frame"])
        e = float(tab[cell]["energy_mJ_per_frame"])
        lo = float(tab[cell]["energy_mJ_per_frame_min"])
        hi = float(tab[cell]["energy_mJ_per_frame_max"])
        pct = (e / ref - 1) * 100
        ax.barh(i, pct, color=COL[v], height=0.6)
        ax.errorbar(pct, i, xerr=[[pct - (lo / ref - 1) * 100], [(hi / ref - 1) * 100 - pct]],
                    fmt="none", ecolor="#222", capsize=3, lw=1)
        txt = f"{pct:+.1f}%  ({e:,.0f} vs {ref:,.0f} mJ)"
        edge = (hi / ref - 1) * 100 if pct > 0 else (lo / ref - 1) * 100
        ax.text(edge + 0.3 if pct > 0 else 0.3, i, txt, va="center", ha="left", fontsize=9)
    ax.axvline(0, color="#222", lw=1)
    ax.set_yticks(range(len(items)), [it[0] for it in items])
    ax.invert_yaxis()
    ax.set_xlim(-9, 14)
    ax.grid(axis="x", color="#e4e4e4")
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("whole-board energy per frame vs FP32 in the same power run (%)")
    ax.set_title("Quantization alone moves energy per frame by a few percent, mostly upward",
                 loc="left")
    save(fig, "fig3_energy_by_precision.png")


# ---------------------------------------------------------------- Figure 4: detector sweep
def fig_detector_sweep():
    data = {r["cell"]: r for r in rows(PROC / "power_pi_detector.csv")}
    cells = {"fp32": "rec-fp32_live-fp32", "int8pc": "rec-int8pc_live-int8pc",
             "int8nodw": "rec-int8nodw_live-int8nodw"}
    ks = [1, 3, 5]
    fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.6), sharey=True)
    for ax, det in zip(axes, [640, 480, 320]):
        for v, cell in cells.items():
            r = [data[f"{cell}@det{det}_k{k}"] for k in ks]
            e = np.array([float(x["energy_mJ_per_frame"]) for x in r])
            lo = np.array([float(x["energy_mJ_per_frame_min"]) for x in r])
            hi = np.array([float(x["energy_mJ_per_frame_max"]) for x in r])
            off = {"fp32": -0.08, "int8pc": 0.0, "int8nodw": 0.08}[v]
            ax.errorbar(np.array(ks) + off, e, yerr=[e - lo, hi - e], color=COL[v], marker="o",
                        ms=4.5, lw=1.6, capsize=2.5, label=NAME[v])
        ax.set_title(f"Detector input {det} x {det}", loc="left")
        ax.set_xticks(ks, ["every\nframe", "every\n3rd", "every\n5th"])
        ax.set_ylim(0, 1250)
    axes[0].set_ylabel("whole-board energy per frame (mJ)")
    axes[0].legend(loc="lower left", fontsize=9)
    fig.suptitle("Shrinking and skipping the detector cuts energy far more than precision does "
                 "(Pi 4, 60 s per config, mean of 2 passes, whisker = min-max)",
                 x=0.01, ha="left", fontsize=11)
    fig.tight_layout()
    save(fig, "fig6_detector_sweep_energy.png")


# ---------------------------------------------------------------- Figure 5: path to the final config
def fig_steps():
    det = {r["cell"]: r for r in rows(PROC / "power_pi_detector.csv")}
    dq = {r["cell"]: r for r in rows(PROC / "power_pi_detq.csv")}
    steps = [
        ("1. FP32 baseline\n640, every frame", det["rec-fp32_live-fp32@det640_k1"], "fp32"),
        ("2. + detector 320\n(still FP32)", det["rec-fp32_live-fp32@det320_k1"], "fp32"),
        ("3. + detect every\n5th frame", det["rec-fp32_live-fp32@det320_k5"], "fp32"),
        ("4. + INT8 except dw\nrecognizer, liveness", det["rec-int8nodw_live-int8nodw@det320_k5"], "int8nodw"),
        ("5. + INT8 except dw\ndetector (final)", dq["rec-int8nodw_live-int8nodw@det320_k5_dq-int8nodw"],
         "int8nodw"),
    ]
    fig, ax = plt.subplots(figsize=(9.5, 3.8))
    x = np.arange(len(steps))
    e = np.array([float(s[1]["energy_mJ_per_frame"]) for s in steps])
    lo = np.array([float(s[1]["energy_mJ_per_frame_min"]) for s in steps])
    hi = np.array([float(s[1]["energy_mJ_per_frame_max"]) for s in steps])
    fps = [float(s[1]["fps"]) for s in steps]
    ax.bar(x, e, color=[COL[s[2]] for s in steps], width=0.62)
    ax.errorbar(x, e, yerr=[e - lo, hi - e], fmt="none", ecolor="#222", capsize=3, lw=1)
    for xi, ei, hi_i, f in zip(x, e, hi, fps):
        ax.text(xi, hi_i + 25, f"{ei:,.0f} mJ\n{f:.1f} fps", ha="center", va="bottom", fontsize=9)
    ax.set_xticks(x, [s[0] for s in steps], fontsize=9)
    ax.set_ylim(0, 1350)
    ax.set_ylabel("whole-board energy per frame (mJ)")
    ax.set_title(f"Final configuration: {e[-1]:,.0f} vs {e[0]:,.0f} mJ per frame "
                 f"({(e[-1] / e[0] - 1) * 100:.0f}%), {fps[-1] / fps[0]:.1f}x the frame rate",
                 loc="left")
    save(fig, "fig7_steps_to_final.png")


# ---------------------------------------------------------------- Figure 6: LFW ROC (det320)
def fig_roc():
    data = rows(PROC / "det320" / "roc_lfw.csv")
    fig, ax = plt.subplots(figsize=(6.4, 4))
    for v in ["fp32", "int8pt", "int8pc", "int8nodw"]:
        pts = [(float(r["far"]), float(r["tar"])) for r in data if r["recognizer"] == v]
        far, tar = zip(*pts)
        far = np.clip(np.array(far), 1e-4, 1)
        ax.step(far, tar, where="post", color=COL[v], lw=1.6, label=NAME[v])
    ax.axvline(1e-3, color="#222", lw=0.8, ls="--")
    ax.text(1.08e-3, 0.952, "FAR = 0.1%\n(operating point)", fontsize=8.5)
    ax.set_xscale("log")
    ax.set_xlim(3e-4, 1)
    ax.set_ylim(0.95, 1.0)
    ax.set_xlabel("false accept rate (log scale)")
    ax.set_ylabel("true accept rate")
    ax.grid(axis="both", color="#e4e4e4")
    ax.legend(loc="lower right", fontsize=9)
    ax.set_title("LFW verification: the four recognizer variants overlap", loc="left")
    save(fig, "fig4_lfw_roc.png")


# ---------------------------------------------------------------- Figure 7: liveness score shift
def fig_score_shift():
    data = rows(RAW / "det320" / "liveness_scores.csv")
    sets = [("own (test split)", "Session 1\n(team, test)"), ("session2", "Session 2\n(team, later day)"),
            ("msu", "MSU-MFSD"), ("kaggle", "Kaggle sample")]
    variants = ["int8pt", "int8pc", "int8nodw"]
    fig, ax = plt.subplots(figsize=(9.5, 3.8))
    width = 0.24
    for j, v in enumerate(variants):
        diffs = []
        for key, _ in sets:
            d = [float(r[f"score_{v}"]) - float(r["score_fp32"]) for r in data
                 if r["dataset"] == key and r["score_fp32"] and r[f"score_{v}"]]
            diffs.append(d)
        pos = np.arange(len(sets)) + (j - 1) * width
        bp = ax.boxplot(diffs, positions=pos, widths=width * 0.85, patch_artist=True,
                        showfliers=False, medianprops={"color": "#111"}, whis=(5, 95))
        for patch in bp["boxes"]:
            patch.set_facecolor(COL[v])
            patch.set_edgecolor("#333")
        ax.plot([], [], color=COL[v], lw=8, label=NAME[v])
    ax.axhline(0, color="#222", lw=1)
    ax.set_xticks(np.arange(len(sets)), [s[1] for s in sets])
    ax.set_ylabel("INT8 score - FP32 score (logits)")
    ax.set_ylim(-4.5, 11.5)
    ax.legend(loc="upper left", fontsize=9, ncol=3)
    ax.set_title("INT8 pushes liveness scores toward \"real\", most on session 2; "
                 "except-depthwise shifts least", loc="left")
    save(fig, "fig5_liveness_score_shift.png")


# ---------------------------------------------------------------- Figure 8: session-2 operating points
def fig_operating_points():
    seq = rows(PROC / "sequential" / "liveness.csv")
    smo = rows(PROC / "sequential_det-int8nodw" / "smoothing.csv")
    lq = rows(PROC / "sequential_det-int8nodw" / "liveness.csv")
    lopo = rows(PROC / "sequential_det-int8nodw" / "lopo.csv")

    def pick(tab, **kw):
        out = [r for r in tab if all(r.get(k) == v for k, v in kw.items())]
        assert len(out) >= 1, kw
        return out[0]

    pts = []
    r = pick(seq, dataset="session2", det="640", k="1", liveness="fp32", rule="default", group="all")
    pts.append(("FP32 baseline\n(640, every frame)", float(r["bpcer"]), float(r["apcer"]), "fp32", "o"))
    for v, lab in [("int8pc", "Full INT8 per-channel,\nfinal settings, smoothed"),
                   ("int8nodw", "Final configuration\n(threshold 0, 1 s smoothing)")]:
        r = pick(smo, dataset="session2", det="320", k="5", precision=v, window="10")
        pts.append((lab, float(r["bpcer"]), float(r["apcer"]), v, "o"))
    r = pick(smo, dataset="session2", det="320", k="5", precision="int8nodw", window="1")
    pts.append(("Final, no smoothing", float(r["bpcer"]), float(r["apcer"]), "int8nodw", "s"))
    r = pick(lq, dataset="session2", det="320", k="5", liveness="int8nodw", rule="apcer_parity", group="all")
    pts.append((f"Threshold tuned on\ncalibration frames ({float(r['threshold']):+.2f})",
                float(r["bpcer"]), float(r["apcer"]), "int8nodw", "^"))
    r = pick(lopo, det="320", k="5", precision="int8nodw", rule="apcer_parity")  # session 2 only
    pts.append(("Threshold tuned on session 2\n(leave one person out)", float(r["bpcer"]),
                float(r["apcer"]), "int8nodw", "D"))

    fig, ax = plt.subplots(figsize=(8, 4.6))
    offsets = [(10, 10), (8, 4), (-10, -12), (8, 2), (8, 0), (-10, -14)]
    for (lab, bp, ap, v, m), off in zip(pts, offsets):
        hollow = m == "D"
        ax.scatter(bp * 100, ap * 100, marker=m, s=90 if hollow else 60, zorder=4 if hollow else 3,
                   facecolor="none" if hollow else COL[v], edgecolor=COL[v] if hollow else "#222",
                   lw=1.6 if hollow else 0.6)
        ax.annotate(lab, (bp * 100, ap * 100), textcoords="offset points", xytext=off, fontsize=8.5,
                    ha="right" if off[0] < 0 else "left", va="center")
    ax.set_xlim(0, 65)
    ax.set_ylim(0, 30)
    ax.grid(axis="both", color="#e4e4e4")
    ax.set_xlabel("live faces rejected, BPCER (%)  -  convenience error")
    ax.set_ylabel("photo attacks accepted, APCER (%)  -  security error")
    ax.set_title("Session 2: INT8 trades security for convenience at threshold 0;\n"
                 "only a threshold tuned on session-2 data returns to FP32's corner", loc="left")
    save(fig, "fig8_session2_operating_points.png")


# ---------------------------------------------------------------- Figure 9: idle power noise
def fig_idle():
    data = rows(RAW / "power" / "idle_check" / "idle_desktop_off.csv")
    t0 = float(data[0]["t_unix"])
    t = np.array([float(r["t_unix"]) - t0 for r in data])
    w = np.array([float(r["power_W"]) for r in data])
    # 1 s and 10 s means
    sec = (t // 1).astype(int)
    s_t = np.array(sorted(set(sec)))
    s_w = np.array([w[sec == s].mean() for s in s_t])
    blk = (t // 10).astype(int)
    b_ids = [b for b in sorted(set(blk)) if (blk == b).sum() > 500]
    b_w = np.array([w[blk == b].mean() for b in b_ids])

    det = {r["cell"]: r for r in rows(PROC / "power_pi_detector.csv")}
    fp = float(det["rec-fp32_live-fp32@det320_k5"]["power_mean_W"])
    nd = float(det["rec-int8nodw_live-int8nodw@det320_k5"]["power_mean_W"])

    fig, ax = plt.subplots(figsize=(9.5, 3.4))
    ax.plot(t, w, color="#cfcfcf", lw=0.4, label="100 Hz samples")
    ax.plot(s_t + 0.5, s_w, color="#222", lw=1.1, label="1 s mean")
    for b, bw in zip(b_ids, b_w):
        ax.hlines(bw, b * 10, b * 10 + 10, color=COL["int8pc"], lw=2.2)
    ax.plot([], [], color=COL["int8pc"], lw=2.2, label="10 s mean")
    ax.axhspan(b_w.min(), b_w.max(), color=COL["int8pc"], alpha=0.10)
    ax.set_xlim(0, t[-1])
    ax.set_ylim(1.4, 2.8)
    ax.set_xlabel("seconds")
    ax.set_ylabel("board power (W)")
    ax.legend(loc="upper right", fontsize=9, ncol=3)
    ax.set_title(f"The idle Pi swings {b_w.min():.2f}-{b_w.max():.2f} W between 10 s windows "
                 f"({b_w.max() - b_w.min():.2f} W of background activity),\n"
                 f"more than the {fp - nd:.2f} W that separates FP32 from INT8 except depthwise "
                 f"under load (320, every 5th)", loc="left")
    save(fig, "fig9_idle_power_noise.png")


# ---------------------------------------------------------------- Figure 1: pipeline diagram
def fig_pipeline():
    from matplotlib.patches import FancyBboxPatch

    fig, ax = plt.subplots(figsize=(10, 3.4))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 34)
    ax.axis("off")

    def box(x, y, w, h, title, lines, accent=False):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=1.2",
                                    fc="#e8f0fc" if accent else "white",
                                    ec=COL["int8nodw"] if accent else "#555", lw=1.8 if accent else 1.1))
        ax.text(x + w / 2, y + h - 2.6, title, ha="center", va="center", fontsize=10.5, fontweight="bold")
        for i, line in enumerate(lines):
            ax.text(x + w / 2, y + h - 6.0 - 3.2 * i, line, ha="center", va="center", fontsize=8.8,
                    color="#333")

    def arrow(x0, y0, x1, y1, label=None, lx=None, ly=None):
        ax.annotate("", xy=(x1, y1), xytext=(x0, y0),
                    arrowprops=dict(arrowstyle="-|>", color="#555", lw=1.2, shrinkA=0, shrinkB=0))
        if label:
            ax.text(lx, ly, label, ha="center", va="center", fontsize=8.3, color="#333")

    box(0.5, 12.5, 17, 11, "Camera frame", ["1080p video"])
    box(21, 10, 19, 16, "Face detector", ["SCRFD-500MF", "face box +", "5 landmarks"])
    box(47, 19, 22, 13, "Liveness", ["MiniFASNetV2-SE", "128x128 square crop"])
    box(47, 2, 22, 13, "Recognizer", ["MobileFaceNet", "112x112 aligned crop"])
    box(80, 11.5, 19.5, 13, "Accept only if", ["live AND match", "(else reject)"], accent=True)

    arrow(17.5, 18, 21, 18)
    arrow(40, 20, 47, 25.5)
    arrow(40, 16, 47, 8.5)
    arrow(69, 25.5, 80, 21, "score ≥ 0", 74, 26.8)
    arrow(69, 8.5, 80, 15, "cosine ≥ 0.2421", 76.5, 7.6)
    save(fig, "fig1_pipeline.png")


if __name__ == "__main__":
    fig_pipeline()
    fig_latency()
    fig_energy_precision()
    fig_detector_sweep()
    fig_steps()
    fig_roc()
    fig_score_shift()
    fig_operating_points()
    fig_idle()
