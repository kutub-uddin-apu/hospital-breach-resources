"""Figures 1-2."""
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from common import WORK, FIGS

cms = pd.read_pickle(WORK / "cms.pkl")
t = cms.groupby("htype").agg(n=("breach", "size"), pct=("breach", "mean")).drop("Other")
t["pct"] *= 100; t = t.sort_values("pct")
fig, ax = plt.subplots(figsize=(6.2, 2.8), dpi=200)
ax.barh(t.index, t.pct, color="#2f5d8a")
for i, (v, n) in enumerate(zip(t.pct, t.n)):
    ax.text(v + 0.3, i, f"{v:.1f}%  (n={n:,})", va="center", fontsize=8)
ax.set_xlabel("Hospitals with at least one matched breach report, 2009-2026 (%)"); ax.set_xlim(0, 30)
for s in ["top", "right"]: ax.spines[s].set_visible(False)
fig.tight_layout(); fig.savefig(FIGS / "figure1_breach_rate_by_hospital_type.png")

q = pd.read_csv(WORK / "quarterly.csv")
fig, ax = plt.subplots(figsize=(6.2, 2.8), dpi=200)
ax.plot(range(len(q)), q.ba * 100, color="#2f5d8a", marker="o", ms=2.5, lw=1)
cut = int(np.where(q.q == 20134)[0][0]); ax.axvline(cut - 0.5, color="gray", ls="--", lw=0.8)
ax.set_xticks(range(len(q))); ax.set_xticklabels([str(x // 10) if x % 10 == 1 else "" for x in q.q], fontsize=7)
ax.set_ylim(0, 60); ax.set_ylabel("Breaches with a business\nassociate present (%)"); ax.set_xlabel("Quarter of submission")
for s in ["top", "right"]: ax.spines[s].set_visible(False)
fig.tight_layout(); fig.savefig(FIGS / "figure2_business_associate_share_by_quarter.png")
print("figures saved")
