"""Create the charts used in the README and the dashboard.

Input:  data/clean.csv
Output: images/*.png
"""

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent.parent
OUT_DIR = BASE_DIR / "images"
TEAL, ORANGE, GREY = "#0B7A75", "#C2410C", "#5B6B7F"

plt.rcParams.update(
    {
        "font.size": 11,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.titleweight": "bold",
    }
)

df = pd.read_csv(BASE_DIR / "data" / "clean.csv")
overall = df["target"].mean() * 100
OUT_DIR.mkdir(exist_ok=True)

# ---------- 1. No-show rate by waiting time ----------
bins = [-1, 0, 3, 7, 14, 30, 200]
labels = ["Same day", "1-3", "4-7", "8-14", "15-30", "30+"]
df["wait_group"] = pd.cut(df["waiting_days"], bins=bins, labels=labels)
rates = df.groupby("wait_group", observed=True)["target"].mean() * 100

fig, ax = plt.subplots(figsize=(8, 4.5))
colors = [ORANGE if v == rates.max() else TEAL for v in rates]
bars = ax.bar(rates.index.astype(str), rates.values, color=colors)
ax.axhline(overall, color=GREY, linestyle="--", linewidth=1.2,
           label=f"Overall average ({overall:.1f}%)")
ax.bar_label(bars, fmt="%.1f%%", padding=3)
ax.set_ylim(0, rates.max() * 1.18)
ax.set_title("No-show rate rises with waiting time")
ax.set_xlabel("Days between booking and appointment")
ax.set_ylabel("No-show rate (%)")
ax.legend(frameon=False)
fig.tight_layout()
fig.savefig(OUT_DIR / "no_show_by_waiting_time.png", dpi=150)
plt.close(fig)

# ---------- 2. SMS reminder vs waiting time ----------
# Only appointments booked 3+ days ahead can receive an SMS, so compare
# patients with similar waiting times.
long_wait = df[df["waiting_days"] >= 3].copy()
long_wait["wait_group"] = pd.cut(
    long_wait["waiting_days"],
    bins=[2, 7, 14, 30, 200],
    labels=["3-7", "8-14", "15-30", "30+"],
)
table = (
    long_wait.groupby(["wait_group", "SMS_received"], observed=True)["target"]
    .mean()
    .unstack()
    * 100
)

fig, ax = plt.subplots(figsize=(8, 4.5))
x = range(len(table))
width = 0.38
b1 = ax.bar([i - width / 2 for i in x], table[0], width, color=TEAL, label="No SMS")
b2 = ax.bar([i + width / 2 for i in x], table[1], width, color=ORANGE, label="SMS received")
ax.bar_label(b1, fmt="%.1f%%", padding=3, fontsize=9)
ax.bar_label(b2, fmt="%.1f%%", padding=3, fontsize=9)
ax.set_xticks(list(x))
ax.set_xticklabels(table.index.astype(str))
ax.set_ylim(0, table.max().max() * 1.18)
ax.set_title("SMS reminders vs no-shows, at similar waiting times")
ax.set_xlabel("Days between booking and appointment")
ax.set_ylabel("No-show rate (%)")
ax.legend(frameon=False)
fig.tight_layout()
fig.savefig(OUT_DIR / "sms_vs_waiting_time.png", dpi=150)
plt.close(fig)

# ---------- 3. Class balance ----------
counts = df["target"].value_counts().sort_index()
fig, ax = plt.subplots(figsize=(8, 3))
bars = ax.barh(["Attended", "No-show"], counts.values, color=[TEAL, ORANGE])
for bar, value in zip(bars, counts.values):
    ax.text(value, bar.get_y() + bar.get_height() / 2,
            f"  {value:,} ({value / len(df) * 100:.1f}%)", va="center")
ax.set_xlim(0, counts.max() * 1.25)
ax.set_title("Only about 1 in 5 appointments is a no-show")
ax.set_xlabel("Appointments")
fig.tight_layout()
fig.savefig(OUT_DIR / "class_balance.png", dpi=150)
plt.close(fig)

print("charts saved to", OUT_DIR)