#!/usr/bin/env python3
"""
Generate 4 publication-grade 300-DPI Figures for  (Journal of Health and Social Behavior · SAGE/ASA · SSCI Q1 · $0 APC):
  Fig 1: Exact Within-Person Two-Day Diary Fixed Effects (51,056 Individuals / 102,112 Diaries):
         (A) 4-Part Pivot ILR CoDA Coefficients & (B) +60 Min Isotemporal Reallocation From Alone (Mood & Same-Day Health)
  Fig 2: Subgroup Within-Person Isotemporal Substitution Effects (+60 Min From Alone -> Friends/Others, Family, Spouse)
         across Single-Person vs Multi-Person HH, Older Adults 65+ vs <65, and Pre-COVID 2019 vs Post-COVID 2024
  Fig 3: Decoupling Living Alone From Behavioral Solitude: Person-Level 5-Fold DR-AIPW Effects & Sensitivity Bounds (N=51,056)
  Fig 4: Oaxaca-Blinder Decompositions of Single-Person Household Life Satisfaction Penalty (-0.203) & Older-Adult Solitude Gap
"""
import os, json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = os.environ.get("OUT_DIR", "results")
R = json.load(open(os.path.join(OUT, "results.json"), encoding="utf-8"))
FIG_DIR = os.path.join(OUT, "figures")
os.makedirs(FIG_DIR, exist_ok=True)

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9.4,
    "axes.titlesize": 10.2,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.3,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
})

NAVY = "#1B365D"
TEAL = "#008080"
CRIMSON = "#B22222"
AMBER = "#D97706"
SLATE = "#475569"
INDIGO = "#4F46E5"

# ============================================================================
# FIGURE 1: Within-Person 2-Day Diary FE — (A) Pivot ILR CoDA & (B) +60 Min Isotemporal
# ============================================================================
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.4, 5.2))

ILR = R["ilr_within_fe"]
piv_k = ["others", "family", "spouse", "alone"]
piv_l = ["Non-Family\n(Friends/Others)", "Other Family\n(Children/Parents)", "Partner /\nSpouse", "Solitude\n(Alone)"]
y1 = np.arange(len(piv_k))[::-1]
off = 0.14
for i, pk in enumerate(piv_k):
    yi = y1[i]
    m_m = ILR["mood"][pk]; m_h = ILR["daily_hlth"][pk]
    ax1.errorbar(m_m["beta"], yi + off, xerr=1.96*m_m["se"], fmt="o", color=NAVY, capsize=3.2, ms=6.2, lw=2.0,
                 label="Daily mood (1–5, within person)" if i == 0 else None)
    ax1.errorbar(m_h["beta"], yi - off, xerr=1.96*m_h["se"], fmt="s", color=TEAL, capsize=3.2, ms=5.8, lw=2.0,
                 label="Same-day health (1–5, within person)" if i == 0 else None)
    ax1.text(m_m["beta"] + (0.005 if m_m["beta"] >= 0 else -0.005), yi + off + 0.10, f"{m_m['beta']:+.3f}",
             ha="left" if m_m["beta"] >= 0 else "right", va="bottom", fontsize=7.8, color=NAVY, fontweight="bold")
ax1.axvline(0.0, color="#334155", ls="--", lw=1.0)
ax1.set_yticks(y1); ax1.set_yticklabels(piv_l, fontsize=8.6)
ax1.set_xlim(-0.078, 0.078)
ax1.set_ylim(-0.65, 3.65)
ax1.set_xlabel("Within-Person Pivot ILR_1 Coefficient (95% CI)")
ax1.set_title("A. Four-part relational composition", pad=10, fontsize=9.8)
ax1.legend(loc="upper left", frameon=True, facecolor="white", edgecolor="#CBD5E1", fontsize=7.6)
ax1.grid(axis="x", alpha=0.22, ls=":")

ISO = R["isotemporal_within_fe"]
iso_k = ["alone_to_others", "alone_to_spouse", "alone_to_family"]
iso_l = ["+60 Min: Alone ->\nNon-Family Friends/Others", "+60 Min: Alone ->\nPartner / Spouse", "+60 Min: Alone ->\nOther Family"]
x2 = np.arange(3); w = 0.34
m_vals = [ISO["mood"][k]["beta_per_hr"] for k in iso_k]
m_errs = [1.96*ISO["mood"][k]["se"] for k in iso_k]
h_vals = [ISO["daily_hlth"][k]["beta_per_hr"] for k in iso_k]
h_errs = [1.96*ISO["daily_hlth"][k]["se"] for k in iso_k]

ax2.bar(x2 - w/2, m_vals, width=w, yerr=m_errs, capsize=3.5, color=NAVY, alpha=0.92, label="Daily mood (1–5)")
ax2.bar(x2 + w/2, h_vals, width=w, yerr=h_errs, capsize=3.5, color=TEAL, alpha=0.92, label="Same-day health (1–5)")
for i in range(3):
    ax2.text(x2[i] - w/2, m_vals[i] + m_errs[i] + 0.0025, f"{m_vals[i]:+.3f}", ha="center", va="bottom", fontsize=8.2, fontweight="bold", color=NAVY)
    ax2.text(x2[i] + w/2, max(h_vals[i], 0) + h_errs[i] + 0.0025, f"{h_vals[i]:+.3f}", ha="center", va="bottom", fontsize=8.2, fontweight="bold", color=TEAL)
ax2.axhline(0.0, color="#334155", lw=1.0)
ax2.set_xticks(x2); ax2.set_xticklabels(iso_l, fontsize=8.4)
ax2.set_ylim(-0.012, 0.070)
ax2.set_ylabel("Within-person difference per 60 min (95% CI)")
ax2.set_title("B. 60 minutes reallocated from time alone", pad=10, fontsize=9.8)
ax2.legend(loc="upper right", frameon=True, facecolor="white", edgecolor="#CBD5E1", fontsize=8.0)
ax2.grid(axis="y", alpha=0.22, ls=":")

plt.tight_layout(w_pad=2.5)
plt.savefig(os.path.join(FIG_DIR, "Fig1_WithinPerson_ILR_CoDA_and_Isotemporal_FE.png"))
plt.close()

# ============================================================================
# FIGURE 2: Subgroup Within-Person Isotemporal Substitution (Solo HH, Age 65+, Wave)
# ============================================================================
fig, ax = plt.subplots(figsize=(12.2, 5.2))
SF = R["subgroup_within_fe"]
s_order = [
    ("single_hh", "Single-Person HH\n(n = 7,874)"),
    ("multi_hh",  "Multi-Person HH\n(n = 43,182)"),
    ("age65p",    "Older Adults 65+\n(n = 12,344)"),
    ("age_u65",   "Adults Aged <65\n(n = 38,712)"),
]
xs = np.arange(len(s_order)); w = 0.25
v_oth = [SF[k]["to_others"]["b"] for k, _ in s_order]; e_oth = [1.96*SF[k]["to_others"]["se"] for k, _ in s_order]
v_fam = [SF[k]["to_family"]["b"] for k, _ in s_order]; e_fam = [1.96*SF[k]["to_family"]["se"] for k, _ in s_order]
v_sp  = [SF[k]["to_spouse"]["b"] for k, _ in s_order]; e_sp  = [1.96*SF[k]["to_spouse"]["se"] for k, _ in s_order]

ax.bar(xs - w, v_oth, width=w, yerr=e_oth, capsize=2.8, color=NAVY, alpha=0.92, label="+60 Min: Alone -> Non-Family Friends/Others")
ax.bar(xs,     v_fam, width=w, yerr=e_fam, capsize=2.8, color=TEAL, alpha=0.92, label="+60 Min: Alone -> Other Family (Non-Spouse)")
ax.bar(xs + w, v_sp,  width=w, yerr=e_sp,  capsize=2.8, color=AMBER, alpha=0.92, label="+60 Min: Alone -> Partner / Spouse")
for i in range(len(s_order)):
    ax.text(xs[i] - w, v_oth[i] + e_oth[i] + 0.0025, f"{v_oth[i]:+.3f}", ha="center", va="bottom", fontsize=7.5, fontweight="bold", color=NAVY)
    ax.text(xs[i],     max(v_fam[i], 0) + e_fam[i] + 0.0025, f"{v_fam[i]:+.3f}", ha="center", va="bottom", fontsize=7.5, fontweight="bold", color=TEAL)
ax.axvline(1.5, color="#CBD5E1", ls="--", lw=1.1)
ax.axhline(0.0, color="#334155", lw=1.0)
ax.set_xticks(xs); ax.set_xticklabels([l for _, l in s_order], fontsize=8.6)
ax.set_ylim(-0.025, 0.100)
ax.set_ylabel("Within-person mood difference per 60 min (95% CI)")
ax.set_title("Within-person mood differences by household type and age", pad=12)
ax.legend(loc="upper right", frameon=True, facecolor="white", edgecolor="#CBD5E1", fontsize=8.1)
ax.grid(axis="y", alpha=0.22, ls=":")

plt.tight_layout()
plt.savefig(os.path.join(FIG_DIR, "Fig2_Subgroup_WithinPerson_Mood_Heterogeneity.png"))
plt.close()

# ============================================================================
# FIGURE 3: Decoupling Living Alone From Behavioral Solitude (Person-Level DR-AIPW)
# ============================================================================
fig, ax = plt.subplots(figsize=(12.2, 5.4))
CA = R["causal_aipw"]
c_specs = [
    ("oth60_mood", "Non-Family Contact (>=60m/d) -> Daily Mood",        TEAL),
    ("oth60_hlth", "Non-Family Contact (>=60m/d) -> Self-Rated Health", TEAL),
    ("oth60_life", "Non-Family Contact (>=60m/d) -> Life Satisfaction", TEAL),
    ("sp120_life", "Partner Co-Presence (>=120m/d) -> Life Satisfaction", INDIGO),
    ("live1_mood", "Living Alone (adj. solitude) -> Daily Mood",        AMBER),
    ("live1_life", "Living Alone (adj. solitude) -> Life Satisfaction", SLATE),
    ("sol75_hlth", "Chronic Solitude (>=75% Alone) -> Self-Rated Health", CRIMSON),
    ("sol75_mood", "Chronic Solitude (>=75% Alone) -> Daily Mood",      CRIMSON),
    ("sol75_life", "Chronic Solitude (>=75% Alone) -> Life Satisfaction", CRIMSON),
]
yc = np.arange(len(c_specs))[::-1]
for yi, (cid, lbl, col) in zip(yc, c_specs):
    c = CA[cid]
    smd = c["smd"]; se_s = c["se"] / c["y_sd"]
    ax.errorbar(smd, yi, xerr=1.96*se_s, fmt="o", color=col, capsize=3.2, ms=6.4, lw=2.0)
    ax.text(1.02, yi, f"SMD {smd:+.2f} (ATE {c['ate']:+.3f}) | RV {c['rv_q1_pct']:.1f}% | E={c['e_val']:.2f}",
            transform=ax.get_yaxis_transform(), va="center", ha="left", fontsize=8.2, color="#1E293B")
ax.axvline(0.0, color="#334155", ls="--", lw=1.0)
ax.axhline(4.5, color="#CBD5E1", ls=":", lw=1.0)
ax.axhline(2.5, color="#CBD5E1", ls=":", lw=1.0)
ax.set_yticks(yc); ax.set_yticklabels([s[1] for s in c_specs], fontsize=8.7)
ax.set_xlim(-0.26, 0.29)
ax.set_xlabel("Standardised adjusted difference, AIPW (95% CI)")
ax.set_title("Person-level adjusted differences (N = 51,056)", pad=12)
ax.grid(axis="x", alpha=0.22, ls=":")

plt.tight_layout()
fig.subplots_adjust(right=0.69)
plt.savefig(os.path.join(FIG_DIR, "Fig3_DRAIPW_LivingAlone_vs_ChronicSolitude.png"))
plt.close()

# ============================================================================
# FIGURE 4: Oaxaca-Blinder Decompositions (Solo HH Penalty & Older-Adult Solitude)
# ============================================================================
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 5.2))

ox_sl = R["oaxaca"]["solo_life"]
bv_sl = ox_sl["by_var"]
comps1 = [
    ("Raw gap", ox_sl["raw_gap"], NAVY),
    ("Total explained (77.0%)", ox_sl["explained"], TEAL),
    ("  Daily Solitude Share", bv_sl["share_alone"], CRIMSON),
    ("  Widowhood / Divorce", bv_sl["wid_div"], CRIMSON),
    ("  Older Age & Education", bv_sl["age65p"] + bv_sl["college"], "#0D9488"),
    ("  Fatigue and time pressure", bv_sl["fatigue"] + bv_sl["time_press"], AMBER),
    ("  Non-family minutes", bv_sl["min_others"], AMBER),
    ("Unexplained", ox_sl["unexplained"], SLATE),
]
y1 = np.arange(len(comps1))[::-1]
for yi, (lbl, val, col) in zip(y1, comps1):
    ax1.barh(yi, val, height=0.60, color=col, alpha=0.90)
    dx = 0.008 if val >= 0 else -0.008
    ha = "left" if val >= 0 else "right"
    ax1.text(val + dx, yi, f"{val:+.3f}", va="center", ha=ha, fontsize=8.1, fontweight="bold", color="#1E293B")
ax1.axvline(0.0, color="#334155", lw=1.0)
ax1.set_yticks(y1); ax1.set_yticklabels([c[0] for c in comps1], fontsize=8.4)
ax1.set_xlim(-0.27, 0.11)
ax1.set_xlabel("Contribution to Single- vs. Multi-Person HH Life Satisfaction (1–5 pts)")
ax1.set_title("A. Life satisfaction gap, single-person households", pad=10, fontsize=9.6)
ax1.grid(axis="x", alpha=0.22, ls=":")

ox_as = R["oaxaca"]["age65_sol"]
bv_as = ox_as["by_var"]
comps2 = [
    ("Raw gap", ox_as["raw_gap"]*100, NAVY),
    ("Total explained (37.7%)", ox_as["explained"]*100, TEAL),
    ("  Single-Person Living", bv_as["live_alone"]*100, "#0D9488"),
    ("  College education", bv_as["college"]*100, "#0D9488"),
    ("  Widowhood / Divorce", bv_as["wid_div"]*100, "#0D9488"),
    ("  Married", bv_as["married"]*100, AMBER),
    ("Unexplained", ox_as["unexplained"]*100, CRIMSON),
]
y2 = np.arange(len(comps2))[::-1]
for yi, (lbl, val, col) in zip(y2, comps2):
    ax2.barh(yi, val, height=0.60, color=col, alpha=0.90)
    dx = 0.25 if val >= 0 else -0.25
    ha = "left" if val >= 0 else "right"
    ax2.text(val + dx, yi, f"{val:+.2f} pp", va="center", ha=ha, fontsize=8.1, fontweight="bold", color="#1E293B")
ax2.axvline(0.0, color="#334155", lw=1.0)
ax2.set_yticks(y2); ax2.set_yticklabels([c[0] for c in comps2], fontsize=8.4)
ax2.set_xlim(-3.0, 9.2)
ax2.set_xlabel("Contribution to Older Adults (65+ vs. <65) Solitude Share Gap (pp)")
ax2.set_title("B. Solitude share gap, age 65+ vs. under 65", pad=10, fontsize=9.6)
ax2.grid(axis="x", alpha=0.22, ls=":")

plt.tight_layout(w_pad=2.5)
plt.savefig(os.path.join(FIG_DIR, "Fig4_OaxacaBlinder_SoloHH_and_Aging_Solitude.png"))
plt.close()
print("[OK] Generated all 4 300-DPI Figures in", FIG_DIR)
