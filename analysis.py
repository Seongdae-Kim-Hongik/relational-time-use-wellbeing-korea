#!/usr/bin/env python3
"""
Relational time use and daily well-being, Korea Time Use Survey 2019 and 2024.
Within-person (two diary days) compositional and isotemporal models, cross-fitted AIPW
comparisons and Oaxaca-Blinder decompositions.
Daily mood: 7-point in 2019 and 5-point in 2024 (1 = very good in both). 2019 is mapped to
the 5-point range as 1 + 4*(7 - x)/6 and 2024 as 6 - x, so that higher = better.
"""
import os, sys, re, json
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import statsmodels.api as sm

RDIR = os.environ.get("OUT_DIR", "results")
os.makedirs(RDIR, exist_ok=True)
# Path to the Korea Time Use Survey "who-with" main-activity file (obtain from MDIS; not redistributed)
PARQ = os.environ["KTUS_PARQUET"]
from estimators import cross_fitted_dml_aipw, cinelli_hazlett_and_oster

pf = pq.ParquetFile(PARQ)
cols = pf.schema_arrow.names

meta_cols = [
    "연도", "가구일련번호", "가구원일련번호", "평토일구분코드", "요일구분코드",
    "성별코드", "만연령", "혼인상태코드", "교육정도코드", "경제활동상태코드",
    "전체가구원수", "읍면부동부코드", "삶만족도코드", "여가만족도코드",
    "건강상태코드", "기분상태코드", "시간부족함정도코드", "피곤함정도코드", "연간_가구원가중값"
]
meta = pf.read_row_group(0, columns=meta_cols).to_pandas()
m1924 = meta["연도"].isin([2019, 2024]).values
d = meta.iloc[m1924].reset_index(drop=True)
print(f"Loaded 2019+2024 diaries: N = {len(d):,} ({(d['연도']==2019).sum():,} in 2019, {(d['연도']==2024).sum():,} in 2024)")

# Build 4-part relational time minutes cleanly per wave:
#   Alone = Code 1
#   Spouse = Code 2
#   Family = Codes 3,4,5,6 (+7 in 2019)
#   Others = Code 9 (Non-family: friends, colleagues, acquaintances)
def sum_cols_for_mask(col_list, mask_arr):
    if not col_list:
        return np.zeros(mask_arr.sum(), dtype=np.float64)
    df_c = pf.read_row_group(0, columns=col_list).to_pandas().iloc[mask_arr]
    return df_c.apply(pd.to_numeric, errors="coerce").fillna(0.0).sum(axis=1).values

# Also identify whether "식사하기" exists in 2024 vs 2019 so we compute BOTH full relational & matched-activity (excluding 식사하기) sensitivity!
c19_by_code = {k: [] for k in ["1", "2", "3", "4", "5", "6", "7", "9"]}
c24_by_code = {k: [] for k in ["1", "2", "3", "4", "5", "6", "9"]}
c24_noeat   = {k: [] for k in ["1", "2", "3", "4", "5", "6", "9"]}
for c in cols:
    m19 = re.search(r"주행동시간량_함께한사람(\d+)_", c)
    if m19 and m19.group(1) in c19_by_code:
        c19_by_code[m19.group(1)].append(c)
    m24 = re.search(r"함께있던사람\[(\d+)\]", c)
    if m24 and m24.group(1) in c24_by_code:
        c24_by_code[m24.group(1)].append(c)
        if not c.endswith("_식사하기"):
            c24_noeat[m24.group(1)].append(c)

m19_full = (meta["연도"] == 2019).values
m24_full = (meta["연도"] == 2024).values
idx19 = (d["연도"] == 2019).values
idx24 = (d["연도"] == 2024).values

for k_out in ["min_alone", "min_spouse", "min_family", "min_others", "min_alone_noeat", "min_tot_noeat"]:
    d[k_out] = 0.0

d.loc[idx19, "min_alone"]  = sum_cols_for_mask(c19_by_code["1"], m19_full)
d.loc[idx19, "min_spouse"] = sum_cols_for_mask(c19_by_code["2"], m19_full)
d.loc[idx19, "min_family"] = sum_cols_for_mask(c19_by_code["3"] + c19_by_code["4"] + c19_by_code["5"] + c19_by_code["6"] + c19_by_code["7"], m19_full)
d.loc[idx19, "min_others"] = sum_cols_for_mask(c19_by_code["9"], m19_full)

d.loc[idx24, "min_alone"]  = sum_cols_for_mask(c24_by_code["1"], m24_full)
d.loc[idx24, "min_spouse"] = sum_cols_for_mask(c24_by_code["2"], m24_full)
d.loc[idx24, "min_family"] = sum_cols_for_mask(c24_by_code["3"] + c24_by_code["4"] + c24_by_code["5"] + c24_by_code["6"], m24_full)
d.loc[idx24, "min_others"] = sum_cols_for_mask(c24_by_code["9"], m24_full)

# Matched-basket (excluding eating added in 2024) for pure 2019 vs 2024 temporal comparison
d.loc[idx19, "min_alone_noeat"] = d.loc[idx19, "min_alone"]
d.loc[idx19, "min_tot_noeat"]   = d.loc[idx19, ["min_alone", "min_spouse", "min_family", "min_others"]].sum(axis=1)
a24_ne = sum_cols_for_mask(c24_noeat["1"], m24_full)
s24_ne = sum_cols_for_mask(c24_noeat["2"], m24_full)
f24_ne = sum_cols_for_mask(c24_noeat["3"] + c24_noeat["4"] + c24_noeat["5"] + c24_noeat["6"], m24_full)
o24_ne = sum_cols_for_mask(c24_noeat["9"], m24_full)
d.loc[idx24, "min_alone_noeat"] = a24_ne
d.loc[idx24, "min_tot_noeat"]   = a24_ne + s24_ne + f24_ne + o24_ne

d["min_total"] = d["min_alone"] + d["min_spouse"] + d["min_family"] + d["min_others"]
d["min_social"] = d["min_spouse"] + d["min_family"] + d["min_others"]
d["share_alone"] = np.where(d["min_total"] > 0, d["min_alone"] / d["min_total"], np.nan)
d["share_alone_noeat"] = np.where(d["min_tot_noeat"] > 0, d["min_alone_noeat"] / d["min_tot_noeat"], np.nan)
d["share_spouse"] = np.where(d["min_total"] > 0, d["min_spouse"] / d["min_total"], np.nan)
d["share_family"] = np.where(d["min_total"] > 0, d["min_family"] / d["min_total"], np.nan)
d["share_others"] = np.where(d["min_total"] > 0, d["min_others"] / d["min_total"], np.nan)

# Reverse-code ALL subjective outcomes so HIGHER = MORE of the named construct
_mr = pd.to_numeric(d["기분상태코드"], errors="coerce")
d["mood"] = np.where(d["연도"]==2019, 1.0+4.0*(7.0-_mr)/6.0, 6.0-_mr)      # 1 (worst) .. 7 (best daily mood)
d["daily_hlth"]  = 6.0 - pd.to_numeric(d["건강상태코드"], errors="coerce")      # 1 (very poor) .. 5 (very good)
d["life_sat"]    = 6.0 - pd.to_numeric(d["삶만족도코드"], errors="coerce")      # 1 (very dissat) .. 5 (very sat)
d["leis_sat"]    = 6.0 - pd.to_numeric(d["여가만족도코드"], errors="coerce")    # 1 .. 5
d["time_press"]  = 5.0 - pd.to_numeric(d["시간부족함정도코드"], errors="coerce") # 1 (never) .. 4 (always pressed)
d["fatigue"]     = 5.0 - pd.to_numeric(d["피곤함정도코드"], errors="coerce")    # 1 (not tired) .. 4 (very tired)

# Person ID & covariates
d["pid"] = d["연도"].astype(str) + "_" + d["가구일련번호"].astype(str) + "_" + d["가구원일련번호"].astype(int).astype(str)
d["wt"]  = pd.to_numeric(d["연간_가구원가중값"], errors="coerce").fillna(1.0)
d["w_norm"] = d["wt"] / d["wt"].mean()
d["yr2024"]   = (d["연도"] == 2024).astype(float)
d["female"]   = (d["성별코드"] == 2).astype(float)
d["age"]      = pd.to_numeric(d["만연령"], errors="coerce")
d["age65p"]   = (d["age"] >= 65).astype(float)
d["age_10_29"]= (d["age"] < 30).astype(float)
d["age_45_64"]= ((d["age"] >= 45) & (d["age"] < 65)).astype(float)
d["married"]  = (d["혼인상태코드"] == 2).astype(float)
d["wid_div"]  = (d["혼인상태코드"].isin([3, 4])).astype(float)
d["college"]  = (d["교육정도코드"] >= 4).astype(float)
d["employed"] = (d["경제활동상태코드"] == 1).astype(float)
d["live_alone"]= (d["전체가구원수"] == 1).astype(float)
d["rural"]    = (d["읍면부동부코드"] == 2).astype(float)
d["is_sat"]   = (d["평토일구분코드"] == 2).astype(float)
d["is_sun"]   = (d["평토일구분코드"] == 3).astype(float)
d["is_wknd"]  = (d["평토일구분코드"].isin([2, 3])).astype(float)

# Restrict to complete balanced 2-day diaries with >0 relational minutes
d = d.dropna(subset=["mood", "daily_hlth", "life_sat", "leis_sat", "share_alone", "age", "employed"]).copy()
vc = d["pid"].value_counts()
valid_pids = set(vc[vc == 2].index)
d = d[d["pid"].isin(valid_pids)].sort_values(["pid", "요일구분코드"]).reset_index(drop=True)
N_diaries = len(d)
N_persons = d["pid"].nunique()
print(f"Complete balanced 2-day diary panel: N_diaries = {N_diaries:,} across N_persons = {N_persons:,}")

# Verify polarity sanity check
print(f"Polarity check: corr(mood, life_sat)={d['mood'].corr(d['life_sat']):+.3f} | corr(daily_hlth, age)={d['daily_hlth'].corr(d['age']):+.3f} | corr(mood, share_alone)={d['mood'].corr(d['share_alone']):+.3f}")

def wmean(v, w):
    return float(np.average(v, weights=w))

# ============================================================================
# 1. DESCRIPTIVE & 2019 vs 2024 RELATIONAL SOLITUDE PROFILE
# ============================================================================
wave_sum = {}
for yv in [2019, 2024]:
    g = d[d["연도"] == yv]
    g1 = g[g["live_alone"] == 1]; g0 = g[g["live_alone"] == 0]
    wave_sum[str(yv)] = {
        "n_diaries": int(len(g)), "n_persons": int(g["pid"].nunique()),
        "live_alone_pct": wmean(g["live_alone"], g["wt"]) * 100.0,
        "min_alone": wmean(g["min_alone"], g["wt"]),
        "min_spouse": wmean(g["min_spouse"], g["wt"]),
        "min_family": wmean(g["min_family"], g["wt"]),
        "min_others": wmean(g["min_others"], g["wt"]),
        "min_total": wmean(g["min_total"], g["wt"]),
        "share_alone_pct": wmean(g["share_alone"], g["wt"]) * 100.0,
        "share_alone_noeat_pct": wmean(g["share_alone_noeat"].fillna(g["share_alone"]), g["wt"]) * 100.0,
        "min_alone_1p": wmean(g1["min_alone"], g1["wt"]),
        "share_alone_1p_pct": wmean(g1["share_alone"], g1["wt"]) * 100.0,
        "share_alone_multi_pct": wmean(g0["share_alone"], g0["wt"]) * 100.0,
        "mood_mean": wmean(g["mood"], g["wt"]),
        "daily_hlth_mean": wmean(g["daily_hlth"], g["wt"]),
        "life_sat_mean": wmean(g["life_sat"], g["wt"]),
    }
    w0 = wave_sum[str(yv)]
    print(f"  {yv} (N={w0['n_diaries']:,}): 1pHH={w0['live_alone_pct']:.1f}% | Alone={w0['min_alone']:.1f}m ({w0['share_alone_pct']:.1f}%, no-eat {w0['share_alone_noeat_pct']:.1f}%) | Spouse={w0['min_spouse']:.1f}m | Fam={w0['min_family']:.1f}m | Oth={w0['min_others']:.1f}m | Mood={w0['mood_mean']:.3f}")

# ============================================================================
# 2. 4-PART ILR COMPOSITIONAL DATA ANALYSIS (CoDA) + EXACT WITHIN-PERSON 2-DAY DIARY FE!
# ============================================================================
# Replace structural 0s with multiplicative small-value closure (eps = 5.0 min) on 4-part simplex
eps = 5.0
c_a = d["min_alone"].values + eps
c_s = d["min_spouse"].values + eps
c_f = d["min_family"].values + eps
c_o = d["min_others"].values + eps
c_sum = c_a + c_s + c_f + c_o
p_a, p_s, p_f, p_o = c_a / c_sum, c_s / c_sum, c_f / c_sum, c_o / c_sum

# 4 Standard Pivot ILR Coordinates (first pivot = focal component vs geometric mean of remaining 3!)
def build_pivot_ilr(p1, p2, p3, p4):
    z1 = np.sqrt(3.0 / 4.0) * np.log(p1 / np.cbrt(p2 * p3 * p4))
    z2 = np.sqrt(2.0 / 3.0) * np.log(p2 / np.sqrt(p3 * p4))
    z3 = np.sqrt(1.0 / 2.0) * np.log(p3 / p4)
    return z1, z2, z3

# Exact Within-Person First-Difference (mathematically identical to Person FE for T = 2!)
# Pair Day 2 minus Day 1 for every unique person (all pairs)
d1 = d.iloc[0::2].reset_index(drop=True)
d2 = d.iloc[1::2].reset_index(drop=True)
assert (d1["pid"].values == d2["pid"].values).all(), "2-day pairing mismatch!"

# Within-person FE helper (clustered/HC3 robust SE on exact T=2 person-differenced equation!)
def run_within_fe(y_col, X_df, w_vec):
    dy = d2[y_col].values - d1[y_col].values
    dX = X_df.iloc[1::2].values - X_df.iloc[0::2].values
    # Weighted OLS without intercept (exact 2-period FE) — include constant for Day2 order effect!
    dX_c = np.column_stack([np.ones(len(dy)), dX])
    m = sm.WLS(dy, dX_c, weights=w_vec).fit(cov_type="HC3")
    return m

w_p = d1["w_norm"].values

print("\n=== 2A. EXACT WITHIN-PERSON 2-DAY DIARY FIXED EFFECTS — 4-PART ILR CoDA (N=51,188 PERSONS) ===")
ilr_fe = {}
pivots = [
    ("alone",  (p_a, p_s, p_f, p_o), "Solitude (Alone vs. All Social Contexts)"),
    ("spouse", (p_s, p_a, p_f, p_o), "Partner/Spouse Co-Presence vs. Others"),
    ("family", (p_f, p_a, p_s, p_o), "Other Family Co-Presence vs. Others"),
    ("others", (p_o, p_a, p_s, p_f), "Non-Family (Friends/Colleagues) vs. Others"),
]
for oc_k, oc_col in [("mood", "mood"), ("daily_hlth", "daily_hlth")]:
    ilr_fe[oc_k] = {}
    for pk, (q1, q2, q3, q4), plbl in pivots:
        z1, z2, z3 = build_pivot_ilr(q1, q2, q3, q4)
        X_ilr = pd.DataFrame({
            "z1": z1, "z2": z2, "z3": z3,
            "is_sat": d["is_sat"].values, "is_sun": d["is_sun"].values,
            "log_tot": np.log1p(d["min_total"].values),
        })
        m = run_within_fe(oc_col, X_ilr, w_p)
        b = float(m.params[1]); se = float(m.bse[1]); p = float(m.pvalues[1])
        ilr_fe[oc_k][pk] = {"label": plbl, "beta": b, "se": se, "ci_lo": b - 1.96*se, "ci_hi": b + 1.96*se, "p": p}
        print(f"  [{oc_k:10s}] {plbl:44s}: ILR_1 = {b:+.4f} (SE={se:.4f}, p={p:.2e})")

print("\n=== 2B. EXACT WITHIN-PERSON 2-DAY ISOTEMPORAL SUBSTITUTION (PER +60 MIN REALLOCATED FROM ALONE!) ===")
# Linear isotemporal model holding min_total constant: include min_spouse/60, min_family/60, min_others/60, min_total/60
# Coefficient on min_spouse/60 = exact within-person effect of substituting +60 min Alone -> +60 min Spouse!
X_iso = pd.DataFrame({
    "h_spouse": d["min_spouse"].values / 60.0,
    "h_family": d["min_family"].values / 60.0,
    "h_others": d["min_others"].values / 60.0,
    "h_total":  d["min_total"].values / 60.0,
    "is_sat":   d["is_sat"].values,
    "is_sun":   d["is_sun"].values,
})
iso_fe = {}
for oc_k, oc_col in [("mood", "mood"), ("daily_hlth", "daily_hlth")]:
    m = run_within_fe(oc_col, X_iso, w_p)
    # Also stratified by Single-Person HH vs Multi-Person HH & 2019 vs 2024!
    iso_fe[oc_k] = {}
    for idx_b, nm in [(1, "alone_to_spouse"), (2, "alone_to_family"), (3, "alone_to_others")]:
        b = float(m.params[idx_b]); se = float(m.bse[idx_b]); p = float(m.pvalues[idx_b])
        iso_fe[oc_k][nm] = {"beta_per_hr": b, "se": se, "ci_lo": b - 1.96*se, "ci_hi": b + 1.96*se, "p": p}
        print(f"  [{oc_k:10s}] +1 hr {nm:16s}: {b:+.4f} (SE={se:.4f}, p={p:.2e})")

# Subgroup within-person FE: Single-Person HH vs Multi-Person HH & Older 65+ vs <65 (Alone -> Others / Spouse)
sub_fe = {}
for sname, smask in [
    ("single_hh", (d1["live_alone"] == 1).values),
    ("multi_hh",  (d1["live_alone"] == 0).values),
    ("age65p",    (d1["age65p"] == 1).values),
    ("age_u65",   (d1["age65p"] == 0).values),
    ("wave2019",  (d1["yr2024"] == 0).values),
    ("wave2024",  (d1["yr2024"] == 1).values),
]:
    dy_m = (d2["mood"].values - d1["mood"].values)[smask]
    dX_m = (X_iso.iloc[1::2].values - X_iso.iloc[0::2].values)[smask]
    m_s = sm.WLS(dy_m, np.column_stack([np.ones(len(dy_m)), dX_m]), weights=w_p[smask]).fit(cov_type="HC3")
    sub_fe[sname] = {
        "n_persons": int(smask.sum()),
        "to_spouse": {"b": float(m_s.params[1]), "se": float(m_s.bse[1]), "p": float(m_s.pvalues[1])},
        "to_family": {"b": float(m_s.params[2]), "se": float(m_s.bse[2]), "p": float(m_s.pvalues[2])},
        "to_others": {"b": float(m_s.params[3]), "se": float(m_s.bse[3]), "p": float(m_s.pvalues[3])},
    }
    sf = sub_fe[sname]
    print(f"  [Subgroup FE {sname:10s} n={sf['n_persons']:5d}] Spouse={sf['to_spouse']['b']:+.4f} | Fam={sf['to_family']['b']:+.4f} | Friends/Oth={sf['to_others']['b']:+.4f}")

# ============================================================================
# 3. PERSON-LEVEL 5-FOLD CROSS-FITTED DR-AIPW + OSTER / RV / E-VALUE 
# ============================================================================
# Collapse to 1 row per person (exact 2-day person average) so person-level inference has ZERO repeated-measure inflation!
p_df = d.groupby("pid", as_index=False).agg({
    "wt": "first", "w_norm": "first", "yr2024": "first", "female": "first", "age": "first",
    "age65p": "first", "age_10_29": "first", "age_45_64": "first", "married": "first",
    "wid_div": "first", "college": "first", "employed": "first", "live_alone": "first", "rural": "first",
    "mood": "mean", "daily_hlth": "mean", "life_sat": "first", "leis_sat": "first",
    "time_press": "first", "fatigue": "first",
    "min_alone": "mean", "min_spouse": "mean", "min_family": "mean", "min_others": "mean",
    "min_total": "mean", "share_alone": "mean",
})
p_df["solitude_75"] = (p_df["share_alone"] >= 0.75).astype(float)
p_df["high_others"] = (p_df["min_others"] >= 60.0).astype(float)
p_df["high_spouse"] = (p_df["min_spouse"] >= 120.0).astype(float)
p_df["log_tot"]     = np.log1p(p_df["min_total"])

print(f"\n=== 3. PERSON-LEVEL 5-FOLD DR-AIPW COMPARISONS (N = {len(p_df):,} UNIQUE PERSONS) ===")
base_p = ["female", "age_10_29", "age_45_64", "age65p", "married", "wid_div", "college", "employed", "rural", "yr2024", "log_tot"]
causal_specs = [
    ("sol75_mood",  "solitude_75", "mood",       base_p + ["live_alone"], "Chronic Solitude (>=75% Alone) -> Daily Mood"),
    ("sol75_life",  "solitude_75", "life_sat",   base_p + ["live_alone"], "Chronic Solitude (>=75% Alone) -> Life Satisfaction"),
    ("sol75_hlth",  "solitude_75", "daily_hlth", base_p + ["live_alone"], "Chronic Solitude (>=75% Alone) -> Self-Rated Health"),
    ("sol75_leis",  "solitude_75", "leis_sat",   base_p + ["live_alone"], "Chronic Solitude (>=75% Alone) -> Leisure Satisfaction"),
    ("live1_life",  "live_alone",  "life_sat",   base_p + ["share_alone"], "Living Alone (adj. solitude) -> Life Satisfaction"),
    ("live1_mood",  "live_alone",  "mood",       base_p + ["share_alone"], "Living Alone (adj. solitude) -> Daily Mood"),
    ("oth60_mood",  "high_others", "mood",       base_p + ["live_alone"], "Non-Family Contact (>=60m/d) -> Daily Mood"),
    ("oth60_life",  "high_others", "life_sat",   base_p + ["live_alone"], "Non-Family Contact (>=60m/d) -> Life Satisfaction"),
    ("oth60_hlth",  "high_others", "daily_hlth", base_p + ["live_alone"], "Non-Family Contact (>=60m/d) -> Self-Rated Health"),
    ("sp120_life",  "high_spouse", "life_sat",   [c for c in base_p if c not in ["married", "wid_div"]] + ["live_alone"], "Partner Co-Presence (>=120m/d) -> Life Satisfaction"),
]

causal_aipw = {}
for cid, tr, oc, ccols, lbl in causal_specs:
    res = cross_fitted_dml_aipw(p_df[ccols], p_df[tr], p_df[oc], sample_weight=p_df["w_norm"], n_splits=5, seed=42)
    m_sh = sm.WLS(p_df[oc], sm.add_constant(p_df[[tr]]), weights=p_df["w_norm"]).fit()
    m_lg = sm.WLS(p_df[oc], sm.add_constant(p_df[[tr] + ccols]), weights=p_df["w_norm"]).fit(cov_type="HC3")
    y_sd = float(p_df[oc].std())
    sens = cinelli_hazlett_and_oster(
        float(m_sh.params[tr]), float(m_sh.rsquared),
        float(m_lg.params[tr]), float(m_lg.rsquared),
        float(m_lg.bse[tr]), int(m_lg.df_resid), sd_y=y_sd
    )
    smd = float(res["dml_ate"] / y_sd)
    causal_aipw[cid] = {
        "label": lbl, "n": int(len(p_df)), "y_sd": y_sd,
        "ate": float(res["dml_ate"]), "se": float(res["dml_se"]),
        "ci_lo": float(res["dml_ci_lo"]), "ci_hi": float(res["dml_ci_hi"]),
        "p": float(res["dml_p"]), "smd": smd,
        "oster_delta": float(sens["oster_delta"]),
        "rv_q1_pct": float(sens["rv_q1_pct"]),
        "rv_q1_a05_pct": float(sens["rv_q1_a05_pct"]),
        "e_val": float(sens["e_value"]),
        "e_val_ci": float(sens["e_value_ci"]),
    }
    c = causal_aipw[cid]
    print(f"  {lbl:54s} | ATE={c['ate']:+.3f} (SMD={c['smd']:+.2f}) | Oster={c['oster_delta']:6.2f} | RV={c['rv_q1_pct']:4.1f}% | E={c['e_val']:.2f}")

# ============================================================================
# 4. OAXACA-BLINDER DECOMPOSITIONS (SINGLE-PERSON HH & OLDER ADULTS 65+)
# ============================================================================
print("\n=== 4. OAXACA-BLINDER DECOMPOSITIONS (N = 51,188 PERSONS) ===")
def oaxaca_pooled(df_in, group_col, y_col, x_cols, w_col="w_norm"):
    g1 = df_in[df_in[group_col] == 1]
    g0 = df_in[df_in[group_col] == 0]
    m_p = sm.WLS(df_in[y_col], sm.add_constant(df_in[x_cols + [group_col]]), weights=df_in[w_col]).fit()
    b_p = m_p.params[x_cols]
    y1 = float(np.average(g1[y_col], weights=g1[w_col]))
    y0 = float(np.average(g0[y_col], weights=g0[w_col]))
    raw = y1 - y0
    by_var = {xc: float((np.average(g1[xc], weights=g1[w_col]) - np.average(g0[xc], weights=g0[w_col])) * b_p[xc]) for xc in x_cols}
    expl = float(sum(by_var.values()))
    return {
        "y1": y1, "y0": y0, "raw_gap": raw, "explained": expl, "unexplained": float(raw - expl),
        "explained_pct": float(expl / raw * 100.0) if abs(raw) > 1e-9 else 0.0,
        "unexplained_pct": float((raw - expl) / raw * 100.0) if abs(raw) > 1e-9 else 0.0,
        "by_var": by_var,
    }

ox_solo_life = oaxaca_pooled(p_df, "live_alone", "life_sat", ["female", "age65p", "married", "wid_div", "college", "employed", "rural", "share_alone", "min_others", "time_press", "fatigue"])
ox_age_sol   = oaxaca_pooled(p_df, "age65p", "share_alone", ["female", "married", "wid_div", "college", "employed", "live_alone", "rural", "yr2024"])
ox_age_life  = oaxaca_pooled(p_df, "age65p", "life_sat", ["female", "married", "wid_div", "college", "employed", "live_alone", "rural", "share_alone", "min_others", "time_press", "fatigue"])

oaxaca = {"solo_life": ox_solo_life, "age65_sol": ox_age_sol, "age65_life": ox_age_life}
for k, v in oaxaca.items():
    print(f"  {k:12s}: y1={v['y1']:.3f} vs y0={v['y0']:.3f} | raw={v['raw_gap']:+.3f} | expl={v['explained']:+.3f} ({v['explained_pct']:.1f}%) | unexpl={v['unexplained']:+.3f}")

OUT = {
    "sample": {
        "n_diaries": int(N_diaries), "n_persons": int(N_persons),
        "waves": "2019 (Pre-COVID) and 2024 (Post-COVID)",
        "female_pct": wmean(p_df["female"], p_df["wt"]) * 100.0,
        "age_mean": wmean(p_df["age"], p_df["wt"]),
        "age65p_pct": wmean(p_df["age65p"], p_df["wt"]) * 100.0,
        "live_alone_pct": wmean(p_df["live_alone"], p_df["wt"]) * 100.0,
        "solitude_75_pct": wmean(p_df["solitude_75"], p_df["wt"]) * 100.0,
        "mood_mean": wmean(p_df["mood"], p_df["wt"]),
        "daily_hlth_mean": wmean(p_df["daily_hlth"], p_df["wt"]),
        "life_sat_mean": wmean(p_df["life_sat"], p_df["wt"]),
    },
    "waves": wave_sum,
    "ilr_within_fe": ilr_fe,
    "isotemporal_within_fe": iso_fe,
    "subgroup_within_fe": sub_fe,
    "causal_aipw": causal_aipw,
    "oaxaca": oaxaca,
}
out_p = os.path.join(RDIR, "results.json")
with open(out_p, "w", encoding="utf-8") as f:
    json.dump(OUT, f, indent=2, ensure_ascii=False)
print("\n[SAVED]", out_p)
