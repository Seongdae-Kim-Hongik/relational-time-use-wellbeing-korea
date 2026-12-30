"""Cross-fitted AIPW, sensitivity (Oster, Cinelli-Hazlett, E-value) and related estimators."""
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.model_selection import StratifiedKFold
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor

WEBB6 = np.array([-np.sqrt(1.5), -1.0, -np.sqrt(0.5), np.sqrt(0.5), 1.0, np.sqrt(1.5)])


def wild_cluster_bootstrap_wls(y, X, treat_idx, clusters, weights=None, B=999, seed=42):
    """
    Exact Wild Cluster Bootstrap (Restricted null imposition WCR with Webb 6-point weights)
    for WLS linear models with few clusters.
    Returns dict: beta, se_cr, t_obs, p_asymp, p_wcb, ci_wcb_lo, ci_wcb_hi, n_clusters.
    """
    y = np.asarray(y, dtype=float)
    X = np.asarray(X, dtype=float)
    n, k = X.shape
    if weights is None:
        w = np.ones(n, dtype=float)
    else:
        w = np.asarray(weights, dtype=float)
    sw = np.sqrt(w)
    Xw = X * sw[:, None]
    yw = y * sw

    # Unrestricted WLS
    XtX_inv = np.linalg.pinv(Xw.T @ Xw)
    beta_hat = XtX_inv @ (Xw.T @ yw)
    resid_w = yw - Xw @ beta_hat

    # Cluster mapping
    uniq_c, c_idx = np.unique(clusters, return_inverse=True)
    G = len(uniq_c)

    def cr_se_t(b_vec, rw):
        # CR1 cluster-robust variance matrix: (G/(G-1)) * ((n-1)/(n-k)) * (X'X)^-1 (sum_g s_g s_g') (X'X)^-1
        scores = Xw * rw[:, None]
        # Aggregate scores by cluster
        Sg = np.zeros((G, k), dtype=float)
        np.add.at(Sg, c_idx, scores)
        meat = Sg.T @ Sg
        dfc = (G / max(G - 1, 1)) * ((n - 1) / max(n - k, 1))
        V = dfc * (XtX_inv @ meat @ XtX_inv)
        se = float(np.sqrt(max(V[treat_idx, treat_idx], 1e-18)))
        return se

    se_obs = cr_se_t(beta_hat, resid_w)
    b_obs = float(beta_hat[treat_idx])
    t_obs = b_obs / se_obs
    p_asymp = float(2.0 * stats.t.sf(abs(t_obs), df=max(G - 1, 1)))

    # Restricted WLS (imposing H0: beta[treat_idx] = 0)
    mask_r = np.arange(k) != treat_idx
    Xr = Xw[:, mask_r]
    br = np.linalg.pinv(Xr.T @ Xr) @ (Xr.T @ yw)
    yhat_r = Xr @ br
    er_w = yw - yhat_r

    # Precompute cluster-level projections for ultra-fast vectorized WCB!
    # For each bootstrap draw b: y*_w = yhat_r + v_g * er_w
    # Since Xw' yhat_r is orthogonal to Xr but not necessarily treat col, compute directly:
    # beta* = XtX_inv @ Xw' y*_w = beta_r_full + XtX_inv @ (sum_g v_g * S_r_g)
    # where S_r_g = sum_{i in g} Xw_i * er_w_i
    S_r_g = np.zeros((G, k), dtype=float)
    np.add.at(S_r_g, c_idx, Xw * er_w[:, None])
    # Also need M_g = sum_{i in g} Xw_i Xw_i' for exact CR residuals per bootstrap draw
    # Exact fast cluster-score identity:
    # For each cluster g, score*_g = sum_{i in g} Xw_i (v_g er_w_i - Xw_i' delta_b) = v_g S_r_g - M_g delta_b
    # where delta_b = beta*_b - beta_r_full = XtX_inv @ (sum_h v_h S_r_h)
    M_g = np.einsum("ij,ik->ijk", Xw, Xw)
    Mg_sum = np.zeros((G, k, k), dtype=float)
    np.add.at(Mg_sum, c_idx, M_g)
    dfc = (G / max(G - 1, 1)) * ((n - 1) / max(n - k, 1))

    rng = np.random.default_rng(seed)
    t_boots = np.empty(B, dtype=float)
    b_boots = np.empty(B, dtype=float)
    for b in range(B):
        v = rng.choice(WEBB6, size=G, replace=True)
        delta_b = XtX_inv @ (v @ S_r_g)
        b_star = float(delta_b[treat_idx])
        Sg_star = v[:, None] * S_r_g - np.einsum("gij,j->gi", Mg_sum, delta_b)
        meat_s = Sg_star.T @ Sg_star
        V_s = dfc * (XtX_inv @ meat_s @ XtX_inv)
        se_s = float(np.sqrt(max(V_s[treat_idx, treat_idx], 1e-18)))
        t_boots[b] = b_star / se_s
        b_boots[b] = b_star

    p_wcb = float((np.sum(np.abs(t_boots) >= abs(t_obs)) + 1.0) / (B + 1.0))
    # Symmetric percentile-t CI centered at b_obs
    t_crit = float(np.quantile(np.abs(t_boots), 0.95))
    return {
        "beta": b_obs,
        "se_cr": se_obs,
        "t_obs": t_obs,
        "p_asymp": p_asymp,
        "p_wcb": p_wcb,
        "ci_wcb_lo": b_obs - t_crit * se_obs,
        "ci_wcb_hi": b_obs + t_crit * se_obs,
        "n_clusters": G,
    }


def cinelli_hazlett_and_oster(beta_short, r2_short, beta_long, r2_long, se_long, df_resid, sd_y=None):
    """
    Exact unobserved confounding diagnostics:
      - Cinelli & Hazlett (2020, JRSS-B): partial R^2_{Y~D|X}, RV_{q=1}, RV_{q=1, alpha=0.05}
      - Oster (2019, JBES): proportional selection delta* for R_max = min(1.0, 1.3 * r2_long)
      - VanderWeele & Ding (2017): E-value via d -> RR = exp(0.91 * |d|)
    """
    t_val = abs(beta_long / max(se_long, 1e-12))
    r2_yd_x = (t_val ** 2) / (t_val ** 2 + df_resid)
    f2 = r2_yd_x / max(1.0 - r2_yd_x, 1e-12)
    f = np.sqrt(f2)
    rv_q1 = 0.5 * (np.sqrt(f2 ** 2 + 4.0 * f2) - f2)

    # RV for bringing estimate to insignificance (alpha = 0.05)
    t_crit = float(stats.t.ppf(0.975, df=max(df_resid, 1)))
    f_crit = t_crit / np.sqrt(max(df_resid, 1))
    f_adj = max(f - f_crit, 0.0)
    f2_adj = f_adj ** 2
    rv_q1_a05 = 0.5 * (np.sqrt(f2_adj ** 2 + 4.0 * f2_adj) - f2_adj) if f_adj > 0 else 0.0

    # Oster (2019) approximate closed-form delta* for beta* = 0 at R_max = min(1, 1.3 * r2_long)
    # delta* = [beta_long * (r2_long - r2_short)] / [(beta_short - beta_long) * (R_max - r2_long)]
    r_max = min(1.0, 1.3 * r2_long)
    denom = (beta_short - beta_long) * max(r_max - r2_long, 1e-9)
    if abs(denom) < 1e-12:
        oster_delta = np.nan
    else:
        oster_delta = float((beta_long * max(r2_long - r2_short, 0.0)) / denom)

    # E-value for standardized mean difference d = beta_long / sd_y
    e_val = np.nan
    e_val_ci = np.nan
    if sd_y is not None and sd_y > 0:
        d = abs(beta_long) / sd_y
        rr = np.exp(0.91 * d)
        e_val = float(rr + np.sqrt(rr * max(rr - 1.0, 0.0)))
        d_lo = max((abs(beta_long) - 1.96 * se_long) / sd_y, 0.0)
        rr_lo = np.exp(0.91 * d_lo)
        e_val_ci = float(rr_lo + np.sqrt(rr_lo * max(rr_lo - 1.0, 0.0))) if d_lo > 0 else 1.0

    return {
        "r2_yd_x_pct": float(r2_yd_x * 100.0),
        "rv_q1_pct": float(rv_q1 * 100.0),
        "rv_q1_a05_pct": float(rv_q1_a05 * 100.0),
        "r2_short": float(r2_short),
        "r2_long": float(r2_long),
        "r_max_13": float(r_max),
        "oster_delta": oster_delta,
        "e_value": e_val,
        "e_value_ci": e_val_ci,
    }


def cross_fitted_dml_aipw(X_df, D, Y, sample_weight=None, clusters=None, n_splits=5, seed=42):
    """
    5-Fold Cross-Fitted Double/Debiased Machine Learning (Chernozhukov et al. 2018)
    AIPW estimator using HistGradientBoosting (nonlinear tree ensembles) for both
    propensity score e(X) and conditional outcome surfaces mu_0(X), mu_1(X).
    """
    X = np.asarray(X_df, dtype=float)
    D = np.asarray(D, dtype=int)
    Y = np.asarray(Y, dtype=float)
    n = len(Y)
    w = np.ones(n, dtype=float) if sample_weight is None else np.asarray(sample_weight, dtype=float)
    w = w / w.mean()

    e_hat = np.zeros(n, dtype=float)
    m1_hat = np.zeros(n, dtype=float)
    m0_hat = np.zeros(n, dtype=float)

    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    for tr, te in skf.split(X, D):
        clf = HistGradientBoostingClassifier(max_iter=120, max_depth=5, learning_rate=0.06, random_state=seed)
        clf.fit(X[tr], D[tr], sample_weight=w[tr])
        e_hat[te] = np.clip(clf.predict_proba(X[te])[:, 1], 0.02, 0.98)

        reg1 = HistGradientBoostingRegressor(max_iter=120, max_depth=5, learning_rate=0.06, random_state=seed)
        idx1 = tr[D[tr] == 1]
        reg1.fit(X[idx1], Y[idx1], sample_weight=w[idx1])
        m1_hat[te] = reg1.predict(X[te])

        reg0 = HistGradientBoostingRegressor(max_iter=120, max_depth=5, learning_rate=0.06, random_state=seed)
        idx0 = tr[D[tr] == 0]
        reg0.fit(X[idx0], Y[idx0], sample_weight=w[idx0])
        m0_hat[te] = reg0.predict(X[te])

    # Doubly-robust orthogonal AIPW score
    psi = (m1_hat - m0_hat) + D * (Y - m1_hat) / e_hat - (1 - D) * (Y - m0_hat) / (1.0 - e_hat)
    ate = float(np.average(psi, weights=w))
    centered = w * (psi - ate)

    if clusters is not None:
        uniq_c, c_idx = np.unique(clusters, return_inverse=True)
        G = len(uniq_c)
        Sg = np.zeros(G, dtype=float)
        np.add.at(Sg, c_idx, centered)
        se = float(np.sqrt((G / max(G - 1, 1)) * np.sum(Sg ** 2)) / np.sum(w))
        p_val = float(2.0 * stats.t.sf(abs(ate / se), df=max(G - 1, 1)))
    else:
        se = float(np.sqrt(np.sum(centered ** 2)) / np.sum(w))
        p_val = float(2.0 * stats.norm.sf(abs(ate / se)))

    return {
        "dml_ate": ate,
        "dml_se": se,
        "dml_ci_lo": ate - 1.96 * se,
        "dml_ci_hi": ate + 1.96 * se,
        "dml_p": p_val,
    }


def multilevel_icc_mor(y, clusters, binary=False):
    """
    One-way random-effects ANOVA variance decomposition (Searle/Snijders-Bosker)
    returning cluster-level variance tau^2, within-cluster variance sigma^2,
    Intraclass Correlation Coefficient (ICC), and for binary outcomes Median Odds Ratio (MOR).
    """
    y = np.asarray(y, dtype=float)
    df_tmp = pd.DataFrame({"y": y, "c": clusters}).dropna()
    grp = df_tmp.groupby("c")["y"]
    ni = grp.size().values.astype(float)
    mi = grp.mean().values.astype(float)
    G = len(ni)
    N = float(ni.sum())
    grand = float(df_tmp["y"].mean())
    msb = float(np.sum(ni * (mi - grand) ** 2) / max(G - 1, 1))
    ssw = float(np.sum((df_tmp["y"].values - df_tmp.groupby("c")["y"].transform("mean").values) ** 2))
    msw = ssw / max(N - G, 1)
    n0 = (N - np.sum(ni ** 2) / N) / max(G - 1, 1)
    tau2 = max((msb - msw) / max(n0, 1e-9), 0.0)
    icc = float(tau2 / (tau2 + msw)) if (tau2 + msw) > 0 else 0.0
    mor = np.nan
    if binary:
        # Logistic latent-variable approximation: var_within = pi^2 / 3; convert prob-scale tau2 to log-odds scale via delta method
        pbar = np.clip(grand, 0.01, 0.99)
        tau2_logit = tau2 / ((pbar * (1.0 - pbar)) ** 2)
        icc_logit = float(tau2_logit / (tau2_logit + (np.pi ** 2) / 3.0))
        mor = float(np.exp(np.sqrt(2.0 * tau2_logit) * 0.67448975))
        return {"n": int(N), "n_clusters": G, "tau2_linear": tau2, "icc_linear": icc, "icc_logit": icc_logit, "mor": mor}
    return {"n": int(N), "n_clusters": G, "tau2": tau2, "sigma2": msw, "icc": icc}
