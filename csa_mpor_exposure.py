"""CSA / margin-period-of-risk impact on 5y pay-fixed IRS exposure (Vasicek, simplified).
Run: python3 csa_mpor_exposure.py   (reads DGS3MO.csv, writes results_*.csv, PNGs, results.json)
"""
import os, json, urllib.request
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
os.chdir(HERE)
NPATH, SEED = 5000, 42
DPY = 252                      # business days per year
DT = 1 / DPY
TENOR = 5
NSTEP = TENOR * DPY            # 1260
PAY_EVERY = 63                 # quarterly payments (~63 business days)
PAY_STEPS = np.arange(PAY_EVERY, NSTEP + 1, PAY_EVERY)   # 20 payments
TAU = PAY_EVERY / DPY
NOTIONAL = 100e6
HAZARD, LGD = 0.02, 0.60       # flat hazard 2%/yr, LGD 60% (~120bp CDS spread)

# ---------- data + calibration ----------
if not os.path.exists("DGS3MO.csv"):
    urllib.request.urlretrieve("https://fred.stlouisfed.org/graph/fredgraph.csv?id=DGS3MO", "DGS3MO.csv")
df = pd.read_csv("DGS3MO.csv")
df.columns = ["date", "r"]
df["r"] = pd.to_numeric(df["r"], errors="coerce") / 100
df = df.dropna(); df["date"] = pd.to_datetime(df["date"])
hist = df[df.date >= df.date.max() - pd.DateOffset(years=5)].reset_index(drop=True)
x, y = hist.r.values[:-1], hist.r.values[1:]
slope, icpt = np.polyfit(x, y, 1)                # AR(1) at daily step
resid = y - (icpt + slope * x)
A_KAPPA = -np.log(slope) / DT                    # mean reversion speed
B_THETA = icpt / (1 - slope)                     # long-run level
SIGMA0 = resid.std(ddof=2) * np.sqrt(-2 * np.log(slope) / (DT * (1 - slope**2)))
R0 = hist.r.values[-1]
print(f"Calibration (last 5y DGS3MO, n={len(hist)}): kappa={A_KAPPA:.3f} theta={B_THETA:.4f} sigma={SIGMA0:.4f} r0={R0:.4f}")

# ---------- Vasicek ----------
def bond(r, tau, k, th, s):
    """Zero-coupon bond price P(t,t+tau) given short rate r (arrays broadcast)."""
    B = (1 - np.exp(-k * tau)) / k
    lnA = (th - s**2 / (2 * k**2)) * (B - tau) - s**2 * B**2 / (4 * k)
    return np.exp(lnA - B * r)

def simulate(sigma, seed=SEED, npath=NPATH):
    rng = np.random.default_rng(seed)
    k, th = A_KAPPA, B_THETA
    e = np.exp(-k * DT)
    sd = sigma * np.sqrt((1 - e**2) / (2 * k))
    z = rng.standard_normal((npath, NSTEP))
    z = np.concatenate([z, -z], axis=0) if False else z
    r = np.empty((npath, NSTEP + 1)); r[:, 0] = R0
    for i in range(NSTEP):                      # exact transition
        r[:, i + 1] = th + (r[:, i] - th) * e + sd * z[:, i]
    return r

def par_rate(sigma):
    P = bond(R0, PAY_STEPS * DT, A_KAPPA, B_THETA, sigma)
    return (1 - P[-1]) / (TAU * P.sum())

def swap_values(r, sigma, K):
    """Returns (V, S). V(t): pay-fixed swap value in $ (after any payment on date t), exact for Vasicek:
    V = N*[ P(t,T_j)/P(T_{j-1},T_j) - P(t,T_N) - K*tau*sum_{i>=j} P(t,T_i) ], T_j = next payment date,
    T_{j-1} = last reset (the floating coupon is set at the reset from the simulated rate).
    S(t): cumulative net cash settled to us (float received - fixed paid) up to t, used to adjust for
    cash flows paid inside the margin period."""
    n, m = r.shape
    V = np.zeros((n, m)); S = np.zeros((n, m))
    resets = np.concatenate([[0], PAY_STEPS[:-1]])
    Pfix = {}
    cum = np.zeros(n)
    for j, (t0, t1) in enumerate(zip(resets, PAY_STEPS)):
        # bond P(T_{j-1},T_j) realised at reset
        Pr = bond(r[:, t0], TAU, A_KAPPA, B_THETA, sigma)
        Pfix[j] = Pr
    for i in range(m - 1):
        j = int(np.searchsorted(PAY_STEPS, i, side="right"))   # index of next payment strictly after i
        rem = PAY_STEPS[j:]
        taus = (rem - i) * DT
        P = bond(r[:, i][:, None], taus[None, :], A_KAPPA, B_THETA, sigma)
        V[:, i] = NOTIONAL * (P[:, 0] / Pfix[j] - P[:, -1] - K * TAU * P.sum(axis=1))
    for j, t1 in enumerate(PAY_STEPS):                         # net settlement at T_j = N*(1/P(T_{j-1},T_j) - 1 - K*tau)
        cum = cum + NOTIONAL * (1 / Pfix[j] - 1 - K * TAU)
        S[:, t1:] = cum[:, None]
    return V, S

def disc_factors(r):
    integ = np.concatenate([np.zeros((r.shape[0], 1)), np.cumsum(0.5 * (r[:, 1:] + r[:, :-1]) * DT, axis=1)], axis=1)
    return np.exp(-integ)

# ---------- collateral ----------
CASHFLOW_ADJ = False   # spec rule E=max(V(t)-C(t-MPOR),0); True adds back cash settled in the MPOR (tested, not used: inflates uncollateralised-like cases)
def collateral_state(V, thr, mta):
    """Collateral balance after the margin call at each date s, based on V(s). Two-way CSA, symmetric threshold.
    Target = V-thr if V>thr; V+thr if V<-thr; else 0. Transfer only if |target-C_prev| >= MTA."""
    C = np.zeros_like(V)
    prev = np.zeros(V.shape[0])
    for i in range(V.shape[1]):
        v = V[:, i]
        tgt = np.where(v > thr, v - thr, np.where(v < -thr, v + thr, 0.0))
        move = np.abs(tgt - prev) >= max(mta, 1e-9) if mta > 0 else np.ones_like(prev, bool)
        prev = np.where(move, tgt, prev)
        C[:, i] = prev
    return C

def exposure(V, S, thr, mta, mpor):
    """E(t) = max(V(t) - C(t - MPOR), 0): collateral held at t reflects the last call at t-MPOR."""
    C = collateral_state(V, thr, mta)
    Clag = np.zeros_like(C); Slag = np.zeros_like(S)
    if mpor == 0:
        Clag, Slag = C, S
    else:
        Clag[:, mpor:] = C[:, :-mpor]           # first MPOR days: no collateral yet (trade starts at par, V0=0)
        Slag[:, mpor:] = S[:, :-mpor]
    if CASHFLOW_ADJ:
        return np.maximum(V + (S - Slag) - Clag, 0.0)
    return np.maximum(V - Clag, 0.0)

def stats(E, D):
    ee = E.mean(axis=0)
    pfe95, pfe99 = np.percentile(E, 95, axis=0), np.percentile(E, 99, axis=0)
    t = np.arange(E.shape[1]) * DT
    dee = (E * D).mean(axis=0)
    surv = np.exp(-HAZARD * t)
    dpd = surv[:-1] - surv[1:]                  # default prob in (t_{i-1}, t_i]
    cva = LGD * np.sum(0.5 * (dee[:-1] + dee[1:]) * dpd)
    return dict(peak_EE=ee.max(), peak_PFE95=pfe95.max(), peak_PFE99=pfe99.max(), CVA=cva,
                ee=ee, pfe95=pfe95, pfe99=pfe99)

def flat(s): return {k: v for k, v in s.items() if not isinstance(v, np.ndarray)}

# ---------- main ----------
r = simulate(SIGMA0)
K = par_rate(SIGMA0)
V, S = swap_values(r, SIGMA0, K)
D = disc_factors(r)
print(f"Par fixed rate K={K:.4%}; |V0|={abs(V[:,0].mean()):.2f}")

unc = stats(np.maximum(V, 0), D)
rows = [dict(config="Uncollateralized", mpor=None, threshold=None, mta=None, **flat(unc))]
prof = {"unc": unc}
MPORS, THRS, MTAS = [5, 10, 20], [0, 0.5e6, 1e6, 5e6, 20e6], [0, 5e5]
for m in MPORS:
    for th in THRS:
        for mt in MTAS:
            s = stats(exposure(V, S, th, mt, m), D)
            prof[(m, th, mt)] = s
            rows.append(dict(config=f"MPOR{m}d_Thr{th/1e6:g}M_MTA{mt/1e3:g}k", mpor=m, threshold=th, mta=mt, **flat(s)))
res = pd.DataFrame(rows)
for c in ["peak_EE", "peak_PFE95", "peak_PFE99", "CVA"]:
    res[f"{c}_red_%"] = 100 * (1 - res[c] / unc[c])
res.to_csv("results_configs.csv", index=False)

# sensitivity: MPOR sweep, thr 0 and 5M, MTA 0
sens_m = []
for m in [0, 1, 2, 5, 10, 20, 40]:
    for th in [0, 1e6]:
        s = stats(exposure(V, S, th, 0, m), D)
        sens_m.append(dict(mpor=m, threshold=th, **flat(s)))
pd.DataFrame(sens_m).to_csv("results_sens_mpor.csv", index=False)
# threshold sweep at MPOR 10
sens_t = []
for th in [0, 1e6, 5e6, 10e6, 20e6, 50e6, 100e6]:
    s = stats(exposure(V, S, th, 0, 10), D)
    sens_t.append(dict(threshold=th, **flat(s)))
pd.DataFrame(sens_t).to_csv("results_sens_threshold.csv", index=False)
# vol sensitivity (fresh sim each; par rate re-struck; same seed)
sens_v = []
for mult in [0.5, 1.0, 1.5, 2.0]:
    sg = SIGMA0 * mult
    rr = simulate(sg); Kv = par_rate(sg); Vv, Sv = swap_values(rr, sg, Kv); Dv = disc_factors(rr)
    u = stats(np.maximum(Vv, 0), Dv)
    c0 = stats(exposure(Vv, Sv, 0, 0, 10), Dv)
    c5 = stats(exposure(Vv, Sv, 1e6, 0, 10), Dv)
    sens_v.append(dict(vol_mult=mult, sigma=sg, unc_peakEE=u["peak_EE"], unc_CVA=u["CVA"],
                       thr0_peakEE=c0["peak_EE"], thr0_CVA=c0["CVA"], thr1M_peakEE=c5["peak_EE"], thr1M_CVA=c5["CVA"]))
pd.DataFrame(sens_v).to_csv("results_sens_vol.csv", index=False)

# robustness: add back cash settled inside the MPOR (thr 0, MTA 0)
CASHFLOW_ADJ = True
adj = []
for m in [1, 5, 10, 20]:
    adj.append(dict(mpor=m, **flat(stats(exposure(V, S, 0, 0, m), D))))
CASHFLOW_ADJ = False
pd.DataFrame(adj).to_csv("results_cashflow_adjusted.csv", index=False)
print(pd.DataFrame(adj).round(0).to_string(index=False))
# limit check: MPOR->0, thr 0, MTA 0
lim = stats(exposure(V, S, 0, 0, 0), D)
print("Limit check MPOR=0,thr=0,MTA=0: peak EE", lim["peak_EE"], "peak PFE99", lim["peak_PFE99"], "CVA", lim["CVA"])

json.dump(dict(kappa=A_KAPPA, theta=B_THETA, sigma=SIGMA0, r0=R0, par_rate=K, npath=NPATH, hist_start=str(hist.date.min().date()),
               hist_end=str(hist.date.max().date()), limit_check=flat(lim)), open("results.json", "w"), indent=1)

# ---------- charts ----------
t = np.arange(NSTEP + 1) * DT
C0, C1, C2, C3 = "#444444", "#1f77b4", "#d95f02", "#1b9e77"
fig, ax = plt.subplots(2, 2, figsize=(13, 8.5), sharex=True)
sets = [("Uncollateralized (= Thr \\$5M/\\$20M)", prof["unc"], C0, "-"), ("Thr \\$1M", prof[(10, 1e6, 0)], C2, "-"),
        ("Thr \\$0.5M", prof[(10, 0.5e6, 0)], C1, "-"), ("Thr \\$0", prof[(10, 0, 0)], C3, "-")]
for j, (key, name) in enumerate([("ee", "Expected Exposure (EE)"), ("pfe95", "95% PFE")]):
    a = ax[0, j]
    for lab, s, c, ls in sets: a.plot(t, s[key] / 1e6, c=c, ls=ls, label=lab)
    a.set_title(f"{name}: MPOR 10d, MTA \\$0, by threshold"); a.set_ylabel("\\$M"); a.legend(); a.grid(alpha=.3)
    a = ax[1, j]
    a.plot(t, prof["unc"][key] / 1e6, c=C0, label="Uncollateralized")
    for m, c in zip([5, 10, 20], [C3, C1, C2]): a.plot(t, prof[(m, 0, 0)][key] / 1e6, c=c, label=f"Thr \\$0, MPOR {m}d")
    a.set_title(f"{name}: threshold \\$0, MTA \\$0, by MPOR"); a.set_xlabel("Years"); a.set_ylabel("\\$M"); a.legend(); a.grid(alpha=.3)
fig.suptitle("5y pay-fixed IRS (\\$100M, par): exposure under CSA settings (Vasicek, simplified)")
fig.tight_layout(); fig.savefig("chart_exposure_profiles.png", dpi=130); plt.close(fig)

sm, st, sv = pd.DataFrame(sens_m), pd.DataFrame(sens_t), pd.DataFrame(sens_v)
fig, ax = plt.subplots(1, 3, figsize=(15, 4.6))
for th, c in [(0, C3), (1e6, C1)]:
    d = sm[sm.threshold == th]; ax[0].plot(d.mpor, d.peak_PFE99 / 1e6, "o-", c=c, label=f"Peak PFE99, thr \\${th/1e6:g}M")
    ax[0].plot(d.mpor, d.peak_EE / 1e6, "s--", c=c, label=f"Peak EE, thr \\${th/1e6:g}M")
ax[0].set_xlabel("MPOR (business days)"); ax[0].set_ylabel("\\$M"); ax[0].set_title("Exposure vs MPOR (MTA \\$0)"); ax[0].legend(fontsize=8); ax[0].grid(alpha=.3)
ax[1].plot(st.threshold / 1e6, st.peak_EE / 1e6, "s--", c=C1, label="Peak EE"); ax[1].plot(st.threshold / 1e6, st.peak_PFE99 / 1e6, "o-", c=C2, label="Peak PFE99")
ax[1].axhline(unc["peak_PFE99"] / 1e6, c=C0, ls=":", label="Uncoll. PFE99"); ax[1].axhline(unc["peak_EE"] / 1e6, c=C0, ls="-.", label="Uncoll. EE")
ax[1].set_xlabel("Threshold (\\$M)"); ax[1].set_title("Exposure vs threshold (MPOR 10d, MTA \\$0)"); ax[1].legend(fontsize=8); ax[1].grid(alpha=.3)
ax[2].plot(sv.vol_mult, sv.unc_CVA / 1e3, "o-", c=C0, label="Uncollateralized"); ax[2].plot(sv.vol_mult, sv.thr1M_CVA / 1e3, "o-", c=C1, label="Thr \\$1M, MPOR 10d")
ax[2].plot(sv.vol_mult, sv.thr0_CVA / 1e3, "o-", c=C3, label="Thr \\$0, MPOR 10d"); ax[2].set_xlabel("Rate vol multiplier (x calibrated sigma)"); ax[2].set_ylabel("CVA (\\$k)")
ax[2].set_title("CVA vs rate volatility"); ax[2].legend(fontsize=8); ax[2].grid(alpha=.3)
fig.tight_layout(); fig.savefig("chart_sensitivities.png", dpi=130); plt.close(fig)

pd.set_option("display.width", 250, "display.max_columns", 30)
show = res[["config", "peak_EE", "peak_PFE95", "peak_PFE99", "CVA", "peak_EE_red_%", "peak_PFE99_red_%", "CVA_red_%"]].copy()
for c in ["peak_EE", "peak_PFE95", "peak_PFE99"]: show[c] = (show[c] / 1e6).round(3)
show["CVA"] = show["CVA"].round(0)
print(show.round(1).to_string(index=False))
print(pd.DataFrame(sens_m).drop(columns=["ee","pfe95","pfe99"], errors="ignore").round(1).to_string(index=False))
print(pd.DataFrame(sens_t).round(1).to_string(index=False))
print(sv.round(1).to_string(index=False))
