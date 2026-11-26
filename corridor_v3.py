"""
corridor_v3.py - reproduces every table and figure of the IEOM Bangladesh 2026 paper.

Builds on corridor_analysis.py (shared set-up) and game_twin.py (belief, simulation, payoffs, game):
  * buyer's lost margin uses the contribution margin net of VAT and variable selling costs;
    the late discount is paid only on delivered units                        -> game_twin.payoffs
  * belief = probability the Red Sea is closed when the order's cargo reaches it (tau weeks after
    shipment, plus the order lead time L for shippers); an H-week average is kept as a sensitivity
  * policies are scored on cash chain payoffs: the carrier's safety term only drives the carrier's
    decision; the perfect-information bound S5N uses the same private objective as the model
  * unguided learning = exponential (logit) replicator dynamics with a floor of 0.1%
  * robustness without re-calibration: theta fixed x prior x tau grid, exogenous threat onset,
    action lag, order lead times, margin variants, synthetic reopening
  * simulation precision from paired replications with common random numbers
  * causal Red Sea baseline check, Monte Carlo analysis and partial rank correlations

Run:  python corridor_v3.py [--quick | --skip-mc | --reuse-mc | --figs]   writes ./outputs/paper_outputs_v7/
"""
import argparse
import json
from itertools import product
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.special import expit
from matplotlib.colors import LinearSegmentedColormap, ListedColormap
from matplotlib.patches import Patch

import corridor_analysis as v1
import game_twin as gt

HERE = Path(__file__).resolve().parent
OUT = HERE / "outputs" / "paper_outputs_v7"
LEAD = 11            # base order lead time, weeks; Bangladeshi suppliers averaged 86-93 days in 2011-2016 (Anner 2020)
PROFILES = gt.PROFILES
INK, INK2 = v1.INK, v1.INK2
POLICIES = [("S4_TwinGame", "S4 Twin, private best response", "#2a78d6"),
            ("S4C_Coordinated", "S4C Twin, coordinated + rebate", "#0d3a6e"),
            ("S5C_PerfectInfoChain", "S5 Perfect information, chain bound", "#6250d6"),
            ("S5N_PerfectInfoPrivate", "S5N Perfect information, private", "#a99ff0"),
            ("S3_Learning", "S3 Learning without guidance", "#1baf7a"),
            ("S2_TwinRule", "S2 Twin + simple rule", "#eda100"),
            ("S1_AlwaysBuffer", "S1 Always buffer", "#e87ba4"),
            ("S0_StatusQuo", "S0 Status quo (no shipper response)", "#eb6834")]
PNAME = {k: n for k, n, _ in POLICIES}
PCOL = {k: c for k, _, c in POLICIES}
LABEL = {"T_tol": "Buyer tolerance $T$", "dT_cape": r"Cape extra days $\delta_{cape}$", "e_early": r"Early-order markdown $e_{early}$",
         "L_season": "Season length $L_s$", "m_retail": "Retail/FOB multiple $m$", "k_buf": "Buffer length $k$",
         "p_cancel": r"Cancellation risk $p_{can}$", "q_feu": "Load per FEU $w$", "omega": r"Variable selling cost $\omega$",
         "speed": "Learning speed", "h": "Holding cost", "d_late": "Late discount d", "s_detour": "Detour surcharge s",
         "r_salv": "Recovered value r", "vat": "VAT", "f_pre": "Base freight f", "c_cape": "Cape cost",
         "c_suez": "Suez cost", "p_attack": "Attack probability", "p_severe": "Severe share", "H": "Belief lag tau",
         "v_kg": "FOB value per kg", "a_peak": "Air rate (disrupted)", "a_norm": "Air rate (normal)",
         "T_air": "Air transit", "e_fee": "Standby fee", "H_hull": "Hull value", "n_feu": "FEU per voyage",
         "lead": "Order lead time $L$"}
NOTES = []


def note(fid, title, text):
    NOTES.append(f"## {fid}. {title}\n\n{' '.join(text.split())}\n")


def save(fig, name):
    OUT.mkdir(exist_ok=True)
    fig.savefig(OUT / f"{name}.png", bbox_inches="tight", facecolor="white", dpi=300)
    plt.close(fig)


def mu_of(P):
    return P["m_retail"] * (1 - P.get("omega", 0)) / (1 + P.get("vat", 0)) - 1


# ------------------------------------------------------------------ revised pipeline
class Corridor(v1.Corridor):
    SIM_KEYS = v1.Corridor.SIM_KEYS

    def run(self, P=None, theta=None, tau=4, H_avg=None, prior_reopen=(1, 1), prior_close=(1, 52), kappa=2.0,
            floor=0.001, lag=1, belief_series=None, rate="mid", reps=None, out=None, detail=False,
            sigma_mode="undominated", coord="share", lead=LEAD, reset_on_reopen=True, P_dec=None, forecast="observed"):
        P = self.P0 if P is None else P
        out = self.outcomes(P, reps, rate) if out is None else out
        cube = lambda th: gt.payoff_cube(out, P, th, rate)
        z_b = self.closed if belief_series is None else np.asarray(belief_series)
        bk = dict(prior_close=prior_close, prior_reopen=prior_reopen, chain_open=True, reset_on_reopen=reset_on_reopen)
        # the carrier routes a ship about tau weeks after a container leaves the factory: its belief (and the
        # calibration of theta) looks tau weeks ahead. A shipper's order placed now ships `lead` weeks later, so the
        # shippers' belief looks tau + lead weeks ahead, and the advice acts on shipments 1 + lead weeks later.
        if H_avg is None:
            p_c = gt.beliefs(z_b, H=tau, point=True, **bk)
            p = gt.beliefs(z_b, H=tau + lead, point=True, **bk)
        else:
            p_c = gt.beliefs(z_b, H=H_avg, **bk)
            p = np.mean([gt.beliefs(z_b, H=h, point=True, **bk) for h in range(lead + 1, lead + H_avg + 1)], axis=0)
        p52 = gt.beliefs(z_b, H=52, **bk)
        lag = lag + lead
        on_b = int(np.argmax(z_b == 1))
        p_on = float(p_c[on_b])
        theta_raw = np.nan
        if theta is None:
            theta_raw = gt.calibrate_theta(cube, p_on)
            theta = float(np.ceil(theta_raw * 1.02))
        U, Uc = cube(theta), cube(1.0)               # true payoffs; expected cash payoffs (hull loss at expected value)
        # the advice can be computed from other parameters than those that score it: P_dec is what
        # the model believes; the outcomes, learners and bounds always use the true P
        if P_dec is None:
            Ud, Ucd = U, Uc
        else:
            out_d = self.outcomes(P_dec, reps, rate)
            cube_d = lambda th: gt.payoff_cube(out_d, P_dec, th, rate)
            th_d = float(np.ceil(gt.calibrate_theta(cube_d, p_on) * 1.02))
            Ud, Ucd = cube_d(th_d), cube_d(1.0)
        p_star = v1.switch_belief(U)
        if sigma_mode == "undominated":         # payoff range over profiles without the dominated standby air
            sigma = np.array([np.ptp(U[:, :, 0, :, i]) for i in range(3)]) / 4
        else:
            sigma = np.array([np.ptp(U[..., i]) for i in range(3)]) / 4
        n, obs = self.n, self.obs
        recs, priv, rebate, learn = [], [], [], []
        xE, xB = floor, floor
        logit = lambda x: np.log(x / (1 - x))
        for w in range(n):
            eqs = gt.solve(gt.expected(Ud, p[w]))
            rec = eqs[0] if eqs else (0, 0, 0)
            # forecast diversion share for the order's shipments: the share observed this week (zero in open weeks;
            # see Section 3.4). forecast="belief" uses instead, before carriers have reacted, the game's
            # predicted carrier move (1 above p*, else 0)
            xh = float(obs[w]) if (forecast == "observed" or self.closed[w] == 1) else float(rec[0])
            # S4C: the shipper profile that maximises the chain's expected cash payoff, paired with the rebate below
            Gpc = gt.expected(Ucd, p[w])
            Gc_ = Gpc[rec[0]] if coord == "predicted" else xh * Gpc[1] + (1 - xh) * Gpc[0]
            eb_c = max(product((0, 1), repeat=2), key=lambda k: Gc_[k].sum())
            rec = (rec[0], eb_c[0], eb_c[1])
            recs.append(rec)
            # S4: each shipper's private best response to the forecast share (routes are committed, so the share
            # applies in both Red Sea states)
            Gp = gt.expected(Ud, p[w])
            G = xh * Gp[1] + (1 - xh) * Gp[0]                                                     # [e, b, player]
            ne = [eb for eb in product((0, 1), repeat=2)
                  if G[eb][1] >= G[(1 - eb[0], eb[1])][1] - 1e-9 and G[eb][2] >= G[(eb[0], 1 - eb[1])][2] - 1e-9]
            priv.append(max(ne, key=lambda k: G[k].sum()) if ne else (0, 0))
            # rebate that makes the S4C buffer advice worth following for the buyer at x_hat
            gB = G[(0, 1)][2] - G[(0, 0)][2]
            rebate.append(max(0.0, -gB) if rec[2] == 1 else 0.0)
            g = gt.gains(Uc[self.closed[w]], np.array([obs[w], xE, xB]))
            xE = float(np.clip(expit(logit(xE) + kappa * g[1] / sigma[1]), floor, 1 - floor))
            xB = float(np.clip(expit(logit(xB) + kappa * g[2] / sigma[2]), floor, 1 - floor))
            learn.append((xE, xB))
        recs, priv, learn = np.array(recs, float), np.array(priv, float), np.array(learn)
        rebate = np.concatenate([np.zeros(lag), np.array(rebate)[:-lag]])        # paid on the shipments it covers
        Uf = np.array([[Uc[rs][s] for s in PROFILES] for rs in (0, 1)])

        def realised(X):
            W = np.ones((n, len(PROFILES)))
            for j, s in enumerate(PROFILES):
                for i in range(3):
                    W[:, j] *= X[:, i] if s[i] else 1 - X[:, i]
            return np.einsum("wj,wjp->wp", W, Uf[self.closed])

        def lagged(a, first):
            a = np.asarray(a, float)
            return np.vstack([np.tile(first, (lag, 1)), a[:-lag]])

        cand = {eb: realised(np.column_stack([obs, np.full(n, eb[0]), np.full(n, eb[1])]))
                for eb in product((0, 1), repeat=2)}
        best_chain = np.array([max(cand, key=lambda eb: cand[eb][w].sum()) for w in range(n)], float)
        best_priv = []
        for w in range(n):                            # pure Nash between exporter and buyer, realised state
            nes = [eb for eb in cand if cand[eb][w][1] >= cand[(1 - eb[0], eb[1])][w][1] - 1e-9
                   and cand[eb][w][2] >= cand[(eb[0], 1 - eb[1])][w][2] - 1e-9]
            best_priv.append(max(nes, key=lambda eb: cand[eb][w].sum()) if nes else (0, 0))
        best_priv = np.array(best_priv, float)
        ship = {
            "S0_StatusQuo": np.zeros((n, 2)),
            "S1_AlwaysBuffer": np.tile([0.0, 1.0], (n, 1)),
            "S2_TwinRule": lagged(np.column_stack([np.zeros(n), (p52 > 0.5).astype(float)]), [0, 0]),
            # simple regime rule: buffer whenever the last published week was closed
            "S2R_RegimeRule": lagged(np.column_stack([np.zeros(n), self.closed.astype(float)]), [0, 0]),
            # informed rule: buffer while closed only if the mean Cape delay exceeds the buyer's tolerance
            "S2T_InformedRule": lagged(np.column_stack([np.zeros(n), self.closed.astype(float)
                                                         * float(np.mean(P["cape_extra"]) > P["tol"])]), [0, 0]),
            "S3_Learning": lagged(learn, [floor, floor]),
            "S4_TwinGame": lagged(priv, [0, 0]),
            "S4C_Coordinated": lagged(recs[:, 1:], [0, 0]),
            "S5N_PerfectInfoPrivate": best_priv,
            "S5C_PerfectInfoChain": best_chain,
        }
        shares = {k: np.column_stack([obs, v]) for k, v in ship.items()}
        weekly = {k: realised(X) for k, X in shares.items()}
        crisis = np.arange(self.onset, n)
        rows = []
        for win, idx in (("crisis", crisis), ("all", np.arange(n))):
            for k, v in weekly.items():
                rb = rebate[idx].mean() if k == "S4C_Coordinated" else 0.0
                rows.append(dict(window=win, policy=k, carrier=v[idx, 0].mean(), exporter=v[idx, 1].mean() - rb,
                                 buyer=v[idx, 2].mean() + rb, total=v[idx].sum(1).mean(), rebate=rb))
        pol = pd.DataFrame(rows)
        tc = pol[pol.window == "crisis"].set_index("policy").total
        ta = pol[pol.window == "all"].set_index("policy").total
        bc = pol[pol.window == "crisis"].set_index("policy").buyer
        ec = pol[pol.window == "crisis"].set_index("policy").exporter
        gD = Uc[1][1, 0, 1][2] - Uc[1][1, 0, 0][2]
        gT = Uc[1][0, 0, 1][2] - Uc[1][0, 0, 0][2]
        xbar = -gT / (gD - gT) if gD > 0 else np.inf          # carrier share above which buffering pays the buyer
        sw = lambda k: (int(np.argmax(ship[k][self.onset:, 1] > 0.5)) if (ship[k][self.onset:, 1] > 0.5).any() else np.nan)
        switch, switch_c = sw("S4_TwinGame"), sw("S4C_Coordinated")      # weeks after onset until advice acts
        pre = np.arange(self.onset)
        false_alarm = {k: int((ship[k][pre, 1] > 0.5).sum()) for k in ("S4_TwinGame", "S4C_Coordinated")}
        vc = lambda t: (t["S4_TwinGame"] - t["S0_StatusQuo"]) / (t["S5C_PerfectInfoChain"] - t["S0_StatusQuo"]) \
            if t["S5C_PerfectInfoChain"] - t["S0_StatusQuo"] > 1 else np.nan
        feasible = ["S0_StatusQuo", "S1_AlwaysBuffer", "S2_TwinRule", "S2R_RegimeRule", "S2T_InformedRule", "S3_Learning",
                    "S4_TwinGame", "S4C_Coordinated"]
        best = lambda t: "S4_TwinGame" if t["S4_TwinGame"] >= t[feasible].max() - 1 else t[feasible].idxmax()
        g = lambda t, a, b: t[a] - t[b]
        res = dict(theta=theta, theta_raw=theta_raw, p_onset=p_on, p_star=p_star, lead=lead, lag=lag, sigma=sigma, U=U, Uc=Uc, pol=pol,
                   switch_week=switch, switch_week_c=switch_c, false_alarm=false_alarm, mu=mu_of(P),
                   c_gain_vs_learning=g(tc, "S4C_Coordinated", "S3_Learning"),
                   c_gain_vs_statusquo=g(tc, "S4C_Coordinated", "S0_StatusQuo"),
                   c_gain_vs_learning_all=g(ta, "S4C_Coordinated", "S3_Learning"),
                   c_gain_vs_statusquo_all=g(ta, "S4C_Coordinated", "S0_StatusQuo"),
                   c_buyer_gain_vs_statusquo=bc["S4C_Coordinated"] - bc["S0_StatusQuo"],
                   c_gap_to_chain_bound=g(tc, "S5C_PerfectInfoChain", "S4C_Coordinated"),
                   c_gain_vs_regime_rule=g(tc, "S4C_Coordinated", "S2R_RegimeRule"),
                   c_gain_vs_regime_rule_all=g(ta, "S4C_Coordinated", "S2R_RegimeRule"),
                   c_gain_vs_informed_rule=g(tc, "S4C_Coordinated", "S2T_InformedRule"),
                   c_gain_vs_informed_rule_all=g(ta, "S4C_Coordinated", "S2T_InformedRule"),
                   informed_rule_vs_statusquo=g(tc, "S2T_InformedRule", "S0_StatusQuo"),
                   regime_rule_buyer_vs_statusquo=bc["S2R_RegimeRule"] - bc["S0_StatusQuo"],
                   c_gain_vs_private=g(tc, "S4C_Coordinated", "S4_TwinGame"),
                   c_gain_vs_private_all=g(ta, "S4C_Coordinated", "S4_TwinGame"),
                   c_gain_vs_alwaysbuffer=g(tc, "S4C_Coordinated", "S1_AlwaysBuffer"),
                   c_gain_vs_alwaysbuffer_all=g(ta, "S4C_Coordinated", "S1_AlwaysBuffer"),
                   regime_rule_vs_learning=g(tc, "S2R_RegimeRule", "S3_Learning"),
                   private_bound_vs_learning=g(tc, "S5N_PerfectInfoPrivate", "S3_Learning"),
                   best_c_crisis=tc[feasible].idxmax(), best_c_all=ta[feasible].idxmax(),
                   rebate_crisis=float(rebate[crisis].mean()), rebate_all=float(rebate.mean()),
                   rebate_weeks=int((rebate[crisis] > 0).sum()),
                   gain_vs_statusquo=tc["S4_TwinGame"] - tc["S0_StatusQuo"],
                   buyer_gain_vs_statusquo=bc["S4_TwinGame"] - bc["S0_StatusQuo"],
                   exporter_gain_vs_statusquo=ec["S4_TwinGame"] - ec["S0_StatusQuo"],
                   buyer_gain_vs_private=bc["S4_TwinGame"] - bc["S5N_PerfectInfoPrivate"],
                   weeks_below_buyer_threshold=int((self.obs[crisis] < xbar).sum()),
                   buyer_threshold=xbar,
                   gain_vs_learning=tc["S4_TwinGame"] - tc["S3_Learning"],
                   gain_vs_rule=tc["S4_TwinGame"] - tc["S2_TwinRule"],
                   gap_to_private_bound=tc["S5N_PerfectInfoPrivate"] - tc["S4_TwinGame"],
                   gap_to_chain_bound=tc["S5C_PerfectInfoChain"] - tc["S4_TwinGame"],
                   gain_vs_statusquo_all=ta["S4_TwinGame"] - ta["S0_StatusQuo"],
                   gain_vs_learning_all=ta["S4_TwinGame"] - ta["S3_Learning"],
                   gain_vs_alwaysbuffer_all=ta["S4_TwinGame"] - ta["S1_AlwaysBuffer"],
                   value_captured=vc(tc), value_captured_all=vc(ta), best_all=best(ta), best_crisis=best(tc))
        if detail:
            res.update(p=p, p_c=p_c, p52=p52, recs=recs, priv=priv, rebate=rebate, learn=learn, weekly=weekly, shares=shares, out=out)
        return res


# ------------------------------------------------------------------ closed forms
def buyer_terms(out, P):
    """Buyer's buffer gain split into terms for each carrier route (closed state), and the margin threshold."""
    rows = {}
    V, L = P["V"], P["L_season"]
    for c in (0, 1):
        sel = lambda b: out[(out.RedSeaClosed == 1) & (out.CarrierDivert == c) & (out.ExporterResilient == 0)
                            & (out.BuyerBuffer == b)].iloc[0]
        o0, o1 = sel(0), sel(1)
        Dd = lambda o: o.LateBeyondTol - P["p_cancel"] * o.BeyondTolOver15
        dD = Dd(o0) - Dd(o1)
        cost = (P["e_early"] * V * P["buf"] / 7 + P["h"] * V * (o1.EarlyDays - o0.EarlyDays) / 365
                - (1 - P["p_cancel"]) * P["d_late"] * V * (o1.LateDiscShare - o0.LateDiscShare))
        rows[c] = dict(days_avoided=dD, margin_gain=mu_of(P) * V / L * dD, cost=cost,
                       gain=mu_of(P) * V / L * dD - cost, mu_star=cost * L / (V * dD) if dD > 1e-6 else np.inf)
    return rows


def air_breakeven(out, P):
    o = out[(out.RedSeaClosed == 1) & (out.CarrierDivert == 1) & (out.ExporterResilient == 0) & (out.BuyerBuffer == 0)].iloc[0]
    pc = P["p_cancel"]
    pen = o.LateDiscShare * ((1 - pc) * P["d_late"] + pc * (1 - P["r_salv"])) * P["V"]
    return pen, pen / P["q_feu"], (pen - P["e_fee"] * P["V"]) / P["q_feu"]


# ------------------------------------------------------------------ figures used in the paper
def fig_framework(C, R):
    """Figure 1: five layers left to right above the physical corridor (sized to be legible at print width)."""
    from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
    fig = plt.figure(figsize=(6.4, 2.3))
    ax = fig.add_axes([0.01, 0.01, 0.98, 0.98])
    ax.set_xlim(-0.5, 101); ax.set_ylim(0, 42); ax.axis("off")
    layers = [
        ("1. Data", "PortWatch AIS\nweekly feed:\nRed Sea regime,\ndiversion share,\nport stoppages", "#eef4fc"),
        ("2. Belief", "Beta updating:\n$p_t$ = P(closed\nwhen the order's\ncargo transits)", "#e6f5ef"),
        ("3. Simulation", "Discrete-event,\n2,868 FEU x 20,\n8 profiles x\n2 states: delay,\nair, attacks", "#fdf0e9"),
        ("4. Game", "Carrier, exporter\nand buyer payoffs;\niterated\ndominance:\n$p^*$, $\\bar{x}_B$, rebate", "#fbf3dd"),
        ("5. Decision", "Weekly advice:\nbuffer or not,\nrebate $r_t$;\nreplay\n2019-2026", "#f3f1fb"),
    ]
    w, gap, top, h = 17.6, 2.9, 41, 21.5
    for i, (t, d, col) in enumerate(layers):
        x = 0.5 + i * (w + gap)
        ax.add_patch(FancyBboxPatch((x, top - h), w, h, boxstyle="round,pad=0.25,rounding_size=1.2", fc=col, ec=INK2, lw=0.8))
        ax.text(x + 1.0, top - 1.6, t, fontsize=8.5, weight="bold", color=INK, va="top")
        ax.text(x + 1.0, top - 6.4, d, fontsize=7.4, color=INK2, va="top", linespacing=1.25)
        if i < len(layers) - 1:
            ax.add_patch(FancyArrowPatch((x + w + 0.3, top - h / 2), (x + w + gap - 0.3, top - h / 2), arrowstyle="-|>",
                                         mutation_scale=9, color=INK2, lw=1))
    ax.add_patch(FancyBboxPatch((0.5, 1.0), 99, 6.5, boxstyle="round,pad=0.25,rounding_size=1.2", fc="#f7f7f5", ec=INK2, lw=0.8))
    ax.text(50, 4.25, "Physical corridor:  factories  →  Chattogram  →  feeder and hub  →  Suez or Cape  →  EU buyers   (air: Dhaka → EU)",
            ha="center", va="center", fontsize=7.4, color=INK)
    ax.add_patch(FancyArrowPatch((9.3, 7.9), (9.3, top - h - 0.4), arrowstyle="-|>", mutation_scale=9, color="#2a78d6", lw=1.3))
    ax.text(10.6, 11.6, "AIS data, weekly", fontsize=7.4, color="#2a78d6", va="center")
    ax.add_patch(FancyArrowPatch((90.7, top - h - 0.4), (90.7, 7.9), arrowstyle="-|>", mutation_scale=9, color="#eb6834", lw=1.3))
    ax.text(89.4, 11.6, "advice, acted on by managers", fontsize=7.4, color="#eb6834", va="center", ha="right")
    save(fig, "fig01_framework")


def fig_portwatch(C, R):
    f = C.feed
    fig, axes = plt.subplots(2, 1, figsize=(7.6, 4.2), sharex=True, gridspec_kw=dict(height_ratios=[1.45, 1]))
    ax = axes[0]
    for col, lab, c, ls in (("bab_el_mandeb_ratio", "Bab el-Mandeb", "#a3171a", "-"), ("suez_ratio", "Suez Canal", "#2a78d6", "-"),
                            ("cape_ratio", "Cape of Good Hope", "#6250d6", "--")):
        ax.plot(f.week_ending, f[col], color=c, lw=1.2, ls=ls, label=lab)
    ax.axhline(1, color=INK2, lw=0.7, ls=":")
    ax.axhline(0.5, color="#a3171a", lw=0.6, ls=":")
    ax.axhline(0.75, color="#a3171a", lw=0.6, ls="--")
    for yv, txt in ((0.5, "close below 0.5"), (0.75, "reopen above 0.75")):
        ax.text(pd.Timestamp("2021-09-01"), yv, txt, fontsize=6.3, color="#a3171a", va="center",
                bbox=dict(boxstyle="square,pad=0.15", fc="white", ec="none"))
    on = f.week_ending.iloc[C.onset]
    for a in axes:
        a.axvspan(on, f.week_ending.iloc[-1], color="#a3171a", alpha=0.05, lw=0)
    ax.text(on + pd.Timedelta(days=30), 1.85, "Red Sea closed regime\n(from week ending 24 Dec 2023)", fontsize=7.5, color="#a3171a", va="top")
    ax.set_ylabel("Container-ship transits (ratio to\nJan 2019-Oct 2023 seasonal level)")
    ax.legend(frameon=False, loc="upper left", ncol=3, fontsize=7.5)
    ax.set_ylim(0, 4.1)
    ax = axes[1]
    sub = f.week_ending >= "2019-01-01"
    lo = np.minimum(f.diversion_share_bem, f.diversion_share_cape).clip(0, 1)
    hi = np.maximum(f.diversion_share_bem, f.diversion_share_cape).clip(0, 1)
    ax.fill_between(f.week_ending[sub], lo[sub], hi[sub], color="#eb6834", alpha=0.3, lw=0, label="Range of two proxies")
    ax.plot(f.week_ending, C.obs, color="#eb6834", lw=1.3, label="Midpoint used as observed carrier diversion")
    ax.set_ylabel("Diversion share")
    ax.set_ylim(0, 1)
    ax.legend(frameon=False, loc="upper left", fontsize=7.5)
    ax.xaxis.set_major_locator(mdates.YearLocator()); ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    fig.align_ylabels(axes)
    fig.tight_layout()
    save(fig, "fig02_portwatch")


def fig_maps(C, R):
    P, out = C.P0, R["out"]
    pp = np.linspace(0, 1, 121)
    ths = np.linspace(0, 400, 121)
    reg = np.zeros((len(ths), len(pp)))
    sysr = np.zeros_like(reg)
    for a, th in enumerate(ths):
        U = gt.payoff_cube(out, P, th, "mid")
        for b, p in enumerate(pp):
            G = gt.expected(U, p)
            eq = gt.solve(G)
            reg[a, b] = 1 if eq and eq[0][0] == 1 else 0
            sysr[a, b] = 1 if G[1, 0, 1].sum() > G[0, 0, 0].sum() else 0
    fig, axes = plt.subplots(1, 2, figsize=(6.6, 3.0))
    cm = ListedColormap(["#eef4fc", "#fdf0e9"])
    ax = axes[0]
    ax.pcolormesh(pp, ths, reg, cmap=cm, shading="nearest")
    ax.plot([v1.p_star_cf(P, t) for t in ths], ths, color=INK, lw=1.3, label="Closed form p*(θ)")
    bnd = [pp[np.argmax(sysr[i] > 0)] if sysr[i].any() else np.nan for i in range(len(ths))]
    ax.plot(bnd, ths, color="#6250d6", lw=1.3, ls="--", label="Chain-optimal switch")
    ax.plot(R["p_onset"], R["theta"], "o", ms=6, mfc="#e34948", mec="white", label=f"Calibrated θ = {R['theta']:.0f}")
    ax.text(0.015, 8, "Transit-Sea-\nNormal", fontsize=7, color="#2a78d6")
    ax.text(0.45, 330, "Divert-Sea-Buffer", fontsize=7.5, color="#eb6834")
    ax.set_xlabel("Belief p"); ax.set_ylabel("Carrier safety weight θ")
    ax.legend(frameon=False, fontsize=6.8, loc="center right"); ax.grid(False)
    ss = np.linspace(0, 1.6, 121)
    reg2 = np.zeros((len(ss), len(pp)))
    for a, s in enumerate(ss):
        PP = dict(P, s_detour=s)
        U = gt.payoff_cube(out, PP, R["theta"], "mid")
        for b, p in enumerate(pp):
            eq = gt.solve(gt.expected(U, p))
            reg2[a, b] = 1 if eq and eq[0][0] == 1 else 0
    ax = axes[1]
    ax.pcolormesh(pp, ss, reg2, cmap=cm, shading="nearest")
    ax.plot([v1.p_star_cf(dict(P, s_detour=s), R["theta"]) for s in ss], ss, color=INK, lw=1.3)
    tr = ax.get_yaxis_transform()
    ax.plot([-0.035, -0.015, -0.015, -0.035], [0.27, 0.27, 1.52, 1.52], color="#a3171a", lw=1.6, transform=tr, clip_on=False)
    ax.text(0.42, 1.5, "Observed surcharge range\n0.27-1.52 (bracket)", fontsize=6.6, color="#a3171a", va="top")
    ax.plot(R["p_star"], P["s_detour"], "o", ms=6, mfc="#e34948", mec="white")
    ax.set_xlabel("Belief p"); ax.set_ylabel("Detour surcharge s (share of base freight)")
    ax.text(0.012, 0.05, "Transit-Sea-\nNormal", fontsize=7, color="#2a78d6")
    ax.text(0.5, 1.05, "Divert-Sea-Buffer", fontsize=7.5, color="#eb6834")
    ax.grid(False)
    fig.tight_layout()
    save(fig, "fig03_equilibrium_maps")


def fig_weekly(C, R):
    d = R
    dates = C.dates
    sub = dates >= "2023-10-01"
    fig, ax = plt.subplots(figsize=(6.6, 3.2))
    act = d["shares"]["S4C_Coordinated"][:, 2]
    ax.fill_between(dates[sub], 0, 1.03, where=act[sub] > 0.5, color="#2a78d6", alpha=0.08, step="post", lw=0)
    ax.plot(dates[sub], d["p"][sub], color=INK2, lw=1.2, label="Model belief $p_t$ (closed when the order's cargo transits)")
    ax.axhline(R["p_star"], color=INK2, lw=0.7, ls="--")
    tr = ax.get_yaxis_transform()
    ax.text(1.01, R["p_star"], "$p^*$ (carrier)", fontsize=7, color=INK2, ha="left", va="center", transform=tr, clip_on=False)
    ax.axhline(R["buyer_threshold"], color="#eb6834", lw=0.8, ls=":")
    ax.text(1.01, R["buyer_threshold"], "$\\bar{x}_B$ (buyer)", fontsize=7, color="#eb6834", ha="left", va="center", transform=tr,
            clip_on=False)
    ax.plot(dates[sub], C.obs[sub], color="#eb6834", lw=1.4, label="Carriers: observed diversion share")
    ax.step(dates[sub], d["shares"]["S4_TwinGame"][sub, 2] * 0.97, where="post", color="#6250d6", lw=1.0,
            label="S4 private advice: buffer = 1")
    ax.plot(dates[sub], d["shares"]["S3_Learning"][sub, 2], color="#1baf7a", lw=1.6, label="S3 learning buyers buffering")
    ax.plot([], [], color="#2a78d6", alpha=0.25, lw=7, label="S4C coordinated buffer advice in force")
    ax.set_ylim(0, 1.03); ax.set_ylabel("Share or probability")
    ax.legend(frameon=False, fontsize=7, loc="upper center", ncol=3, bbox_to_anchor=(0.5, -0.1))
    ax.xaxis.set_major_locator(mdates.MonthLocator(bymonth=(1, 7))); ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
    fig.tight_layout()
    save(fig, "fig04_weekly_twin")


def fig_policies(C, R):
    pol = R["pol"]
    cr = pol[pol.window == "crisis"].set_index("policy")
    al = pol[pol.window == "all"].set_index("policy")
    order = [k for k, _, _ in POLICIES]
    fig, axes = plt.subplots(1, 2, figsize=(7.9, 3.6), gridspec_kw=dict(width_ratios=[1.3, 1]))
    ax = axes[0]
    y = np.arange(len(order))[::-1]
    v1_, v2_ = [cr.loc[k, "total"] for k in order], [al.loc[k, "total"] for k in order]
    ax.barh(y + 0.19, v1_, color=[PCOL[k] for k in order], height=0.36)
    ax.barh(y - 0.19, v2_, color=[PCOL[k] for k in order], height=0.36, alpha=0.45)
    for yy, a, b in zip(y, v1_, v2_):
        ax.text(a - 100, yy + 0.19, f"{a:,.0f}", va="center", ha="right", fontsize=6.5)
        ax.text(b - 100, yy - 0.19, f"{b:,.0f}", va="center", ha="right", fontsize=6.5, color=INK2)
    ax.set_yticks(y); ax.set_yticklabels([PNAME[k] for k in order], fontsize=7)
    ax.set_xlabel("Chain cash payoff, USD per container")
    ax.set_xlim(min(v1_) * 1.35, 0)
    ax.legend(handles=[Patch(color="#2a78d6", label="Crisis, Dec 2023-Nov 2026"),
                       Patch(color="#2a78d6", alpha=0.45, label="Full period, 2019-2026")],
              frameon=False, fontsize=7, loc="upper center", bbox_to_anchor=(0.4, -0.15), ncol=2)
    ax.grid(axis="y", visible=False)
    ax = axes[1]
    ax.set_title("Colours as in the left panel", fontsize=7.5, loc="left", color=INK2)
    w = 0.11
    for i, k in enumerate(order):
        ax.bar(np.arange(3) + (i - 3) * w, [cr.loc[k, p] for p in ("carrier", "exporter", "buyer")], width=w, color=PCOL[k])
    ax.axhline(0, color=INK2, lw=0.7)
    ax.set_xticks(range(3)); ax.set_xticklabels(["Carrier", "Exporter", "Buyer"])
    ax.set_ylabel("USD per container (crisis mean)")
    fig.tight_layout()
    save(fig, "fig05_policy_comparison")


def fig_condition(C, R, quick, reuse=False):
    if reuse:
        t1 = pd.read_csv(OUT / "tables" / "condition_map_tolerance.csv", index_col=0)
        t2 = pd.read_csv(OUT / "tables" / "condition_map_margin.csv", index_col=0)
        return plot_condition(t1.to_numpy(), t2.to_numpy(), t1.index.to_numpy(float), t2.index.to_numpy(float),
                              t1.columns.to_numpy(float), C.P0)
    tols = np.arange(5, 16.1, 1.0 if not quick else 2.0)
    mus = np.round(np.arange(0.6, 2.61, 0.1 if not quick else 0.2), 2)
    capes = np.arange(6, 18.1, 1.0 if not quick else 2.0)
    Z1 = np.zeros((len(tols), len(capes)))
    for i, tl in enumerate(tols):
        for j, cp in enumerate(capes):
            Z1[i, j] = C.run(C.with_params(C.P0, T_tol=float(tl), dT_cape=float(cp)), reps=5)["c_gain_vs_statusquo"]
    Z2 = np.zeros((len(mus), len(capes)))
    base = C.P0
    for i, mu in enumerate(mus):
        om = 1 - (mu + 1) * (1 + base["vat"]) / base["m_retail"]       # omega that gives this mu
        for j, cp in enumerate(capes):
            Z2[i, j] = C.run(C.with_params(base, omega=float(om), dT_cape=float(cp)), reps=5)["rebate_crisis"]
    pd.DataFrame(Z1, index=tols, columns=capes).round(0).to_csv(OUT / "tables" / "condition_map_tolerance.csv")
    pd.DataFrame(Z2, index=mus, columns=capes).round(0).to_csv(OUT / "tables" / "condition_map_margin.csv")
    return plot_condition(Z1, Z2, tols, mus, capes, base)


def plot_condition(Z1, Z2, tols, mus, capes, base):
    cmap = LinearSegmentedColormap.from_list("b", ["#f2f1ee", "#a9c9f0", "#2a78d6", "#0d3a6e"])
    cmap2 = LinearSegmentedColormap.from_list("o", ["#f2f1ee", "#f6c7a8", "#eb6834", "#8a2f0c"])
    fig, axes = plt.subplots(1, 2, figsize=(6.9, 3.0), gridspec_kw=dict(wspace=0.6))
    ax = axes[0]
    im = ax.pcolormesh(capes, tols, np.clip(Z1, 0, None) / 1000, cmap=cmap, shading="nearest", vmin=0)
    ax.contour(capes, tols, Z1, levels=[1.0], colors=INK, linewidths=1.2)
    neg = np.argwhere(Z1 < -1)
    if len(neg):
        ax.plot(capes[neg[:, 1]], tols[neg[:, 0]], "x", ms=4, mew=1.1, color="#a3171a", ls="none")
    ax.plot(capes, capes, color="#eb6834", lw=1, ls="--")
    ax.set_ylim(tols.min() - 0.5, tols.max() + 0.5)
    ax.set_ylabel("Buyer tolerance $T$ (days)")
    cb = fig.colorbar(im, ax=ax, pad=0.02, fraction=0.05)
    cb.set_label("S4C gain over status quo\n(USD thousand per container)", fontsize=7.5)
    ax.plot(np.mean(base["cape_extra"]), base["tol"], "o", ms=6, mfc="#e34948", mec="white")
    ax = axes[1]
    im2 = ax.pcolormesh(capes, mus, np.clip(Z2, 0, None), cmap=cmap2, shading="nearest", vmin=0)
    ax.set_ylim(mus.min() - 0.05, mus.max() + 0.05)
    ax.set_ylabel("Contribution margin μ (per unit of FOB)")
    cb2 = fig.colorbar(im2, ax=ax, pad=0.02, fraction=0.05)
    cb2.set_label("Rebate to the buyer\n(USD per container, crisis mean)", fontsize=7.5)
    ax.plot(np.mean(base["cape_extra"]), mu_of(base), "o", ms=6, mfc="#2a78d6", mec="white")
    for ax in axes:
        for xv in (10, 14):
            ax.axvline(xv, color=INK2, lw=0.8, ls=":")
        ax.set_xlabel("Mean extra transit via the Cape (days)")
        ax.grid(False)
    save(fig, "fig06_condition_maps")
    return dict(Z1=Z1, Z2=Z2, tols=tols, mus=mus, capes=capes)


def fig_mc(C, R, quick, reuse=False):
    if reuse:
        df = pd.read_csv(OUT / "tables" / "montecarlo.csv")
        pr = pd.read_csv(OUT / "tables" / "prcc.csv")
        plot_mc(df, pr, R)
        return df, pr
    ranges = v1.table2_ranges(C)
    N = 120 if quick else 800
    rng = np.random.default_rng(2026)
    rows = []
    for k in range(N):
        draw = {sym: rng.uniform(lo, hi) for sym, _, _, lo, hi in ranges}
        sp = float(np.exp(rng.uniform(np.log(0.5), np.log(8))))
        tau = int(rng.integers(2, 9))
        lead = int(rng.integers(9, 14))           # order lead time 9-13 weeks (63-91 days)
        P = C.with_params(C.P0, **draw)
        r = C.run(P, kappa=sp, tau=tau, reps=3, lead=lead)
        # non-circular variants: the advice is computed from parameters the model does not know.
        # "nominal": base values for every input; "informed": base values except the buyer's tolerance and the Cape
        # delay, i.e. exactly what the informed rule S2T uses. Outcomes are always scored with the draw (the truth).
        rn = C.run(P, kappa=sp, tau=tau, reps=3, lead=lead, P_dec=C.P0)
        ri = C.run(P, kappa=sp, tau=tau, reps=3, lead=lead,
                   P_dec=C.with_params(C.P0, T_tol=draw["T_tol"], dT_cape=draw["dT_cape"]))
        rows.append(dict(draw, speed=sp, H=tau, lead=lead, theta=r["theta"], p_star=r["p_star"], mu=r["mu"],
                         nom_vs_statusquo=rn["c_gain_vs_statusquo"], nom_vs_regime_rule=rn["c_gain_vs_regime_rule"],
                         nom_vs_informed_rule=rn["c_gain_vs_informed_rule"], nom_vs_learning=rn["c_gain_vs_learning"],
                         nom_buyer_gain=rn["c_buyer_gain_vs_statusquo"],
                         inf_vs_statusquo=ri["c_gain_vs_statusquo"], inf_vs_regime_rule=ri["c_gain_vs_regime_rule"],
                         inf_vs_informed_rule=ri["c_gain_vs_informed_rule"], inf_vs_learning=ri["c_gain_vs_learning"],
                         inf_buyer_gain=ri["c_buyer_gain_vs_statusquo"],
                         c_gain_vs_statusquo=r["c_gain_vs_statusquo"], c_gain_vs_learning=r["c_gain_vs_learning"],
                         c_gain_vs_learning_all=r["c_gain_vs_learning_all"], rebate=r["rebate_crisis"],
                         c_buyer_gain=r["c_buyer_gain_vs_statusquo"], gap_chain_c=r["c_gap_to_chain_bound"],
                         switch_week_c=r["switch_week_c"],
                         buyer_gain=r["buyer_gain_vs_statusquo"], exporter_gain=r["exporter_gain_vs_statusquo"],
                         gap_private=r["gap_to_private_bound"], gap_chain=r["gap_to_chain_bound"],
                         xbar=r["buyer_threshold"],
                         gain_vs_statusquo=r["gain_vs_statusquo"], gain_vs_learning=r["gain_vs_learning"],
                         gain_vs_rule=r["gain_vs_rule"], value_captured_all=r["value_captured_all"],
                         best_all=r["best_all"], switch_week=r["switch_week"],
                         c_gain_vs_regime_rule=r["c_gain_vs_regime_rule"], c_gain_vs_private=r["c_gain_vs_private"],
                         c_gain_vs_alwaysbuffer_all=r["c_gain_vs_alwaysbuffer_all"],
                         c_gain_vs_informed_rule=r["c_gain_vs_informed_rule"],
                         informed_rule_vs_statusquo=r["informed_rule_vs_statusquo"],
                         c_gain_vs_statusquo_all=r["c_gain_vs_statusquo_all"],
                         regime_rule_vs_learning=r["regime_rule_vs_learning"], c_best_crisis=r["best_c_crisis"],
                         c_best_all=r["best_c_all"]))
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "tables" / "montecarlo.csv", index=False)
    inputs = [s for s, *_ in ranges] + ["speed", "H", "lead"]
    pr = pd.DataFrame({"input": inputs,
                       "prcc_gain_vs_statusquo": v1.prcc(df[inputs].to_numpy(float), df.c_gain_vs_statusquo.to_numpy()),
                       "prcc_gain_vs_learning": v1.prcc(df[inputs].to_numpy(float), df.c_gain_vs_learning.to_numpy()),
                       "prcc_rebate": v1.prcc(df[inputs].to_numpy(float), df.rebate.to_numpy())})
    pr.to_csv(OUT / "tables" / "prcc.csv", index=False)
    plot_mc(df, pr, R)
    return df, pr


def plot_mc(df, pr, R):
    """Left: S2R and S4C (given each draw's parameters) against the status quo. Centre: S4C against the informed rule
    S2T when S4C knows the draw's parameters (circular) and when it knows only what S2T knows."""
    fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.9), gridspec_kw=dict(width_ratios=[1, 1, 1.25]))
    rule = df.c_gain_vs_statusquo - df.c_gain_vs_regime_rule
    bins = np.linspace(min(rule.min(), df.c_gain_vs_statusquo.min()), df.c_gain_vs_statusquo.max(), 36)
    axes[0].hist(rule, bins=bins, color="#6250d6", alpha=0.55, label="S2R rule")
    axes[0].hist(df.c_gain_vs_statusquo, bins=bins, histtype="step", color="#eb6834", lw=1.4, label="S4C, known inputs")
    axes[0].axvline(0, color="#a3171a", lw=0.8, ls="--")
    axes[0].set_xlabel("Gain over status quo (USD/FEU)"); axes[0].set_ylabel("Draws")
    axes[0].legend(frameon=False, fontsize=6.5, loc="lower center", bbox_to_anchor=(0.5, 1.0))
    lo = min(df.inf_vs_informed_rule.min(), df.c_gain_vs_informed_rule.min())
    hi = max(df.inf_vs_informed_rule.max(), df.c_gain_vs_informed_rule.max())
    b2 = np.linspace(lo, hi, 36)
    axes[1].hist(df.inf_vs_informed_rule, bins=b2, color="#1baf7a", alpha=0.55, label="S4C knows only T, $\\delta_{cape}$")
    axes[1].hist(df.c_gain_vs_informed_rule, bins=b2, histtype="step", color="#eb6834", lw=1.4, label="S4C, known inputs")
    axes[1].axvline(0, color="#a3171a", lw=0.8, ls="--"); axes[1].set_yscale("log")
    axes[1].set_xlabel("S4C gain over rule S2T (USD/FEU)")
    axes[1].legend(frameon=False, fontsize=6.5, loc="lower center", bbox_to_anchor=(0.5, 1.0))
    ax = axes[2]
    top = pr.reindex(pr[["prcc_gain_vs_learning", "prcc_gain_vs_statusquo"]].abs().max(axis=1).sort_values().index).tail(8)
    y = np.arange(len(top))
    ax.barh(y + 0.18, top.prcc_gain_vs_learning, height=0.34, color="#1baf7a", label="vs learning")
    ax.barh(y - 0.18, top.prcc_gain_vs_statusquo, height=0.34, color="#eb6834", label="vs status quo")
    ax.axvline(0, color=INK2, lw=0.7)
    ax.set_yticks(y); ax.set_yticklabels([LABEL.get(s, s) for s in top.input], fontsize=7)
    ax.set_xlabel(f"PRCC (8 largest of {len(pr)} inputs)"); ax.set_xlim(-1, 1)
    ax.legend(frameon=False, fontsize=7, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2)
    ax.grid(axis="y", visible=False)
    fig.tight_layout()
    save(fig, "fig07_montecarlo")


# ------------------------------------------------------------------ robustness without re-calibration
def robustness(C, R):
    rows = []
    th_base = R["theta"]
    for th in (0.0, th_base):
        for pr in ((1, 1), (1, 2), (2, 2), (1, 4)):
            for tau in (2, 4, 8):
                r = C.run(theta=th, tau=tau, prior_reopen=pr)
                rows.append(dict(group="theta fixed", theta=th, prior=f"Beta{pr}", tau=tau, p_onset=r["p_onset"],
                                 p_star=r["p_star"], theta_star=v1.theta_cf(C.P0, r["p_onset"]),
                                 switch_week_c=r["switch_week_c"], c_gain_vs_learning=r["c_gain_vs_learning"],
                                 c_gain_vs_learning_all=r["c_gain_vs_learning_all"],
                                 c_gain_vs_statusquo=r["c_gain_vs_statusquo"], gain_vs_learning=r["gain_vs_learning"]))
    grid = pd.DataFrame(rows)
    grid.to_csv(OUT / "tables" / "robustness_theta_fixed.csv", index=False)
    # exogenous threat onset: first attack on a merchant ship (mid-November 2023, ITF 2024) - week ending 19 Nov 2023
    exo = np.zeros(C.n, int)
    k = int(np.argmax(C.dates >= pd.Timestamp("2023-11-19")))
    exo[k:] = 1
    other = []
    row = lambda name, r: dict(scenario=name, theta=r["theta"], switch_week_c=r["switch_week_c"],
                               false_alarm_c=r["false_alarm"]["S4C_Coordinated"],
                               c_gain_vs_learning=r["c_gain_vs_learning"], c_gain_vs_learning_all=r["c_gain_vs_learning_all"],
                               c_gain_vs_statusquo=r["c_gain_vs_statusquo"], c_gain_vs_statusquo_all=r["c_gain_vs_statusquo_all"],
                               rebate=r["rebate_crisis"], c_buyer_gain=r["c_buyer_gain_vs_statusquo"],
                               gain_vs_learning=r["gain_vs_learning"], gain_vs_statusquo=r["gain_vs_statusquo"],
                               buyer_gain=r["buyer_gain_vs_statusquo"], switch_week=r["switch_week"],
                               buyer_threshold=r["buyer_threshold"], gap_chain_c=r["c_gap_to_chain_bound"],
                               c_gain_vs_regime_rule=r["c_gain_vs_regime_rule"], c_gain_vs_private=r["c_gain_vs_private"],
                               c_gain_vs_private_all=r["c_gain_vs_private_all"],
                               c_gain_vs_informed_rule=r["c_gain_vs_informed_rule"],
                               c_gain_vs_regime_rule_all=r["c_gain_vs_regime_rule_all"],
                               false_alarm_s4=r["false_alarm"]["S4_TwinGame"],
                               s2r_buyer_vs_statusquo=r["regime_rule_buyer_vs_statusquo"])
    for name, kw in (("Base (calibrated)", {}),
                     ("Exogenous threat onset, 19 Nov 2023, theta fixed", dict(theta=th_base, belief_series=exo)),
                     ("Exogenous onset, advice on belief-predicted carrier move", dict(theta=th_base, belief_series=exo,
                                                                                        forecast="belief")),
                     ("One more week of action lag", dict(lag=2)),
                     # order lead time: base LEAD weeks; 0 = advice acts next week
                     ("No order lead time", dict(lead=0)),
                     ("Order lead time 8 weeks", dict(lead=8)),
                     ("Order lead time 14 weeks", dict(lead=14)),
                     ("Open-week counts pooled after reopening", dict(reset_on_reopen=False)),
                     ("8-week average belief, re-calibrated", dict(H_avg=8, tau=None)),
                     ("Learning sigma from all profiles", dict(sigma_mode="full")),
                     ("Learning floor 2%", dict(floor=0.02)),
                     ("Learning speed 0.5", dict(kappa=0.5)),
                     ("Learning speed 8", dict(kappa=8.0))):
        r = C.run(**kw)
        other.append(row(name, r))
    for om in (0.0, 0.10, 0.2553, 0.35):        # 0: ticket margin; 0.10: full-price days net of selling costs; 0.2553: H&M
        P = C.with_params(C.P0, omega=om)
        r = C.run(P)
        other.append(row(f"omega = {om:.2f} (mu = {mu_of(P):.2f})", r))
    P = C.with_params(C.P0, omega=0.0, vat=0.0)
    r = C.run(P)
    other.append(row("full markup, no VAT (mu = 2.5)", r))
    oth = pd.DataFrame(other)
    oth.to_csv(OUT / "tables" / "robustness_scenarios.csv", index=False)
    # synthetic reopening after 52 closed weeks; open-week counts restart after a reopening (gt.beliefs default)
    # and the S4C buffer advice is held until the belief has stayed below p* for two consecutive weeks
    z = C.closed.copy()
    end = C.onset + 52
    z[end:] = 0
    reopen = {}
    def exit_weeks(zz, start, reset):
        p_re = gt.beliefs(zz, H=4 + LEAD, point=True, reset_on_reopen=reset, chain_open=True)
        below = p_re < R["p_star"]
        hold = np.array([False] + [below[w] and below[w - 1] for w in range(1, len(zz))])
        wk = int(np.argmax(hold[start:])) if hold[start:].any() else np.nan     # weeks after reopening until 2 weeks below p*
        return dict(p_first_open=float(p_re[start]), p_second_open=float(p_re[start + 1]),
                    weeks_to_decide=wk, weeks_to_withdraw=(wk + 1 + LEAD) if wk == wk else np.nan)
    for reset in (True, False):
        reopen["reset" if reset else "pooled"] = exit_weeks(z, end, reset)
    # the real transition: the data end in a closed week with diversion near 0.6; suppose the regime reopens next week
    zf = np.r_[C.closed, np.zeros(104, int)]
    for reset in (True, False):
        reopen[("forward_reset" if reset else "forward_pooled")] = exit_weeks(zf, C.n, reset)
    reopen["observed_forecast_weeks_to_withdraw"] = 1 + LEAD     # advice stops with the first open week's data
    fe = C.feed.iloc[-8:]
    reopen["current"] = dict(bem_ratio_last=float(C.feed.bab_el_mandeb_ratio.iloc[-1]),
                             bem_ratio_last8=fe.bab_el_mandeb_ratio.round(3).tolist(),
                             suez_ratio_last8=fe.suez_ratio.round(3).tolist() if "suez_ratio" in fe else None,
                             cape_ratio_last8=fe.cape_ratio.round(3).tolist() if "cape_ratio" in fe else None,
                             share_last8=np.round(C.obs[-8:], 3).tolist(), p_last=float(R["p"][-1]) if "p" in R else None)
    pre = C.feed.bab_el_mandeb_ratio.iloc[C.onset - 6:C.onset + 1].to_numpy()[::-1]
    reopen["detection_weeks_mirrored"] = int(np.argmax(pre > 0.75))
    return grid, oth, reopen


def precision(C, R, n=20):
    """Paired replications with common random numbers: each replication is an independent run of the
    simulation layer; the replay is repeated on each. Measures simulation noise only."""
    diffs, allpol = [], []
    for k in range(n):
        out = []
        for rs in (0, 1):
            for c, e, b in PROFILES:
                o = gt.simulate(c, e, b, rs, v1.RATES["mid"], C.P0, reps=1, seed=1000 + k)
                out.append(dict(scenario=f"RS{rs}_mid_{gt.label((c, e, b))}", RedSeaClosed=rs, CarrierDivert=c,
                                ExporterResilient=e, BuyerBuffer=b, **o))
        r = C.run(out=pd.DataFrame(out), theta=R["theta"])
        t = r["pol"].query("window == 'crisis'").set_index("policy").total
        allpol.append({k: t["S4C_Coordinated"] - t[k] for k in t.index})
        diffs.append(dict(rep=k, vs_statusquo=r["gain_vs_statusquo"], vs_learning=r["gain_vs_learning"],
                          vs_private_bound=-r["gap_to_private_bound"], c_vs_statusquo=r["c_gain_vs_statusquo"],
                          c_vs_learning=r["c_gain_vs_learning"], c_vs_chain_bound=-r["c_gap_to_chain_bound"],
                          c_vs_alwaysbuffer=r["c_gain_vs_alwaysbuffer"], c_vs_regime_rule=r["c_gain_vs_regime_rule"],
                          c_vs_private=r["c_gain_vs_private"], s5n_vs_learning=r["private_bound_vs_learning"],
                          regime_rule_vs_learning=r["regime_rule_vs_learning"],
                          c_vs_alwaysbuffer_all=r["c_gain_vs_alwaysbuffer_all"],
                          c_vs_informed_rule=r["c_gain_vs_informed_rule"]))
    d = pd.DataFrame(diffs)
    from scipy import stats
    summ = {}
    for col in [c for c in d.columns if c != "rep"]:
        m, s = d[col].mean(), d[col].std(ddof=1)
        h = stats.t.ppf(0.975, n - 1) * s / np.sqrt(n)
        summ[col] = dict(mean=m, ci_low=m - h, ci_high=m + h, sd=s)
    d.to_csv(OUT / "tables" / "precision_replications.csv", index=False)
    pd.DataFrame(allpol).to_csv(OUT / "tables" / "precision_s4c_vs_policies.csv", index=False)
    return summ


def causal_regime_check(C):
    raw = pd.read_csv(gt.find("chokepoints_daily.csv", [HERE, HERE.parent / "excel_build"]), parse_dates=["date"])
    bem = raw[raw.portid == "chokepoint4"].set_index("date").sort_index()
    s = bem["n_container"].reindex(pd.date_range("2019-01-01", bem.index.max()))
    wk = s.resample("W-SUN").mean().reindex(C.dates.values)
    vals, state, out, ratio = wk.to_numpy(), 0, [], []
    for i in range(len(vals)):
        hist = [j for j in range(0, max(0, i - 7)) if out[j] == 0][-52:]
        r = vals[i] / np.median(vals[hist]) if len(hist) >= 8 else np.nan
        ratio.append(r)
        if not np.isnan(r):
            state = 1 if (state == 0 and r < 0.5) else (0 if (state == 1 and r > 0.75) else state)
        out.append(state)
    out, ratio = np.array(out), np.array(ratio)
    pre = ratio[:C.onset]
    return dict(weeks_differing=int((out != C.closed).sum()), causal_onset=str(C.dates.iloc[int(np.argmax(out == 1))].date()),
                min_ratio_before_crisis=float(np.nanmin(pre)), week_of_min=str(C.dates.iloc[int(np.nanargmin(pre))].date()),
                ever_given_week_ratio=float(ratio[int(np.argmax(C.dates >= pd.Timestamp("2021-04-04")))]),
                data_end=str(bem.index.max().date()))


# ------------------------------------------------------------------ verification and validation
def exo_timing(C, R):
    """Carrier prediction on an exogenous threat clock (first attack on a merchant ship, week ending
    19 Nov 2023): week in which the game first predicts diversion, for theta = 0 and the calibrated theta."""
    k = int(np.argmax(C.dates >= pd.Timestamp("2023-11-19")))
    exo = np.zeros(C.n, int); exo[k:] = 1
    p = gt.beliefs(exo, H=4, point=True, chain_open=True)
    out = {}
    for th in (0.0, R["theta"]):
        U = gt.payoff_cube(R["out"], C.P0, th, "mid")
        w = next(i for i in range(k, C.n) if gt.solve(gt.expected(U, p[i]))[0][0] == 1)
        out[th] = dict(week=str(C.dates.iloc[w].date()), weeks_after=w - k, p=float(p[w]), p_star=v1.p_star_cf(C.P0, th))
    return out


def verification_validation(C, R, prec, causal, exo):
    P, rows = C.P0, []
    U = R["U"]
    rows.append(("Verification", "V1 Belief", "Onset belief equals B(1, 1+tau)/B(1, 1) = 1/(1+tau)", f"{R['p_onset']:.4f} vs {1 / 5:.4f}"))
    rows.append(("Verification", "V2 Carrier threshold", "Numerical switch belief equals Eq. (5)",
                 f"{R['p_star']:.4f} vs {v1.p_star_cf(P, R['theta']):.4f}"))
    rows.append(("Verification", "V3 Calibration", "Numerical theta at indifference equals Eq. (6)",
                 f"{R['theta_raw']:.2f} vs {v1.theta_cf(P, R['p_onset']):.2f}"))
    multi = sum(len(gt.solve(gt.expected(U, p))) != 1 for p in np.linspace(0, 1, 1001))
    rows.append(("Verification", "V4 Unique equilibrium", "Pure Nash equilibria at 1,001 beliefs (iterated strict dominance)",
                 f"one at every belief ({multi} exceptions)"))
    rng = np.random.default_rng(5)
    sig = R["sigma"]
    ok = 0
    for _ in range(500):
        p = rng.uniform(0, 1)
        while abs(p - R["p_star"]) < 0.02:
            p = rng.uniform(0, 1)
        x = rng.uniform(0.01, 0.99, 3)
        G = gt.expected(U, p)
        for _ in range(3000):
            g = gt.gains(G, x)
            z = np.log(x / (1 - x)) + 2.0 * g / sig
            x = np.clip(1 / (1 + np.exp(-z)), 0.001, 0.999)
        eq = np.array(gt.solve(G)[0], float)
        ok += np.all(np.abs(x - np.clip(eq, 0.001, 0.999)) < 0.01)
    rows.append(("Verification", "V5 Learning dynamics", "Logit replicator paths from 500 random starts and beliefs reach the equilibrium",
                 f"{ok} of 500"))
    pv = prec["c_vs_statusquo"]
    rows.append(("Verification", "V6 Simulation precision", "S4C gain over S0 across 20 independent replications (95% CI)",
                 f"USD {pv['mean']:,.0f} ({pv['ci_low']:,.0f} to {pv['ci_high']:,.0f})"))
    rng = np.random.default_rng(11)
    tri = lambda t: rng.triangular(*t, 100000)
    ps = tri(P["feeder"]) + tri(P["suez"])
    pc = ps + rng.uniform(*P["cape_extra"], 100000)
    rows.append(("Input consistency", "V7 Transit via Suez", "Port-to-port mean reproduces the assumed legs (about 40 days)", f"{ps.mean():.1f} d"))
    rows.append(("Input consistency", "V8 Extra days via Cape", "Cape minus Suez mean within the reported 10-14 extra days (ITF 2024; Notteboom et al. 2024; Al-Amin et al. 2025)",
                 f"{(pc - ps).mean():.1f} d"))
    rows.append(("Calibration target", "V9 Carrier switch", "Game predicts diversion in the first closed week (theta calibrated)",
                 f"week ending {C.dates.iloc[C.onset].date()}"))
    d = R
    rows.append(("Validation", "V10 No false alarm", "Advice in the 259 open weeks 2019-2023, incl. the Suez blockage of March 2021",
                 f"buffer advised in {d['false_alarm']['S4C_Coordinated']} (S4C) and {d['false_alarm']['S4_TwinGame']} (S4) of {C.onset}; "
                 f"max p = {d['p'][:C.onset].max():.3f}; causal baseline gives the same regime ({causal['weeks_differing']} weeks differ)"))
    e0, e1 = exo[0.0], exo[R["theta"]]
    rows.append(("Validation", "V11 Carrier timing, exogenous clock", "Clock starts with the first attack on a merchant ship (19 Nov 2023); "
                 "major lines paused Red Sea transits on 15-16 Dec 2023",
                 f"early: theta = 0 predicts diversion from {e0['week']}, theta = {R['theta']:.0f} from {e1['week']} (misfit)"))
    pen = air_breakeven(R["out"], P)[0]
    phi_star = (pen - P["e_fee"] * P["V"]) / (P["a_peak"] * P["q_feu"])
    rows.append(("Validation", "V12 Air freight", "Partial-air break-even vs reported use of air and sea-air in the crisis (Notteboom et al. 2024)",
                 f"inconsistent unless under {phi_star:.1%} of a load averts the order penalty"))
    df = pd.DataFrame(rows, columns=["type", "check", "what is tested", "result"])
    df.to_csv(OUT / "tables" / "verification_validation.csv", index=False)
    return df


# ------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--skip-mc", action="store_true")
    ap.add_argument("--reuse-mc", action="store_true", help="summarise the saved Monte Carlo table instead of re-running it")
    ap.add_argument("--figs", action="store_true", help="redraw figures from saved tables only")
    a = ap.parse_args()
    if a.figs:
        C = Corridor(reps=20)
        R = C.run(detail=True)
        for f in (fig_framework, fig_portwatch, fig_maps, fig_weekly, fig_policies):
            f(C, R)
        fig_condition(C, R, False, reuse=True)
        fig_mc(C, R, False, reuse=True)
        return
    (OUT / "tables").mkdir(parents=True, exist_ok=True)
    C = Corridor(reps=20)
    R = C.run(detail=True)
    P, out = C.P0, R["out"]
    bt = buyer_terms(out, P)
    pen, pen_kg, a_max = air_breakeven(out, P)
    U, Uc = R["U"], R["Uc"]
    xbar = -(U[1][0, 0, 1][2] - U[1][0, 0, 0][2]) / ((U[1][1, 0, 1][2] - U[1][1, 0, 0][2]) - (U[1][0, 0, 1][2] - U[1][0, 0, 0][2]))
    chain_D = Uc[1][1, 0, 1].sum() - Uc[1][1, 0, 0].sum()
    chain_T = Uc[1][0, 0, 1].sum() - Uc[1][0, 0, 0].sum()
    pay = [dict(state="closed" if rs else "open", profile=gt.label(s), carrier=U[rs][s][0], exporter=U[rs][s][1],
                buyer=U[rs][s][2]) for rs in (0, 1) for s in PROFILES]
    pd.DataFrame(pay).round(0).to_csv(OUT / "tables" / "payoff_matrix.csv", index=False)
    R["pol"].round(1).to_csv(OUT / "tables" / "policy_comparison.csv", index=False)
    print("base:", {k: (round(float(v), 3) if np.isscalar(v) and not isinstance(v, str) else v)
                    for k, v in R.items() if k in ("theta", "theta_raw", "p_onset", "p_star", "mu", "switch_week",
                                                   "gain_vs_statusquo", "gain_vs_learning", "gain_vs_rule",
                                                   "gap_to_private_bound", "gap_to_chain_bound", "value_captured_all",
                                                   "gain_vs_alwaysbuffer_all")})
    print(R["pol"].query("window=='crisis'").round(0).to_string())
    for f in (fig_framework, fig_portwatch, fig_maps, fig_weekly, fig_policies):
        f(C, R)
    grid, oth, reopen = robustness(C, R)
    print(grid.round(3).to_string()); print(oth.round(1).to_string()); print(reopen)
    port = {lvl: float(C.run(rate=lvl)["c_gain_vs_statusquo"]) for lvl in ("low", "mid", "high")}
    print("port effect", port)
    prec = precision(C, R, n=8 if a.quick else 20)
    print("precision", prec)
    causal = causal_regime_check(C)
    print("causal", causal)
    exo = exo_timing(C, R)
    print("exo", exo)
    vv = verification_validation(C, R, prec, causal, exo)
    print(vv.to_string())
    air_partial = {phi: (pen - P["e_fee"] * P["V"]) / (phi * P["q_feu"]) for phi in (0.1, 0.25, 0.5, 1.0)}
    print("air partial", air_partial)
    cond = fig_condition(C, R, a.quick)
    mc = None
    if not a.skip_mc:
        df, pr = fig_mc(C, R, a.quick, reuse=a.reuse_mc)
        q = lambda s: np.nanpercentile(df[s], [5, 25, 50, 75, 95]).tolist()
        mc = dict(c_pos_sq=float((df.c_gain_vs_statusquo > 1).mean()), c_zero_sq=float((df.c_gain_vs_statusquo.abs() <= 1).mean()),
                  c_neg_sq=float((df.c_gain_vs_statusquo < -1).mean()), c_min_sq=float(df.c_gain_vs_statusquo.min()),
                  c_pos_learn=float((df.c_gain_vs_learning > 1).mean()), c_neg_learn=float((df.c_gain_vs_learning < -1).mean()),
                  c_min_learn=float(df.c_gain_vs_learning.min()),
                  c_q_sq=q("c_gain_vs_statusquo"), c_q_learn=q("c_gain_vs_learning"), q_rebate=q("rebate"),
                  c_buyer_loses=float((df.c_buyer_gain < -1).mean()), c_q_gap_chain=q("gap_chain_c"),
                  delay_gt_tol=float((df.dT_cape > df.T_tol).mean()),
                  c_pos_sq_given_delay=float((df.c_gain_vs_statusquo[df.dT_cape > df.T_tol] > 1).mean()),
                  c_med_sq_given_delay=float(df.c_gain_vs_statusquo[df.dT_cape > df.T_tol].median()),
                  n=len(df), pos_sq=float((df.gain_vs_statusquo > 1).mean()), zero_sq=float((df.gain_vs_statusquo.abs() <= 1).mean()),
                  neg_sq=float((df.gain_vs_statusquo < -1).mean()), min_sq=float(df.gain_vs_statusquo.min()),
                  pos_learn=float((df.gain_vs_learning > 1).mean()), neg_learn=float((df.gain_vs_learning < -1).mean()),
                  q_sq=q("gain_vs_statusquo"), q_learn=q("gain_vs_learning"), q_theta=q("theta"), q_mu=q("mu"),
                  best_counts=df.best_all.value_counts().to_dict(), q_vc=q("value_captured_all"),
                  buyer_loses=float((df.buyer_gain < -1).mean()), exporter_loses=float((df.exporter_gain < -1).mean()),
                  s4_beats_private=float((df.gap_private < -1).mean()), q_gap_chain=q("gap_chain"),
                  n_inputs=len(pr),
                  c_vs_rule_pos=float((df.c_gain_vs_regime_rule > 1).mean()), c_vs_rule_neg=float((df.c_gain_vs_regime_rule < -1).mean()),
                  c_vs_rule_min=float(df.c_gain_vs_regime_rule.min()), c_q_rule=q("c_gain_vs_regime_rule"),
                  c_vs_rule_given_delay_le_tol=float(df.c_gain_vs_regime_rule[df.dT_cape <= df.T_tol].median()),
                  c_vs_private_pos=float((df.c_gain_vs_private > 1).mean()), c_q_private=q("c_gain_vs_private"),
                  rule_vs_learning_pos=float((df.regime_rule_vs_learning > 1).mean()),
                  c_best_counts=df.c_best_all.value_counts().to_dict(),
                  c_vs_informed_pos=float((df.c_gain_vs_informed_rule > 1).mean()),
                  c_vs_informed_neg=float((df.c_gain_vs_informed_rule < -1).mean()),
                  c_vs_informed_min=float(df.c_gain_vs_informed_rule.min()), c_q_informed=q("c_gain_vs_informed_rule"),
                  informed_loses_sq=float((df.informed_rule_vs_statusquo < -1).mean()),
                  informed_min_sq=float(df.informed_rule_vs_statusquo.min()),
                  prcc=pr.round(3).to_dict("records"))
        print("mc", json.dumps(mc, default=float)[:1500])
    res = dict(theta=R["theta"], theta_raw=R["theta_raw"], p_onset=R["p_onset"], p_star=R["p_star"], mu=R["mu"],
               p_star_theta0=v1.p_star_cf(P, 0.0), sigma=R["sigma"].tolist(), switch_week=R["switch_week"],
               buyer_terms={str(k): v for k, v in bt.items()}, buyer_threshold_private=xbar,
               buyer_threshold_chain=-chain_T / (chain_D - chain_T), air_penalty=pen, air_penalty_per_kg=pen_kg, air_breakeven=a_max,
               **{k: float(v) for k, v in R.items() if k.startswith(("gain_", "gap_", "value_"))},
               policies=R["pol"].round(1).to_dict("records"), reopen=reopen, precision=prec, causal=causal, mc=mc,
               exo={str(k): v for k, v in exo.items()}, air_partial={str(k): v for k, v in air_partial.items()},
               buyer_gain_vs_statusquo=R["buyer_gain_vs_statusquo"], exporter_gain_vs_statusquo=R["exporter_gain_vs_statusquo"],
               buyer_gain_vs_private=R["buyer_gain_vs_private"], weeks_below_buyer_threshold=R["weeks_below_buyer_threshold"],
               **{k: float(v) for k, v in R.items() if k.startswith(("c_", "rebate")) and np.isscalar(v)},
               switch_week_c=R["switch_week_c"], false_alarm=R["false_alarm"], buyer_threshold=R["buyer_threshold"],
               phi_star_crisis=(pen - P["e_fee"] * P["V"]) / (P["a_peak"] * P["q_feu"]),
               robustness=oth.round(2).to_dict("records"), port_effect=port)
    json.dump(res, open(OUT / "results.json", "w"), indent=1, default=float)
    print(json.dumps({k: v for k, v in res.items() if k not in ("policies", "robustness", "mc")}, indent=1, default=float))


if __name__ == "__main__":
    main()
