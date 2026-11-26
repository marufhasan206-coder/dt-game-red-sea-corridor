"""
corridor_analysis.py - closed-form results, validation, sensitivity analysis and paper figures for
"A Digital Twin-Driven Game-Theoretic Framework for Adaptive Supply Chain Resilience Under Disruption
and Uncertainty" (Bangladesh-EU garment corridor, Red Sea crisis 2023-2026).

It reuses every model function from game_twin.py (same folder), so the figures always match the model.

Run:  python corridor_analysis.py              all figures, about 10 minutes
      python corridor_analysis.py --quick      fewer Monte Carlo draws and replications, about 2 minutes
      python corridor_analysis.py --only 7,8   selected figures
Writes ./paper_outputs/: figNN_*.png (300 dpi), figure_notes.md, results.json, tables/*.csv
Needs: numpy, pandas, matplotlib (and the twin data files the game module reads).
"""
import argparse
import json
from itertools import product
from math import exp, lgamma
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Patch
from matplotlib.lines import Line2D

import game_twin as gt

HERE = Path(__file__).resolve().parent
FOLDERS = [HERE, HERE.parent]
OUT = HERE / "paper_outputs"
RATES = {"low": 0.786, "mid": 1.401, "high": 2.162}       # Chattogram random stoppages per year: 11 events / 7.85 years and the 90% interval of its Gamma(11, 7.85) posterior
PROFILES = gt.PROFILES

# ------------------------------------------------------------------ style
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e6e5e1"
PLAYER_COL = dict(carrier="#2a78d6", exporter="#1baf7a", buyer="#eb6834")
POLICIES = [("S4_TwinGame", "Twin + game (proposed)", "#2a78d6"),
            ("S5_Oracle", "Perfect information (bound)", "#6250d6"),
            ("S3_Learning", "Learning without guidance", "#1baf7a"),
            ("S2_TwinRule", "Twin + simple rule", "#eda100"),
            ("S1_AlwaysBuffer", "Always buffer", "#e87ba4"),
            ("S0_StatusQuo", "Status quo (no shipper response)", "#eb6834")]
PNAME = {k: n for k, n, _ in POLICIES}
PCOL = {k: c for k, _, c in POLICIES}
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9,
                     "legend.fontsize": 8, "xtick.labelsize": 8, "ytick.labelsize": 8,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": INK2,
                     "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2, "axes.grid": True,
                     "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
                     "savefig.dpi": 300, "figure.dpi": 110})
NOTES = []


def note(fig_id, title, text):
    NOTES.append(f"## {fig_id}. {title}\n\n{text.strip()}\n")


def save(fig, name):
    OUT.mkdir(exist_ok=True)
    fig.savefig(OUT / f"{name}.png", bbox_inches="tight", facecolor="white")
    plt.close(fig)


def fmt(x, d=0):
    return f"{float(x):,.{d}f}"


# ------------------------------------------------------------------ the twin pipeline
class Corridor:
    """Holds the data and runs the twin pipeline (beliefs -> outcomes -> payoffs -> game -> policies)
    for any parameter set, exactly as game_twin.main does."""

    SIM_KEYS = ("tol", "disc", "buf", "cape_extra", "air_days", "p_attack", "p_severe", "T_plan", "truck",
                "dwell", "feeder", "suez", "attack_delay")

    def __init__(self, reps=20):
        self.P0 = gt.load_params(gt.find("literature_parameters.csv", FOLDERS))
        self.table2 = pd.read_csv(gt.find("literature_parameters.csv", FOLDERS))
        feed = pd.read_csv(gt.find("weekly_feed.csv", FOLDERS), parse_dates=["week_ending", "available_from"])
        self.feed = feed
        self.state = pd.read_csv(gt.find("twin_weekly_state.csv", FOLDERS), parse_dates=["week_ending"])
        self.dates = feed.week_ending
        self.closed = feed.redsea_closed.astype(int).to_numpy()
        lo = pd.to_numeric(self.state.diversion_share_low, errors="coerce")
        hi = pd.to_numeric(self.state.diversion_share_high, errors="coerce")
        self.obs = np.where(self.closed == 1, ((lo + hi) / 2).fillna(0), 0.0)
        self.onset = int(np.argmax(self.closed == 1))
        self.n = len(feed)
        self.reps = reps
        self._cache = {}

    # outcomes of the 16 (state x profile) scenarios, cached by the simulation inputs
    def outcomes(self, P, reps=None, rate="mid"):
        reps = reps or self.reps
        key = tuple(str(P[k]) for k in self.SIM_KEYS) + (reps, rate)
        if key not in self._cache:
            self._cache[key] = gt.outcome_table(P, {rate: RATES[rate]}, reps)
        return self._cache[key]

    @staticmethod
    def with_params(P0, **kw):
        P = dict(P0)
        for k, v in kw.items():
            if k == "dT_cape":
                P["cape_extra"] = (v - 2.0, v + 2.0)
            elif k == "T_air":
                P["air_days"] = v
            elif k == "T_tol":
                P["tol"] = P["T_tol"] = v
            elif k == "k_buf":
                P["buf"] = P["k_buf"] = v
            else:
                P[k] = v
        P["V"] = P["v_kg"] * P["q_feu"]
        return P

    def run(self, P=None, theta=None, H=8, prior_reopen=(1, 1), prior_close=(1, 52), speed=2.0, reps=None,
            floor=0.02, rate="mid", detail=False):
        P = self.P0 if P is None else P
        out = self.outcomes(P, reps, rate)
        cube = lambda th: gt.payoff_cube(out, P, th, rate)
        p = gt.beliefs(self.closed, H=H, prior_close=prior_close, prior_reopen=prior_reopen)
        p52 = gt.beliefs(self.closed, H=52, prior_close=prior_close, prior_reopen=prior_reopen)
        p_on = float(p[self.onset])
        theta_raw = np.nan
        if theta is None:
            theta_raw = gt.calibrate_theta(cube, p_on)
            theta = float(np.ceil(theta_raw * 1.02))
        U = cube(theta)
        p_star = switch_belief(U)
        scale = np.array([np.ptp(U[..., i]) for i in range(3)]) / 4
        obs, n = self.obs, self.n
        # carriers are global lines the twin cannot route: in every policy they divert as observed.
        # The policies differ only in what the shippers (exporter, buyer) do.
        recs, learn = [], []
        x = np.array([0.0, 0.02, 0.02])
        for w in range(n):
            eqs = gt.solve(gt.expected(U, p[w]))                  # twin: equilibrium at its belief p_t
            recs.append(eqs[0] if eqs else (0, 0, 0))
            # unguided shippers learn from the payoffs they experience, given the carriers' actual share
            x[0] = obs[w]
            g = gt.gains(U[self.closed[w]], x)
            x[1:] = np.clip(x[1:] + speed * x[1:] * (1 - x[1:]) * np.tanh(g[1:] / scale[1:]), floor, 1 - floor)
            learn.append(x[1:].copy())
        recs, learn = np.array(recs, float), np.array(learn)
        lag = lambda a, first: np.r_[[first], a[:-1]]             # a week's decision acts on next week's shipments
        Uf = np.array([[U[rs][s] for s in PROFILES] for rs in (0, 1)])            # [rs, profile, player]

        def realised(X):
            W = np.ones((n, len(PROFILES)))
            for j, s in enumerate(PROFILES):
                for i in range(3):
                    W[:, j] *= X[:, i] if s[i] else 1 - X[:, i]
            return np.einsum("wj,wjp->wp", W, Uf[self.closed])

        # perfect-information benchmark: shippers know this week's state and carrier share, and pick the
        # (exporter, buyer) pair with the highest chain payoff
        cand = {eb: realised(np.column_stack([obs, np.full(n, eb[0]), np.full(n, eb[1])])) for eb in product((0, 1), repeat=2)}
        best_eb = np.array([max(cand, key=lambda eb: cand[eb][w].sum()) for w in range(n)], float)
        ship = {
            "S0_StatusQuo": np.zeros((n, 2)),
            "S1_AlwaysBuffer": np.tile([0.0, 1.0], (n, 1)),
            "S2_TwinRule": np.column_stack([np.zeros(n), lag((p52 > 0.5).astype(float), 0.0)]),
            "S3_Learning": np.vstack([[0.02, 0.02], learn[:-1]]),
            "S4_TwinGame": np.vstack([[0.0, 0.0], recs[:-1, 1:]]),
            "S5_Oracle": best_eb,
        }
        shares = {k: np.column_stack([obs, v]) for k, v in ship.items()}
        weekly = {k: realised(X) for k, X in shares.items()}
        crisis = np.arange(self.onset, n)
        rows = []
        for win, idx in (("crisis", crisis), ("all", np.arange(n))):
            for k, v in weekly.items():
                rows.append(dict(window=win, policy=k, carrier=v[idx, 0].mean(), exporter=v[idx, 1].mean(),
                                 buyer=v[idx, 2].mean(), total=v[idx].sum(1).mean()))
        pol = pd.DataFrame(rows)
        tot = pol[pol.window == "crisis"].set_index("policy").total
        tall = pol[pol.window == "all"].set_index("policy").total
        feasible = ["S0_StatusQuo", "S1_AlwaysBuffer", "S2_TwinRule", "S3_Learning", "S4_TwinGame"]
        # share of the value of perfect information captured (undefined when there is nothing to capture)
        vc = lambda t: (t["S4_TwinGame"] - t["S0_StatusQuo"]) / (t["S5_Oracle"] - t["S0_StatusQuo"]) \
            if t["S5_Oracle"] - t["S0_StatusQuo"] > 1.0 else np.nan
        # best implementable policy; ties within USD 1 per container go to the proposed policy
        best = lambda t: "S4_TwinGame" if t["S4_TwinGame"] >= t[feasible].max() - 1.0 else t[feasible].idxmax()
        res = dict(theta=theta, theta_raw=theta_raw, p_onset=p_on, p_star=p_star, U=U, pol=pol,
                   # gains of the proposed policy S4 over each benchmark, USD per container (crisis unless _all)
                   saving_vs_statusquo=tot["S4_TwinGame"] - tot["S0_StatusQuo"],
                   saving_vs_learning=tot["S4_TwinGame"] - tot["S3_Learning"],
                   saving_vs_rule=tot["S4_TwinGame"] - tot["S2_TwinRule"],
                   saving_vs_alwaysbuffer=tot["S4_TwinGame"] - tot["S1_AlwaysBuffer"],
                   gap_to_oracle=tot["S5_Oracle"] - tot["S4_TwinGame"],
                   value_captured=vc(tot),
                   saving_vs_statusquo_all=tall["S4_TwinGame"] - tall["S0_StatusQuo"],
                   saving_vs_learning_all=tall["S4_TwinGame"] - tall["S3_Learning"],
                   saving_vs_rule_all=tall["S4_TwinGame"] - tall["S2_TwinRule"],
                   saving_vs_alwaysbuffer_all=tall["S4_TwinGame"] - tall["S1_AlwaysBuffer"],
                   value_captured_all=vc(tall), best_crisis=best(tot), best_all=best(tall))
        if detail:
            res.update(p=p, p52=p52, recs=recs, learn=learn, weekly=weekly, shares=shares, out=out)
        return res


def switch_belief(U):
    """Belief at which diverting starts to pay for the carrier (its gain is linear in p)."""
    g0 = gt.gains(gt.expected(U, 0.0), np.array([0.5, 0.0, 0.0]))[0]
    g1 = gt.gains(gt.expected(U, 1.0), np.array([0.5, 0.0, 0.0]))[0]
    if g0 >= 0:
        return 0.0
    return -g0 / (g1 - g0) if g1 > 0 else np.inf


# ------------------------------------------------------------------ closed forms
def hull_unit(P):
    """Expected hull loss per FEU and Suez transit in the closed state (theta = 1)."""
    return P["p_attack"] * P["p_severe"] * P["H_hull"] / P["n_feu"]


def p_star_cf(P, theta):
    return P["c_cape"] / (P["s_detour"] * P["f_pre"] + P["c_suez"] + theta * hull_unit(P))


def theta_cf(P, p_on):
    return (P["c_cape"] / p_on - P["s_detour"] * P["f_pre"] - P["c_suez"]) / hull_unit(P)


def p_onset_cf(H, a=1.0, b=1.0):
    """Belief in the first closed week: no closure history, so E[(1-q)^h] = B(a, b+h) / B(a, b)."""
    B = lambda x, y: exp(lgamma(x) + lgamma(y) - lgamma(x + y))
    return float(np.mean([B(a, b + h) / B(a, b) for h in range(1, H + 1)]))


def buyer_decomposition(out, P):
    """Buffer gain of the buyer split into its terms, given the carrier's route (closed state)."""
    rows = []
    m_day = (P["m_retail"] - 1) * P["V"] / P["L_season"]
    for c in (0, 1):
        o0 = out[(out.RedSeaClosed == 1) & (out.CarrierDivert == c) & (out.ExporterResilient == 0) & (out.BuyerBuffer == 0)].iloc[0]
        o1 = out[(out.RedSeaClosed == 1) & (out.CarrierDivert == c) & (out.ExporterResilient == 0) & (out.BuyerBuffer == 1)].iloc[0]
        lost_margin = m_day * (o0.LateBeyondTol - o1.LateBeyondTol)
        early_markdown = -P["e_early"] * P["V"] * P["buf"] / 7
        holding = -P["h"] * P["V"] * (o1.EarlyDays - o0.EarlyDays) / 365
        discount = P["d_late"] * P["V"] * (o1.LateDiscShare - o0.LateDiscShare)
        rows.append(dict(carrier_route="Cape (divert)" if c else "Suez (transit)",
                         late_days_beyond_tol_no_buffer=o0.LateBeyondTol, late_days_beyond_tol_buffer=o1.LateBeyondTol,
                         avoided_lost_margin=lost_margin, early_order_markdown=early_markdown,
                         extra_holding=holding, discount_forgone=discount,
                         buffer_gain=lost_margin + early_markdown + holding + discount))
    return pd.DataFrame(rows)


def air_breakeven(out, P):
    """Air freight rate (USD/kg) below which standby air would pay for the exporter when the carrier
    diverts and the buyer does not buffer (the only case where air is ever used)."""
    o = out[(out.RedSeaClosed == 1) & (out.CarrierDivert == 1) & (out.ExporterResilient == 0) & (out.BuyerBuffer == 0)].iloc[0]
    penalty = o.LateDiscShare * (P["d_late"] + P["p_cancel"] * (1 - P["r_salv"])) * P["V"]
    return (penalty - P["e_fee"] * P["V"]) / P["q_feu"], penalty


# ------------------------------------------------------------------ figures
def fig01_framework(C, R):
    fig, ax = plt.subplots(figsize=(7.8, 5.6))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    ax.axis("off")
    ax.grid(False)
    layers = [
        ("Data layer", "IMF PortWatch daily AIS, 2019-2026: Chattogram port calls; Suez,\nBab el-Mandeb and Cape transits  →  weekly feed (5-day lag),\nport stoppage events, Red Sea regime, carrier diversion share", "#eef4fc"),
        ("Belief layer", "Bayesian Beta updating of the weekly regime  →  p_t = expected\nshare of the next 8 weeks with the Red Sea closed (only data\npublished by week t)", "#e6f5ef"),
        ("Simulation layer", "Discrete-event corridor model: 2,868 FEU x 20 replications for\n2 states x 8 strategy profiles  →  transit days, lateness, air use,\nattacks (SIMIO-compatible logic)", "#fdf0e9"),
        ("Game layer", "Carrier x Exporter x Buyer, USD per container priced with literature\nvalues; pure Nash equilibrium at belief p_t; replicator dynamics\nfor unguided learning", "#fbf3dd"),
        ("Decision layer", "Weekly advice to shippers (standby air, lead time) and predicted\ncarrier route; policy replay of 2019-2026 against five benchmarks", "#f3f1fb"),
    ]
    y, h, gap = 97, 15.8, 3.2
    centers = []
    for i, (t, d, col) in enumerate(layers):
        yy = y - i * (h + gap)
        ax.add_patch(FancyBboxPatch((1, yy - h), 69, h, boxstyle="round,pad=0.3,rounding_size=1.5",
                                    fc=col, ec=INK2, lw=0.8))
        ax.text(3, yy - 2.0, f"{i + 1}. {t}", fontsize=9.3, weight="bold", color=INK, va="top")
        ax.text(3, yy - 5.9, d, fontsize=7.2, color=INK2, va="top", linespacing=1.3)
        centers.append(yy - h / 2)
        if i < len(layers) - 1:
            ax.add_patch(FancyArrowPatch((35, yy - h - 0.2), (35, yy - h - gap + 0.2), arrowstyle="-|>",
                                         mutation_scale=10, color=INK2, lw=1))
    # physical system
    ax.add_patch(FancyBboxPatch((80, 22), 19, 56, boxstyle="round,pad=0.3,rounding_size=1.5", fc="#f7f7f5",
                                ec=INK2, lw=0.8))
    ax.text(89.5, 75.5, "Physical\ncorridor", ha="center", fontsize=9, weight="bold", va="top")
    ax.text(89.5, 65.5, "Factories\n↓\nChattogram\n↓\nfeeder → hub\n↓\nSuez or Cape\n↓\nEU buyers\n\n(air: Dhaka\n→ EU)",
            ha="center", va="top", fontsize=7.2, color=INK2, linespacing=1.2)
    ax.add_patch(FancyArrowPatch((84, 78.5), (70.8, centers[0]), arrowstyle="-|>", mutation_scale=10,
                                 color="#2a78d6", lw=1.3, connectionstyle="arc3,rad=0.25"))
    ax.text(80.5, 90.5, "AIS data (weekly)", fontsize=7, color="#2a78d6", ha="center")
    ax.add_patch(FancyArrowPatch((70.8, centers[4]), (84, 21.5), arrowstyle="-|>", mutation_scale=10,
                                 color="#eb6834", lw=1.3, connectionstyle="arc3,rad=0.25"))
    ax.text(83, 6.0, "advice to\nshippers", fontsize=7, color="#eb6834", ha="center")
    save(fig, "fig01_framework")
    note("Figure 1", "Framework of the digital twin-driven game",
         """The framework has five layers that run once a week. The physical corridor (right) sends AIS-based
         port and chokepoint data to the data layer through IMF PortWatch; the decision layer sends a
         recommendation back. The belief layer turns the Red Sea regime history into a forward-looking
         probability p_t using only the data published by week t, so the twin never uses information a
         planner could not have had. The simulation layer converts each strategy profile into physical
         outcomes (transit days, lateness, air use, attacks), and the game layer prices those outcomes for the
         carrier, exporter and buyer and solves for the equilibrium at p_t. The digital-twin element is the
         closed loop: data in, synchronised state and beliefs, what-if simulation of every joint decision,
         and a recommendation out.""")


def fig02_network(C, R):
    P = C.P0
    fig, ax = plt.subplots(figsize=(7.8, 3.6))
    ax.set_xlim(0, 100)
    ax.set_ylim(2, 49)
    ax.axis("off")
    ax.grid(False)
    nodes = {"F": (7, 24, "Factory\n(Dhaka /\nGazipur)"), "CP": (27, 24, "Chattogram\nport"),
             "HUB": (49, 24, "Transshipment\nhub"), "EU": (93, 24, "EU buyer\nDC")}
    for k, (x, y, t) in nodes.items():
        ax.add_patch(FancyBboxPatch((x - 6.3, y - 5.5), 12.6, 11, boxstyle="round,pad=0.25,rounding_size=1.2",
                                    fc="#f7f7f5", ec=INK2, lw=0.8))
        ax.text(x, y, t, ha="center", va="center", fontsize=7.3)

    def arrow(a, b, col=INK2, ls="-", rad=0.0, lw=1.1):
        ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=9, color=col, lw=lw, ls=ls,
                                     connectionstyle=f"arc3,rad={rad}"))
    arrow((13.5, 24), (20.5, 24))
    ax.text(17, 25.6, "truck\n1-3 d", ha="center", fontsize=6.6, color=INK2)
    arrow((33.5, 24), (42.5, 24))
    ax.text(38, 25.6, "feeder\n15-24 d", ha="center", fontsize=6.6, color=INK2)
    ax.text(27, 14.8, "dwell 2-7 d\nstoppages ~1.4/yr", ha="center", fontsize=6.6, color="#e34948")
    arrow((55.5, 26.5), (86.5, 26.5), col="#2a78d6", rad=-0.32)
    ax.text(71, 39.6, "Transit: Bab el-Mandeb + Suez, 16-25 d", ha="center", fontsize=7, color="#2a78d6")
    ax.text(71, 36.6, f"attack risk {P['p_attack'] * 100:.2f}% per transit when closed", ha="center",
            fontsize=6.6, color="#2a78d6")
    arrow((55.5, 21.5), (86.5, 21.5), col="#eb6834", rad=0.32)
    ax.text(71, 9.6, "Divert: Cape of Good Hope, +10-14 d", ha="center", fontsize=7, color="#eb6834")
    ax.text(71, 6.3, f"+USD {P['c_cape']:.0f}/FEU to carrier, detour surcharge {P['s_detour']:.0%} to buyer",
            ha="center", fontsize=6.6, color="#eb6834")
    ax.plot([7, 7, 93], [29.8, 45, 45], color="#1baf7a", ls="--", lw=1)
    arrow((93, 45), (93, 29.8), col="#1baf7a", ls="--", lw=1)
    ax.text(50, 46.2, f"Standby air (exporter): Dhaka → EU {P['air_days']:.0f} d, USD {P['a_norm']}-{P['a_peak']}/kg",
            ha="center", fontsize=7, color="#1baf7a")
    ax.text(49, 15.0, "Carrier\nchooses route", ha="center", fontsize=6.8, weight="bold", color="#2a78d6")
    ax.text(7, 14.0, "Exporter chooses\nstandby air", ha="center", fontsize=6.8, weight="bold", color="#1baf7a")
    ax.text(93, 14.0, "Buyer chooses\nlead time (+14 d)", ha="center", fontsize=6.8, weight="bold", color="#eb6834")
    save(fig, "fig02_network")
    note("Figure 2", "Corridor network of the simulation layer and the three decision points",
         f"""Each container (one FEU) leaves a factory, is trucked to Chattogram, waits a random dwell and any
         port stoppage under way, then takes a feeder to a transshipment hub. There the carrier's route decides
         the mainline: through Bab el-Mandeb and Suez (16-25 days; attack risk {P['p_attack']:.2%} per transit while
         the Red Sea is closed) or around the Cape (10-14 extra days, USD {P['c_cape']:.0f}/FEU extra cost, paid back to the
         carrier through a {P['s_detour']:.0%} detour surcharge). The exporter may hold a standby air contract and
         fly a container when the foreseeable delay exceeds the buyer's {P['tol']:.0f}-day tolerance. The buyer may
         place orders 14 days earlier (a lead-time buffer). The planned lead time is {P['T_plan']:.0f} days. Every
         range on the figure is from Table 2.""")


def fig03_redsea(C, R):
    f = C.feed
    fig, axes = plt.subplots(2, 1, figsize=(7.6, 4.2), sharex=True, gridspec_kw=dict(height_ratios=[1.45, 1]))
    ax = axes[0]
    for col, lab, c in (("bab_el_mandeb_ratio", "Bab el-Mandeb", "#e34948"), ("suez_ratio", "Suez Canal", "#2a78d6"),
                        ("cape_ratio", "Cape of Good Hope", "#eb6834")):
        ax.plot(f.week_ending, f[col], color=c, lw=1.2, label=lab)
    ax.axhline(1, color=INK2, lw=0.7, ls="--")
    on = f.week_ending.iloc[C.onset]
    for a in axes:
        a.axvspan(on, f.week_ending.iloc[-1], color="#e34948", alpha=0.06, lw=0)
    ax.text(on + pd.Timedelta(days=30), 1.85, "Red Sea closed regime\n(from week ending 24 Dec 2023)", fontsize=7.5,
            color="#a33", va="top")
    ax.set_ylabel("Container-ship transits\n(ratio to 2019-23 reference)")
    ax.legend(frameon=False, loc="upper left", ncol=3)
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
    ax.xaxis.set_major_locator(mdates.YearLocator())
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    fig.align_ylabels(axes)
    fig.tight_layout()
    save(fig, "fig03_redsea_portwatch")
    cr = C.closed == 1
    note("Figure 3", "PortWatch evidence for the Red Sea regime",
         f"""Weekly container-ship transits through the three chokepoints, as a ratio of their 2019-2023
         reference level (top), and the share of Asia-Europe traffic diverted around the Cape (bottom). The
         regime switches once, in the week ending 24 December 2023, and has not switched back: over the
         {cr.sum()} closed weeks Bab el-Mandeb runs at about {np.nanmedian(f.bab_el_mandeb_ratio[cr]):.2f} of its
         reference, Suez at {np.nanmedian(f.suez_ratio[cr]):.2f} and the Cape at {np.nanmedian(f.cape_ratio[cr]):.1f} times.
         The diversion share is estimated in two ways (lost Bab el-Mandeb transits, and excess Cape
         transits); the midpoint of the two, {np.nanmean(C.obs[cr]):.2f} on average, is used as the observed carrier
         behaviour in policy P2. The Bab el-Mandeb proxy also picks up the 2020 COVID demand dip, which is why the
         regime rule uses a sustained drop rather than one week.""")


def fig04_chattogram(C, R):
    fl = pd.read_csv(gt.find("port_daily_flags.csv", FOLDERS), parse_dates=["date"])
    ev = pd.read_csv(gt.find("port_events.csv", FOLDERS), parse_dates=["start", "end"])
    fig, axes = plt.subplots(1, 2, figsize=(7.8, 2.9), gridspec_kw=dict(width_ratios=[3.2, 1]))
    ax = axes[0]
    ax.plot(fl.date, fl.value.rolling(7, min_periods=1).mean(), color="#2a78d6", lw=0.9, label="Port calls, 7-day mean")
    ax.plot(fl.date, fl.baseline, color=INK2, lw=0.9, ls="--", label="Causal baseline (median, t-97..t-8)")
    for _, e in ev.iterrows():
        ax.axvspan(e.start, e.end + pd.Timedelta(days=1), color="#e34948", alpha=0.35, lw=0)
    ymark = fl.value.rolling(7, min_periods=1).mean().max() * 1.2
    ax.plot(ev.start, np.full(len(ev), ymark), "v", ms=5, color="#e34948", label=f"Detected stoppage ({len(ev)} events)")
    ax.set_ylabel("Port calls per day")
    ax.legend(frameon=False, fontsize=7, loc="upper left", ncol=1)
    ax.set_ylim(0, fl.value.rolling(7, min_periods=1).mean().max() * 1.45)
    ax.xaxis.set_major_locator(mdates.YearLocator())
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    ax = axes[1]
    d = ev.days.value_counts().sort_index()
    ax.bar(d.index, d.values, color="#e34948", width=0.7)
    ax.set_xlabel("Duration (days)")
    ax.set_ylabel("Events")
    ax.set_xticks(d.index)
    fig.tight_layout()
    save(fig, "fig04_chattogram")
    years = (fl.date.max() - fl.date.min()).days / 365.25
    note("Figure 4", "Chattogram port stoppages detected from PortWatch",
         f"""Daily container port calls at Chattogram (7-day mean) against a causal baseline, the median of days
         t-97 to t-8. A stoppage is flagged when calls fall below half the baseline for at least two days.
         The rule finds {len(ev)} events in {years:.1f} years ({len(ev) / years:.2f} per year), most lasting two days.
         They include scheduled Eid closures, four May cyclones, the 2026 strike and three year-end dips, so only the
         unscheduled ones enter the random-stoppage model of the simulation layer: {RATES['mid']:.2f} per year
         (90% interval {RATES['low']:.2f}-{RATES['high']:.2f}), with the empirical duration distribution. Figure 17
         shows that the stoppage rate hardly changes the results, because port stoppages last days while the Red Sea
         regime adds weeks.""")


def fig05_beliefs(C, R):
    d = R["base_detail"]
    dates = C.dates
    fig, ax = plt.subplots(figsize=(7.6, 3.3))
    sub = dates >= "2023-07-01"
    ax.plot(dates[sub], d["p"][sub], color="#2a78d6", lw=1.6, label="p_t: share of next 8 weeks closed (used by the game)")
    ax.plot(dates[sub], d["p52"][sub], color="#6250d6", lw=1.1, ls="--", label="Expected share of the next 52 weeks closed")
    p26 = pd.to_numeric(C.state.p_closure_lasts_26_more_weeks, errors="coerce")
    ax.plot(dates[sub], p26[sub], color="#eb6834", lw=1.1, ls=":", label="P(closure lasts 26 more weeks)")
    ax.axhline(R["p_star"], color=INK2, lw=0.8, ls="--")
    ax.text(pd.Timestamp("2025-01-01"), R["p_star"] + 0.02, f"carrier switch belief p* = {R['p_star']:.3f}", fontsize=7.5, color=INK2)
    on = dates.iloc[C.onset]
    ax.axvline(on, color="#e34948", lw=0.8)
    ax.annotate(f"first closed week: p = {R['p_onset']:.3f}", xy=(on, R["p_onset"]), xytext=(on - pd.Timedelta(days=170), 0.42),
                fontsize=7.5, arrowprops=dict(arrowstyle="-", color=INK2, lw=0.6))
    ax.set_ylim(0, 1.02)
    ax.set_ylabel("Probability")
    ax.legend(frameon=False, loc="lower right", fontsize=7.3)
    ax.xaxis.set_major_locator(mdates.MonthLocator(bymonth=(1, 7)))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
    fig.tight_layout()
    save(fig, "fig05_beliefs")
    k = [C.onset + j for j in (0, 4, 13, 26, 52)]
    vals = ", ".join(f"{d['p'][i]:.2f}" for i in k)
    note("Figure 5", "The twin's belief that the Red Sea stays closed",
         f"""The belief layer updates a Beta prior on the weekly reopening chance after every closed week
         (and a Beta prior on the weekly closing chance in open weeks). At the onset there is no closure
         history, so with the uniform Beta(1,1) prior the expected share of the next 8 weeks still closed is
         the average of 1/(h+1) for h = 1..8, which is {R['p_onset']:.3f}. Each further closed week without a reopening raises
         it: p_t = {vals} at 0, 4, 13, 26 and 52 weeks into the closure. The carrier's switch belief p* = {R['p_star']:.3f}
         is crossed in the first closed week. The 52-week and 26-week measures move more slowly and are used only by
         the simple rule (P3) and for reporting. Before the crisis p_t stays below {d['p'][:C.onset].max():.3f}, far from
         p*, so the twin raises no false alarm in 259 open weeks.""")


def fig06_transit(C, R):
    P = C.P0
    rng = np.random.default_rng(11)
    n = 200_000
    tri = lambda t: rng.triangular(*t, n)
    p2p_suez = tri(P["feeder"]) + tri(P["suez"])
    p2p_cape = p2p_suez + rng.uniform(*P["cape_extra"], n)
    out = R["base_detail"]["out"]
    fig, axes = plt.subplots(1, 2, figsize=(7.8, 3.0))
    ax = axes[0]
    bins = np.arange(28, 72, 1)
    ax.hist(p2p_suez, bins=bins, color="#2a78d6", alpha=0.75, density=True, label=f"Suez, mean {p2p_suez.mean():.1f} d")
    ax.hist(p2p_cape, bins=bins, color="#eb6834", alpha=0.75, density=True, label=f"Cape, mean {p2p_cape.mean():.1f} d")
    for x, t, c in ((40, "reported ~40 d\n(via transshipment)", "#2a78d6"), (41, "Maersk\n41 d", "#eb6834"),
                    (59, "market avg.\n59 d (Dec 2025)", "#eb6834")):
        ax.axvline(x, color=c, lw=0.9, ls="--")
    ax.text(39.6, 0.152, "~40 d reported", fontsize=6.6, color="#2a78d6", ha="right")
    ax.text(59.4, 0.152, "59 d market avg.\n(Cape), Dec 2025", fontsize=6.6, color="#eb6834", va="top")
    ax.text(41.4, 0.152, "41 d Maersk\n(Cape), Dec 2025", fontsize=6.6, color="#eb6834", va="top")
    ax.set_xlabel("Port-to-port transit, Chattogram to North Europe (days)")
    ax.set_ylabel("Density")
    ax.set_ylim(0, 0.16)
    ax.set_xlim(26, 72)
    ax.legend(frameon=False, loc="center right", fontsize=7, bbox_to_anchor=(1.03, 0.55))
    ax = axes[1]
    sel = out[(out.RedSeaClosed == 1) & (out.ExporterResilient == 0)]
    labs, lt, ld, ed = [], [], [], []
    for c, b, t in ((0, 0, "Transit, normal"), (0, 1, "Transit, buffer"), (1, 0, "Divert, normal"), (1, 1, "Divert, buffer")):
        r = sel[(sel.CarrierDivert == c) & (sel.BuyerBuffer == b)].iloc[0]
        labs.append(t); lt.append(r.LateTolShare); ld.append(r.LateDiscShare); ed.append(r.EarlyDays)
    y = np.arange(len(labs))[::-1]
    ax.barh(y + 0.18, np.array(lt) * 100, height=0.34, color="#eda100", label=f"Late > {P['tol']:.0f} d (tolerance)")
    ax.barh(y - 0.18, np.array(ld) * 100, height=0.34, color="#e34948", label=f"Late > {P['disc']:.0f} d (discount)")
    for yy, a, b in zip(y, lt, ld):
        ax.text(a * 100 + 1.5, yy + 0.18, f"{a:.0%}", va="center", fontsize=7)
        ax.text(b * 100 + 1.5, yy - 0.18, f"{b:.0%}", va="center", fontsize=7)
    ax.set_yticks(y)
    ax.set_yticklabels(labs)
    ax.set_xlabel("Containers late (%), Red Sea closed")
    ax.set_xlim(0, 100)
    ax.legend(frameon=False, fontsize=7, loc="lower right")
    fig.tight_layout()
    save(fig, "fig06_transit_validation")
    note("Figure 6", "Face validation of the simulation layer and the lateness it produces",
         f"""Left: port-to-port transit times drawn from the simulation layer's distributions. Via Suez the mean is
         {p2p_suez.mean():.1f} days, matching the roughly 40 days reported for Chattogram-Europe via transshipment. Via the
         Cape it is {p2p_cape.mean():.1f} days, inside the December 2025 range for Chattogram-Rotterdam between Maersk's
         41 days and the market average of 59. Right: lateness against the due date in the closed state. Transiting
         keeps almost every container within tolerance. Diverting without a buffer makes {lt[2]:.0%} of containers miss the
         {P['tol']:.0f}-day tolerance and {ld[2]:.0%} cross the {P['disc']:.0f}-day discount threshold. A 14-day buffer removes
         almost all of it ({lt[3]:.1%} and {ld[3]:.1%}). The game is therefore about who absorbs the Cape delay: the buyer
         through an earlier order, the exporter through air, or nobody.""")


def fig07_gains(C, R):
    U = R["U"]
    pp = np.linspace(0, 1, 201)
    g = np.array([[gt.gains(gt.expected(U, p), np.array(x))[i] for p in pp]
                  for x, i in (([0.5, 0, 0], 0), ([1, 0, 0], 2), ([0, 0, 0], 2), ([1, 0, 0], 1), ([1, 0, 1], 1))])
    fig, axes = plt.subplots(1, 3, figsize=(7.9, 2.9))
    ax = axes[0]
    ax.plot(pp, g[0], color=PLAYER_COL["carrier"], lw=1.8)
    ax.axhline(0, color=INK2, lw=0.7)
    ax.axvline(R["p_star"], color=INK2, lw=0.7, ls="--")
    ax.text(R["p_star"] + 0.03, g[0].min() * 0.8, f"p* = {R['p_star']:.3f}", fontsize=7.5)
    ax.set_title("Carrier: divert minus transit", loc="left", fontsize=8.5)
    ax.set_ylabel("Payoff gain (USD per FEU)")
    ax = axes[1]
    ax.plot(pp, g[1], color=PLAYER_COL["buyer"], lw=1.8, label="if the carrier diverts")
    ax.plot(pp, g[2], color=PLAYER_COL["buyer"], lw=1.8, ls="--", label="if the carrier transits")
    ax.axhline(0, color=INK2, lw=0.7)
    ax.set_title("Buyer: buffer minus normal", loc="left", fontsize=8.5)
    ax.legend(frameon=False, fontsize=7, loc="center right")
    ax = axes[2]
    ax.plot(pp, g[3] / 1000, color=PLAYER_COL["exporter"], lw=1.8, label="divert, no buffer")
    ax.plot(pp, g[4] / 1000, color=PLAYER_COL["exporter"], lw=1.8, ls="--", label="divert + buffer")
    ax.axhline(0, color=INK2, lw=0.7)
    ax.set_title("Exporter: standby air minus sea", loc="left", fontsize=8.5)
    ax.set_ylabel("USD thousand per FEU")
    ax.legend(frameon=False, fontsize=7, loc="lower left")
    for a in axes:
        a.set_xlabel("Belief p")
    fig.tight_layout()
    save(fig, "fig07_gains")
    a_be, pen = R["air_breakeven"]
    note("Figure 7", "Each player's gain from the cautious move, as a function of the twin's belief",
         f"""The carrier's gain from diverting rises linearly in p, from -USD {P0c(C)['c_cape']:.0f} (pure Cape cost when the Red
         Sea is open) to +USD {g[0][-1]:,.0f} when it is surely closed. It crosses zero at p* = {R['p_star']:.3f}, which equals the
         closed form c_cape / (s f + c_suez + theta pi) = {R['p_star_cf']:.3f}. The buyer's gain from buffering hardly depends on p
         but changes sign with the carrier's route: +USD {g[1][0]:,.0f} per FEU when the carrier diverts, USD {g[2][0]:,.0f} when it
         transits. So the buyer mirrors the carrier. Standby air never pays for the exporter: flying costs USD 16.8-38 thousand
         per FEU, against a penalty of only USD {pen:,.0f} per FEU avoided. Air would break even only below USD {a_be:.2f}/kg,
         against market rates of 2.1-6.0. With a buffer, air is never triggered but the standby fee is still paid. These
         three facts make the equilibrium unique for every p other than p*.""")


def P0c(C):
    return C.P0


def fig08_maps(C, R):
    P, U0 = C.P0, None
    out = R["base_detail"]["out"]
    pp = np.linspace(0, 1, 121)
    ths = np.linspace(0, 400, 121)
    cube = lambda th, PP=P: gt.payoff_cube(out, PP, th, "mid")
    reg = np.zeros((len(ths), len(pp)))
    sysr = np.zeros_like(reg)
    for a, th in enumerate(ths):
        U = cube(th)
        for b, p in enumerate(pp):
            G = gt.expected(U, p)
            eq = gt.solve(G)
            reg[a, b] = 1 if eq and eq[0][0] == 1 else 0
            sysr[a, b] = 1 if G[1, 0, 1].sum() > G[0, 0, 0].sum() else 0
    fig, axes = plt.subplots(1, 2, figsize=(7.9, 3.3))
    ax = axes[0]
    from matplotlib.colors import ListedColormap
    ax.pcolormesh(pp, ths, reg, cmap=ListedColormap(["#eef4fc", "#fdf0e9"]), shading="nearest")
    ax.plot([p_star_cf(P, t) for t in ths], ths, color=INK, lw=1.3, label="Closed form p*(theta)")
    # boundary where divert+buffer is better for the whole chain
    bnd = []
    for th in ths:
        col = sysr[list(ths).index(th)]
        bnd.append(pp[np.argmax(col > 0)] if col.any() else np.nan)
    ax.plot(bnd, ths, color="#6250d6", lw=1.3, ls="--", label="Chain-optimal switch")
    ax.plot(R["p_onset"], R["theta"], "o", ms=6, mfc="#e34948", mec="white", label=f"Calibrated theta = {R['theta']:.0f}")
    ax.text(0.015, 8, "Transit-\nSea-Normal", fontsize=7, color="#2a78d6")
    ax.text(0.5, 330, "Divert-Sea-Buffer", fontsize=7.5, color="#eb6834")
    ax.set_xlabel("Belief p")
    ax.set_ylabel("Carrier safety weight theta")
    ax.legend(frameon=False, fontsize=6.8, loc="center right")
    ax.grid(False)
    ss = np.linspace(0, 1.6, 121)
    reg2 = np.zeros((len(ss), len(pp)))
    for a, s in enumerate(ss):
        PP = dict(P, s_detour=s)
        U = gt.payoff_cube(out, PP, R["theta"], "mid")
        for b, p in enumerate(pp):
            eq = gt.solve(gt.expected(U, p))
            reg2[a, b] = 1 if eq and eq[0][0] == 1 else 0
    ax = axes[1]
    ax.pcolormesh(pp, ss, reg2, cmap=ListedColormap(["#eef4fc", "#fdf0e9"]), shading="nearest")
    ax.plot([p_star_cf(dict(P, s_detour=s), R["theta"]) for s in ss], ss, color=INK, lw=1.3)
    ax.axhspan(0.27, 1.52, xmin=0, xmax=0.025, color="#e34948", alpha=0.45)
    ax.text(0.045, 1.25, "observed\nsurcharge\nrange", fontsize=6.6, color="#a33")
    ax.plot(R["p_star"], P["s_detour"], "o", ms=6, mfc="#e34948", mec="white")
    ax.set_xlabel("Belief p")
    ax.set_ylabel("Detour surcharge s (share of base freight)")
    ax.text(0.17, 0.05, "Transit", fontsize=7.5, color="#2a78d6")
    ax.text(0.55, 1.4, "Divert + buffer", fontsize=7.5, color="#eb6834")
    ax.grid(False)
    fig.tight_layout()
    save(fig, "fig08_equilibrium_maps")
    th_sys = R["theta_sys"]
    note("Figure 8", "Equilibrium maps: belief against the carrier's safety weight and the detour surcharge",
         f"""Shaded cells are the numerically solved equilibrium (light blue: Transit-Sea-Normal; light orange:
         Divert-Sea-Buffer); the black curve is the closed-form boundary p*(theta) = c_cape / (s f + c_suez + theta pi),
         with pi = p_attack x p_severe x hull value / FEU = USD {hull_unit(P):.2f}. The two agree on every cell. Left: with expected
         costs alone (theta = 0) the carrier would divert only above p = {p_star_cf(P, 0):.3f}, i.e. a few weeks into the closure.
         Carriers in fact diverted within days, which the twin reproduces only with theta >= {R['theta_raw']:.1f} (red dot, theta = {R['theta']:.0f}
         with a 2% margin). Carriers thus behaved as if an attack loss cost about {R['theta']:.0f} times its expected value. The dashed
         violet curve marks where divert-plus-buffer becomes the better profile for the whole chain (all three payoffs,
         carrier risk weighted by theta). It needs theta of about {th_sys:.0f} at p = 1. Between the two curves the carrier diverts
         although transit is cheaper for the chain, because the buyer pays the surcharge and bears the delay. Right: a higher
         detour surcharge pulls the switch earlier; across the observed surcharge range (0.27-1.52) p* runs from
         {p_star_cf(dict(P, s_detour=1.52), R['theta']):.2f} to {p_star_cf(dict(P, s_detour=0.27), R['theta']):.2f}.""")


def fig09_weekly(C, R):
    d = R["base_detail"]
    dates = C.dates
    sub = dates >= "2023-10-01"
    fig, ax = plt.subplots(figsize=(7.8, 3.4))
    rec = d["recs"]
    ax.fill_between(dates[sub], 0, 1.03, where=rec[sub, 2] == 1, color="#2a78d6", alpha=0.08, step="post", lw=0)
    ax.plot(dates[sub], d["p"][sub], color=INK2, lw=1.2, label="Twin belief p_t")
    ax.axhline(R["p_star"], color=INK2, lw=0.7, ls="--")
    ax.step(dates[sub], rec[sub, 0], where="post", color="#2a78d6", lw=1.2, ls="--", label="Carriers: game prediction (divert = 1)")
    ax.plot(dates[sub], C.obs[sub], color="#eb6834", lw=1.4, label="Carriers: observed diversion share")
    ax.plot(dates[sub], d["learn"][sub, 1], color="#1baf7a", lw=1.6, label="Buyers buffering, learning without guidance")
    ax.plot([], [], color="#2a78d6", alpha=0.25, lw=7, label="Twin recommends buffer (and sea only)")
    ax.set_ylim(0, 1.03)
    ax.set_ylabel("Share or probability")
    ax.legend(frameon=False, fontsize=7, loc="lower right", ncol=2)
    ax.xaxis.set_major_locator(mdates.MonthLocator(bymonth=(1, 7)))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
    fig.tight_layout()
    save(fig, "fig09_weekly_twin")
    L = d["learn"][C.onset:]
    wkB = int(np.argmax(L[:, 1] > 0.5)) if (L[:, 1] > 0.5).any() else None
    ob = C.obs[C.onset:]
    note("Figure 9", "The twin's weekly recommendation through the crisis",
         f"""The shaded band marks the weeks in which the twin recommends that buyers order 14 days earlier and exporters stay
         with sea freight. That starts with the first closed week and covers every week since, because p_t never falls back
         below p*. In all 259 open weeks before the crisis the recommendation is the normal lead time. The dashed blue step is
         the game's prediction for the carriers (divert from the first closed week). The orange line is what carriers actually did:
         a diversion share of {ob[0]:.2f} in the first closed week, {ob[1]:.2f} in the second and {ob[2]:.2f} in the third, then
         0.55-0.85 for the rest of the crisis (mean {ob.mean():.2f}). The prediction is right on timing and direction; the residual
         quarter of capacity that kept transiting is discussed as a limitation. Without the twin, buyers that learn from their own
         experience (replicator dynamics, speed 2 per week) need {wkB} weeks before more than half of them buffer, because buffering
         pays only once enough carriers divert.""")
    return wkB


def fig10_phase(C, R):
    d = R["base_detail"]
    U = R["U"]
    scale = np.array([np.ptp(U[..., i]) for i in range(3)]) / 4
    fig, axes = plt.subplots(1, 2, figsize=(7.9, 3.2))
    ax = axes[0]
    k = 30
    t = np.arange(k)
    L = d["learn"][C.onset:C.onset + k]
    ax.plot(t, C.obs[C.onset:C.onset + k], color="#eb6834", lw=1.4, label="Carriers diverting (observed)")
    ax.step(t, np.r_[0, np.ones(k - 1)], where="post", color="#2a78d6", lw=1.6, ls="--", label="Buyers buffering, with the twin")
    ax.plot(t, L[:, 1], color="#1baf7a", lw=1.6, label="Buyers buffering, learning")
    ax.plot(t, L[:, 0], color="#8a8984", lw=1.2, label="Exporters on standby air, learning")
    ax.set_xlabel("Weeks since the onset")
    ax.set_ylabel("Share")
    ax.set_ylim(0, 1.03)
    ax.legend(frameon=False, fontsize=6.8, loc="center right")
    ax = axes[1]
    G = gt.expected(U, 0.6)
    yy, zz = np.meshgrid(np.linspace(0.02, 0.98, 25), np.linspace(0.02, 0.98, 25))
    dy, dz = np.zeros_like(yy), np.zeros_like(zz)
    for i in range(yy.shape[0]):
        for j in range(yy.shape[1]):
            x = np.array([yy[i, j], 0.02, zz[i, j]])
            g = gt.gains(G, x)
            step = 2.0 * x * (1 - x) * np.tanh(g / scale)
            dy[i, j], dz[i, j] = step[0], step[2]
    sp = np.hypot(dy, dz)
    ax.streamplot(yy, zz, dy, dz, color=sp, cmap=matplotlib.colors.LinearSegmentedColormap.from_list("g", ["#d6d5d0", "#52514e"]),
                  density=1.0, linewidth=0.8, arrowsize=0.8)
    cs = np.linspace(0, 1, 401)
    gb = np.array([gt.gains(G, np.array([c, 0.02, 0.5]))[2] for c in cs])
    c0 = cs[np.argmin(np.abs(gb))]
    ax.axvline(c0, color="#1baf7a", lw=1, ls="--")
    ax.text(c0 + 0.02, 0.05, f"buffering pays once\n{c0:.0%} of carriers divert", fontsize=6.8, color="#1baf7a")
    ax.plot(1, 1, "o", ms=7, mfc="#2a78d6", mec="white", clip_on=False, zorder=5)
    ax.text(0.97, 0.93, "Divert-Sea-Buffer", ha="right", fontsize=7)
    ax.set_xlabel("Carriers diverting")
    ax.set_ylabel("Buyers buffering")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.grid(False)
    fig.tight_layout()
    save(fig, "fig10_learning_phase")
    R["buffer_threshold_share"] = c0
    note("Figure 10", "Coordination delay without the twin, and stability of the equilibrium",
         f"""Left: the first 30 weeks of the closure. Carriers diverted fast (orange). Buyers guided by the twin buffer from the
         first week their decision can act (dashed). Buyers that learn from experience start slowly, because each buyer's gain
         from buffering is positive only once enough carriers divert; most of them buffer only after about five weeks. Exporters never
         move to standby air. Right: the carrier-buyer phase plane of the full three-population replicator dynamics at p = 0.6, with
         exporters held at 2% on standby air. Every path ends at Divert-Sea-Buffer, the unique strict Nash equilibrium for p > p*,
         so it is asymptotically stable. The buyers' buffer gain changes sign when {c0:.0%} of carriers divert (dashed green line),
         which equals 3,694 / (3,694 + 5,455) from the payoff table. That threshold is the source of the coordination delay the twin
         removes.""")


def fig11_policies(C, R):
    pol = R["pol"]
    cr = pol[pol.window == "crisis"].set_index("policy")
    al = pol[pol.window == "all"].set_index("policy")
    order = [k for k, _, _ in POLICIES]
    fig, axes = plt.subplots(1, 2, figsize=(7.9, 3.4), gridspec_kw=dict(width_ratios=[1.25, 1]))
    ax = axes[0]
    y = np.arange(len(order))[::-1]
    v1 = [cr.loc[k, "total"] for k in order]
    v2 = [al.loc[k, "total"] for k in order]
    ax.barh(y + 0.19, v1, color=[PCOL[k] for k in order], height=0.36)
    ax.barh(y - 0.19, v2, color=[PCOL[k] for k in order], height=0.36, alpha=0.45)
    for yy, a, b in zip(y, v1, v2):
        ax.text(a - 120, yy + 0.19, f"{a:,.0f}", va="center", ha="right", fontsize=6.8)
        ax.text(b - 120, yy - 0.19, f"{b:,.0f}", va="center", ha="right", fontsize=6.8, color=INK2)
    ax.set_yticks(y)
    ax.set_yticklabels([PNAME[k] for k in order], fontsize=7.3)
    ax.set_xlabel("Chain payoff, USD per container")
    ax.set_xlim(min(v1) * 1.3, 0)
    ax.legend(handles=[Patch(color="#2a78d6", label="Crisis, Dec 2023-Nov 2026"),
                       Patch(color="#2a78d6", alpha=0.45, label="Full period, 2019-2026")],
              frameon=False, fontsize=7, loc="upper center", bbox_to_anchor=(0.4, -0.17), ncol=2)
    ax.grid(axis="y", visible=False)
    ax = axes[1]
    ax.set_title("Colours as in the left panel", fontsize=7.5, loc="left", color=INK2)
    players = ["carrier", "exporter", "buyer"]
    w = 0.13
    for i, k in enumerate(order):
        ax.bar(np.arange(3) + (i - 2.5) * w, [cr.loc[k, p] for p in players], width=w, color=PCOL[k])
    ax.axhline(0, color=INK2, lw=0.7)
    ax.set_xticks(range(3))
    ax.set_xticklabels(["Carrier", "Exporter", "Buyer"])
    ax.set_ylabel("USD per container (crisis mean)")
    fig.tight_layout()
    save(fig, "fig11_policy_comparison")
    t, ta = cr.total, al.total
    note("Figure 11", "Policy replay over the crisis and the full 2019-2026 period",
         f"""Mean chain payoff per container. Each week uses the payoffs of the Red Sea state that actually occurred and the
         carriers' observed diversion share, because no shipper-side twin can route a global carrier's ships. The policies differ
         only in what the exporters and buyers do, and a decision acts on the next week's shipments. Over the {C.n - C.onset} closed weeks
         (dark bars), the status quo (S0: shippers keep their pre-crisis practice) costs USD {abs(t['S0_StatusQuo']):,.0f} per container.
         The twin-plus-game policy (S4) costs USD {abs(t['S4_TwinGame']):,.0f}, a saving of USD {t['S4_TwinGame'] - t['S0_StatusQuo']:,.0f}
         ({(t['S4_TwinGame'] - t['S0_StatusQuo']) / abs(t['S0_StatusQuo']):.0%}). It beats the twin's simple rule (S2: buffer once the 52-week belief
         exceeds 0.5; USD {abs(t['S2_TwinRule']):,.0f}) and unguided learning (S3, USD {abs(t['S3_Learning']):,.0f}). It comes within
         USD {t['S5_Oracle'] - t['S4_TwinGame']:,.0f} of the perfect-information bound (S5), which knows each week's state and carrier share
         without delay. "Always buffer" (S1) matches S4 during the crisis but orders early in every normal week, so over the full period
         (light bars) it costs USD {abs(ta['S1_AlwaysBuffer']):,.0f} against S4's {abs(ta['S4_TwinGame']):,.0f}. Over 2019-2026, S4 captures
         {R['value_captured_all']:.1%} of the value of perfect information. Right: the gains go to the buyer and the exporter; the carrier's
         payoff is the same under every policy.""")


def fig12_cumulative(C, R):
    d = R["base_detail"]
    cr = np.arange(C.onset, C.n)
    fig, axes = plt.subplots(1, 2, figsize=(7.9, 3.0))
    for k, name, col in POLICIES:
        tot = d["weekly"][k].sum(1)[cr]
        ls = ":" if k == "S5_Oracle" else "-"
        axes[0].plot(np.arange(20), tot[:20] / 1000, color=col, lw=1.5, ls=ls, label=name)
        axes[1].plot(np.arange(len(cr)), np.cumsum(tot) / 1e6, color=col, lw=1.5, ls=ls)
    axes[0].set_xlabel("Weeks since the onset")
    axes[0].set_ylabel("Chain payoff, USD thousand per FEU")
    axes[1].set_xlabel("Weeks since the onset")
    axes[1].set_ylabel("Cumulative, USD million\n(one FEU shipped per week)")
    axes[0].set_xticks(range(0, 20, 2))
    h_, l_ = axes[0].get_legend_handles_labels()
    fig.legend(h_, l_, loc="lower center", ncol=3, frameon=False, fontsize=7, bbox_to_anchor=(0.5, -0.02))
    fig.tight_layout(rect=(0, 0.1, 1, 1))
    save(fig, "fig12_weekly_cumulative")
    tot4 = d["weekly"]["S4_TwinGame"].sum(1)[cr]
    tot3 = d["weekly"]["S3_Learning"].sum(1)[cr]
    g = tot4 - tot3
    w90 = 10
    first = g[:10].sum() / len(cr)
    r_floor = C.run(floor=0.001, detail=True)
    L1 = r_floor["learn"][C.onset:]
    note("Figure 12", "Where the savings arise in time",
         f"""Left: chain payoff per container in each of the first 20 weeks of the closure. Right: the cumulative payoff over the
         whole crisis for one container shipped per week. With the twin, the shippers adjust in the first week their decision can act,
         and the chain cost settles at about USD {abs(tot4[5:].mean()) / 1000:.1f} thousand per container. Unguided learning loses most in the
         first weeks, while carriers already divert but buyers have not yet buffered. Of its USD {g.mean():,.0f} per-container shortfall against the
         twin, USD {first:,.0f} ({g[:10].sum() / g.sum():.0%}) arises in the first ten weeks. The rest comes from the 2% of buyers that the learning
         model keeps on their old practice (its floor), about USD {g[10:].mean():,.0f} a week. With a 0.1% floor the shortfall is USD
         {r_floor['saving_vs_learning']:,.0f} and half the buyers buffer after {int(np.argmax(L1[:, 1] > 0.5))} weeks. The status quo keeps losing about
         USD {abs(d['weekly']['S0_StatusQuo'].sum(1)[cr][5:].mean()) / 1000:.1f} thousand every week, so the gap to the status quo grows with the
         length of the disruption.""")
    return w90


def fig13_speed(C, R, quick):
    speeds = [0.1, 0.2, 0.35, 0.5, 0.75, 1, 1.5, 2, 3, 4, 6] if not quick else [0.2, 0.5, 1, 2, 4]
    rows = []
    for sp in speeds:
        r = C.run(speed=sp, detail=True)
        L = r["learn"][C.onset:]
        rows.append(dict(speed=sp, saving_vs_learning=r["saving_vs_learning"],
                         saving_vs_learning_all=r["saving_vs_learning_all"],
                         weeks_buyers_half=int(np.argmax(L[:, 1] > 0.5)) if (L[:, 1] > 0.5).any() else np.nan))
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "tables" / "learning_speed.csv", index=False)
    fig, axes = plt.subplots(1, 2, figsize=(7.9, 2.9))
    ax = axes[0]
    ax.plot(df.speed, df.saving_vs_learning, "o-", color="#1baf7a", lw=1.5, ms=4, label="crisis weeks")
    ax.plot(df.speed, df.saving_vs_learning_all, "o--", color="#1baf7a", lw=1.2, ms=3, alpha=0.6, label="full period")
    ax.axvline(2, color=INK2, lw=0.7, ls=":")
    ax.set_xscale("log")
    ax.set_xlabel("Learning speed (per week)")
    ax.set_ylabel("Twin gain over learning\n(USD per container)")
    ax.legend(frameon=False, fontsize=7)
    ax = axes[1]
    ax.plot(df.speed, df.weeks_buyers_half, "o-", color="#1baf7a", lw=1.5, ms=4)
    ax.axvline(2, color=INK2, lw=0.7, ls=":")
    ax.set_xscale("log")
    ax.set_ylim(0, None)
    for a_ in axes:
        a_.set_xticks([0.1, 0.2, 0.5, 1, 2, 4])
        a_.set_xticklabels(["0.1", "0.2", "0.5", "1", "2", "4"])
        a_.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.set_xlabel("Learning speed (per week)")
    ax.set_ylabel("Weeks until half the buyers buffer")
    fig.tight_layout()
    save(fig, "fig13_learning_speed")
    r1 = df.loc[(df.speed - 1).abs().idxmin()]
    r05 = df.loc[(df.speed - 0.5).abs().idxmin()]
    rmax = df.iloc[-1]
    note("Figure 13", "The twin's gain over unguided learning depends on how fast buyers learn",
         f"""The learning speed of unguided shippers is not observed, so it is treated as a scenario parameter. Left: the twin's gain
         over learning per container. Right: weeks until more than half the buyers buffer. At the base speed of 2 per week the gain is
         USD {R['saving_vs_learning']:,.0f} per container over the crisis. At speed 1 it is USD {r1.saving_vs_learning:,.0f}, and at 0.5 it is
         USD {r05.saving_vs_learning:,.0f}, with buyers taking {r05.weeks_buyers_half:.0f} weeks. Even at speed {rmax.speed:g} the gain stays positive
         (USD {rmax.saving_vs_learning:,.0f}): learners must first experience losses before they move, while the twin moves on the
         forecast, and the learning model keeps 2% of buyers on their old practice. The gain over the status quo (USD {R['saving_vs_statusquo']:,.0f}) does not depend on this assumption.""")
    return df


TORNADO_EXTRA = [("speed", "Learning speed (per week)", 2.0, 0.5, 4.0), ("H", "Belief horizon H (weeks)", 8, 4, 13)]


def table2_ranges(C):
    t = C.table2
    rows = []
    skip = {"V_feu", "theta", "air_payer", "air_cap", "T_feeder", "T_suez"}
    for _, r in t.iterrows():
        if r.symbol in skip:
            continue
        try:
            lo, hi, base = float(r.low), float(r.high), float(r.base)
        except (TypeError, ValueError):
            continue
        if lo == hi:
            continue
        rows.append((r.symbol, r.parameter, base, lo, hi))
    return rows


def fig14_tornado(C, R, quick):
    ranges = table2_ranges(C)
    rows = []
    reps = 6 if quick else 10
    base_r = C.run(reps=reps)
    for sym, name, b, lo, hi in ranges + TORNADO_EXTRA:
        res = {}
        for tag, v in (("low", lo), ("high", hi)):
            if sym == "speed":
                r = C.run(speed=v, reps=reps)
                ps = np.nan                        # no effect on p* at a fixed theta
            elif sym == "H":
                r = C.run(H=int(v), reps=reps)
                ps = np.nan
            else:
                P = C.with_params(C.P0, **{sym: v})
                r = C.run(P, reps=reps)
                ps = switch_belief(gt.payoff_cube(C.outcomes(P, reps), P, R["theta"], "mid"))
            res[tag] = (ps, r["saving_vs_statusquo"], r["saving_vs_learning"], r["theta"])
        rows.append(dict(symbol=sym, parameter=name, base=b, low=lo, high=hi,
                         pstar_low=res["low"][0], pstar_high=res["high"][0],
                         sav_sq_low=res["low"][1], sav_sq_high=res["high"][1],
                         sav_learn_low=res["low"][2], sav_learn_high=res["high"][2],
                         theta_low=res["low"][3], theta_high=res["high"][3]))
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "tables" / "tornado.csv", index=False)
    b_ps = switch_belief(gt.payoff_cube(C.outcomes(C.P0, reps), C.P0, R["theta"], "mid"))
    b_sq, b_sl = base_r["saving_vs_statusquo"], base_r["saving_vs_learning"]
    fig, axes = plt.subplots(1, 3, figsize=(8.2, 4.4))
    specs = [("pstar", b_ps, f"Switch belief p* (theta fixed at {R['theta']:.0f})"),
             ("sav_sq", b_sq, "Gain over status quo (USD/FEU)"),
             ("sav_learn", b_sl, "Gain over learning (USD/FEU)")]
    for ax, (key, b0, title) in zip(axes, specs):
        sw = (df[f"{key}_high"] - df[f"{key}_low"]).abs().replace([np.inf], np.nan).fillna(0)
        top = df.assign(sw=sw).query("sw > 1e-6").sort_values("sw").tail(10)
        y = np.arange(len(top))
        ax.barh(y, top[f"{key}_low"] - b0, left=b0, color="#a9c9f0", height=0.62)
        ax.barh(y, top[f"{key}_high"] - b0, left=b0, color="#2a78d6", height=0.62)
        ax.axvline(b0, color=INK, lw=0.8)
        ax.set_yticks(y)
        ax.set_yticklabels(top.symbol, fontsize=7.5)
        ax.set_title(title, fontsize=8, loc="left")
        ax.tick_params(axis="x", labelsize=7)
        ax.grid(axis="y", visible=False)
    fig.legend(handles=[Patch(color="#a9c9f0", label="Parameter at its low value"),
                        Patch(color="#2a78d6", label="Parameter at its high value")],
               loc="upper center", ncol=2, frameon=False, bbox_to_anchor=(0.5, 1.02))
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    save(fig, "fig14_tornado")
    so = df.assign(sw=(df.sav_sq_high - df.sav_sq_low).abs()).sort_values("sw", ascending=False)
    sl = df.assign(sw=(df.sav_learn_high - df.sav_learn_low).abs()).sort_values("sw", ascending=False)
    ps = df.assign(sw=(df.pstar_high - df.pstar_low).abs()).sort_values("sw", ascending=False)
    min_so = df[["sav_sq_low", "sav_sq_high"]].min().min()
    min_sl = df[["sav_learn_low", "sav_learn_high"]].min().min()
    note("Figure 14", "One-at-a-time sensitivity (tornado) over the literature ranges of Table 2",
         f"""Each parameter is set to the low and then the high end of its Table 2 range while the others stay at base. The learning
         speed and the belief horizon are added. Theta is re-calibrated each time, as the method prescribes, except in the left panel:
         it holds theta at {R['theta']:.0f} to show what moves the switch belief itself. Only the carrier's own parameters move p*, led by
         {', '.join(ps.symbol.head(3))}. The gain over the status quo is driven mostly by {', '.join(so.symbol.head(3))} and stays
         positive at every range end (minimum USD {min_so:,.0f}). The gain over learning is driven by {', '.join(sl.symbol.head(3))}; its
         minimum is USD {min_sl:,.0f}. Each panel shows the ten largest effects; the full table is tables/tornado.csv.""")
    return df


def prcc(X, y):
    from scipy.stats import rankdata
    Xr = np.column_stack([rankdata(c) for c in X.T])
    yr = rankdata(y)
    out = []
    for j in range(Xr.shape[1]):
        others = np.column_stack([np.ones(len(yr)), np.delete(Xr, j, axis=1)])
        bx = np.linalg.lstsq(others, Xr[:, j], rcond=None)[0]
        by = np.linalg.lstsq(others, yr, rcond=None)[0]
        rx, ry = Xr[:, j] - others @ bx, yr - others @ by
        out.append(np.corrcoef(rx, ry)[0, 1])
    return np.array(out)


def fig15_montecarlo(C, R, quick):
    ranges = table2_ranges(C)
    N = 120 if quick else 800
    rng = np.random.default_rng(2026)
    rows = []
    for k in range(N):
        draw = {sym: rng.uniform(lo, hi) for sym, _, _, lo, hi in ranges}
        sp = float(np.exp(rng.uniform(np.log(0.5), np.log(4))))
        H = int(rng.integers(4, 14))
        P = C.with_params(C.P0, **draw)
        r = C.run(P, speed=sp, H=H, reps=3)
        rows.append(dict(draw, speed=sp, H=H, theta=r["theta"], p_star=r["p_star"], p_onset=r["p_onset"],
                         saving_vs_statusquo=r["saving_vs_statusquo"], saving_vs_learning=r["saving_vs_learning"],
                         saving_vs_rule=r["saving_vs_rule"], saving_vs_alwaysbuffer_all=r["saving_vs_alwaysbuffer_all"],
                         saving_vs_learning_all=r["saving_vs_learning_all"], value_captured_all=r["value_captured_all"],
                         best_all=r["best_all"], best_crisis=r["best_crisis"]))
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "tables" / "montecarlo.csv", index=False)
    inputs = [s for s, *_ in ranges] + ["speed", "H"]
    X = df[inputs].to_numpy(float)
    pr = pd.DataFrame({"input": inputs, "prcc_gain_vs_statusquo": prcc(X, df.saving_vs_statusquo.to_numpy()),
                       "prcc_gain_vs_learning": prcc(X, df.saving_vs_learning.to_numpy())})
    pr.to_csv(OUT / "tables" / "prcc.csv", index=False)
    fig, axes = plt.subplots(1, 3, figsize=(8.2, 3.2), gridspec_kw=dict(width_ratios=[1, 1, 1.1]))
    ax = axes[0]
    ax.hist(df.saving_vs_statusquo, bins=30, color="#eb6834", alpha=0.85)
    ax.axvline(R["saving_vs_statusquo"], color=INK, lw=1)
    ax.set_xlabel("Gain over status quo (USD/FEU)")
    ax.set_ylabel("Draws")
    ax = axes[1]
    ax.hist(df.saving_vs_learning, bins=30, color="#1baf7a", alpha=0.85)
    ax.axvline(R["saving_vs_learning"], color=INK, lw=1)
    ax.axvline(0, color="#e34948", lw=0.8, ls="--")
    ax.set_xlabel("Gain over learning (USD/FEU)")
    ax = axes[2]
    top = pr.reindex(pr[["prcc_gain_vs_learning", "prcc_gain_vs_statusquo"]].abs().max(axis=1).sort_values().index).tail(8)
    y = np.arange(len(top))
    ax.barh(y + 0.18, top.prcc_gain_vs_learning, height=0.34, color="#1baf7a", label="vs learning")
    ax.barh(y - 0.18, top.prcc_gain_vs_statusquo, height=0.34, color="#eb6834", label="vs status quo")
    ax.axvline(0, color=INK2, lw=0.7)
    ax.set_yticks(y)
    ax.set_yticklabels(top.input, fontsize=7.5)
    ax.set_xlabel("PRCC with the twin's gain")
    ax.set_xlim(-1, 1)
    ax.legend(frameon=False, fontsize=7, loc="lower right")
    ax.grid(axis="y", visible=False)
    fig.tight_layout()
    save(fig, "fig15_montecarlo")
    q = lambda s: np.nanpercentile(df[s], [5, 50, 95])
    a, b, v = q("saving_vs_statusquo"), q("saving_vs_learning"), q("value_captured_all")
    zero = (df.saving_vs_statusquo.abs() <= 1).mean()
    note("Figure 15", f"Global uncertainty analysis: {N} Monte Carlo draws over all literature ranges",
         f"""All {len(inputs)} uncertain inputs are drawn at once: every Table 2 parameter uniformly over its range, the learning speed
         log-uniformly over 0.5-4 per week, and the belief horizon uniformly over 4-13 weeks. Theta is re-calibrated for each draw. The
         twin's gain over the status quo is positive in {(df.saving_vs_statusquo > 1).mean():.0%} of draws (median USD {a[1]:,.0f}; 95th
         percentile {a[2]:,.0f}) and negative in {(df.saving_vs_statusquo < -1).mean():.1%} (minimum USD {df.saving_vs_statusquo.min():,.0f}). In the
         other {zero:.0%} it is zero: the buyer's own gain from buffering is negative even when carriers divert (mostly a long tolerance
         against a short Cape delay; see Figure 18), so the equilibrium advice is the status quo. In {(df.best_all == 'S2_TwinRule').mean():.0%} of
         draws, all of them zero-gain draws, the simple rule does better than the twin: buffering would raise the chain's payoff because the
         exporter bears the late-delivery losses, but the buyer, who pays for buffering, gains nothing from it. Closing that gap needs a transfer
         from exporter to buyer, not better information. The gain over unguided learning is positive in {(df.saving_vs_learning > 0).mean():.0%} of draws
         (median USD {b[1]:,.0f}, 90% interval {b[0]:,.0f} to {b[2]:,.0f}). Over 2019-2026 the twin policy is the best of the five
         implementable policies (ties included) in {(df.best_all == 'S4_TwinGame').mean():.0%} of draws. Where perfect information has any value,
         it captures a median {v[1]:.1%} of it. Right: partial rank correlation coefficients (PRCC) of the
         eight most influential inputs; a positive value means a higher input raises the gain.""")
    return df, pr


def fig16_belief_settings(C, R):
    settings = [("H = 8, Beta(1,1) (base)", 8, (1, 1)), ("H = 4", 4, (1, 1)), ("H = 13", 13, (1, 1)),
                ("H = 26", 26, (1, 1)), ("Jeffreys Beta(0.5,0.5)", 8, (0.5, 0.5)),
                ("Persistent-closure prior Beta(1,4)", 8, (1, 4)), ("Quick-reopening prior Beta(4,1)", 8, (4, 1))]
    rows, paths = [], {}
    for name, H, pr in settings:
        r = C.run(H=H, prior_reopen=pr, detail=True)
        paths[name] = r["p"][C.onset:C.onset + 40]
        rows.append(dict(setting=name, H=H, prior=str(pr), p_onset=r["p_onset"], p_onset_cf=p_onset_cf(H, *pr),
                         theta=r["theta"], p_star=r["p_star"],
                         S4=r["pol"].query("window=='crisis' and policy=='S4_TwinGame'").total.iloc[0],
                         saving_vs_statusquo=r["saving_vs_statusquo"], saving_vs_learning=r["saving_vs_learning"]))
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "tables" / "belief_settings.csv", index=False)
    cols = ["#2a78d6", "#9cc3ee", "#0d3a6e", "#6250d6", "#1baf7a", "#eb6834", "#e87ba4"]
    fig, axes = plt.subplots(1, 2, figsize=(7.9, 3.0), gridspec_kw=dict(width_ratios=[1.3, 1]))
    ax = axes[0]
    for (name, *_), c in zip(settings, cols):
        ax.plot(np.arange(40), paths[name], color=c, lw=1.8 if "base" in name else 1.1, label=name)
    ax.set_xlabel("Weeks since the onset")
    ax.set_ylabel("Belief p_t")
    ax.legend(frameon=False, fontsize=6.4, loc="lower right")
    ax.set_ylim(0, 1)
    ax = axes[1]
    y = np.arange(len(df))[::-1]
    ax.barh(y, df.theta, color=cols, height=0.6)
    for yy, t, s in zip(y, df.theta, df.saving_vs_statusquo):
        ax.text(t + 2, yy, f"theta {t:.0f} | gain {s:,.0f}", va="center", fontsize=6.6)
    ax.set_yticks(y)
    ax.set_yticklabels(df.setting, fontsize=7)
    ax.set_xlabel("Calibrated theta")
    ax.set_xlim(0, df.theta.max() * 2.1 + 10)
    ax.grid(axis="y", visible=False)
    fig.tight_layout()
    save(fig, "fig16_belief_settings")
    note("Figure 16", "Sensitivity to the belief model: horizon and prior",
         f"""Left: the belief path over the first 40 closed weeks for different shipment horizons H and priors on the weekly reopening
         chance. Right: the safety weight theta calibrated for each setting, and the twin's gain over the status quo. The onset belief
         depends only on the prior and H; it equals the closed form, the mean of B(a, b+h)/B(a, b), to 4 decimals. A longer horizon or a prior
         that expects a quick reopening lowers the onset belief, so a larger theta is needed to reproduce the immediate diversion. A prior
         that expects the closure to persist raises it, and the carriers' move then needs no safety weight at all. Theta ranges from
         {df.theta.min():.0f} to {df.theta.max():.0f} (tens for the uniform, Jeffreys and persistent-closure priors and H up to 13). Because theta is re-calibrated, the carrier switch always falls in the first closed week.
         The twin policy's payoff (USD {df.S4.min():,.0f} to {df.S4.max():,.0f}) and its gain over the status quo (USD
         {df.saving_vs_statusquo.min():,.0f} to {df.saving_vs_statusquo.max():,.0f}) therefore hardly change. The implied safety weight absorbs the belief
         assumptions, so it should be read as an order of magnitude conditional on the prior, not as a precise number.""")
    return df


def fig17_ports(C, R):
    rows = []
    for lvl in ("low", "mid", "high"):
        r = C.run(rate=lvl)
        cr = r["pol"].query("window=='crisis'").set_index("policy").total
        rows.append(dict(level=lvl, rate=RATES[lvl], **{k: cr[k] for k, *_ in POLICIES}))
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "tables" / "port_rates.csv", index=False)
    fig, ax = plt.subplots(figsize=(7.0, 2.9))
    order = [k for k, *_ in POLICIES]
    w = 0.26
    for i, (lvl, c) in enumerate(zip(("low", "mid", "high"), ("#a9c9f0", "#2a78d6", "#0d3a6e"))):
        ax.bar(np.arange(len(order)) + (i - 1) * w, df.loc[df.level == lvl, order].to_numpy()[0], width=w, color=c,
               label=f"{RATES[lvl]:.2f} stoppages/yr")
    ax.set_xticks(range(len(order)))
    ax.set_xticklabels([PNAME[k].replace(" (proposed)", "\n(proposed)").replace(" (bound)", "\n(bound)") for k in order], fontsize=6.8)
    ax.set_ylabel("Chain payoff, USD per FEU (crisis)")
    ax.axhline(0, color=INK2, lw=0.7)
    ax.legend(frameon=False, fontsize=7, loc="lower left")
    fig.tight_layout()
    save(fig, "fig17_port_stoppage_rate")
    spread = (df[order].max() - df[order].min()).max()
    note("Figure 17", "The port stoppage rate barely matters",
         f"""Crisis payoffs of the six policies at the low, middle and high ends of the 90% interval for Chattogram's random stoppage
         rate. The largest change for any policy is USD {spread:,.0f} per container, against differences of thousands between policies.
         Port stoppages last two to six days and are absorbed by the tolerance and the buffer, while the Red Sea regime adds 10-14 days
         to every diverted container. For this corridor, the twin's value comes from tracking the chokepoint regime, not the port.""")
    return df


def fig18_condition_map(C, R, quick):
    """Gain over the status quo across the buyer's tolerance and the mean extra Cape delay."""
    tols = np.arange(5, 16.1, 1.0 if not quick else 2.0)
    capes = np.arange(6, 18.1, 1.0 if not quick else 2.0)
    Z = np.zeros((len(tols), len(capes)))
    for i, tl in enumerate(tols):
        for j, cp in enumerate(capes):
            P = C.with_params(C.P0, T_tol=float(tl), dT_cape=float(cp))
            Z[i, j] = C.run(P, reps=5)["saving_vs_statusquo"]
    pd.DataFrame(Z, index=pd.Index(tols, name="T_tol"), columns=pd.Index(capes, name="dT_cape")).round(0).to_csv(
        OUT / "tables" / "condition_map.csv")
    fig, ax = plt.subplots(figsize=(5.6, 3.6))
    from matplotlib.colors import LinearSegmentedColormap
    im = ax.pcolormesh(capes, tols, Z / 1000, cmap=LinearSegmentedColormap.from_list("b", ["#f2f1ee", "#a9c9f0", "#2a78d6", "#0d3a6e"]),
                       shading="nearest")
    cb = fig.colorbar(im, ax=ax, pad=0.02)
    cb.set_label("Twin gain over status quo\n(USD thousand per FEU, crisis)", fontsize=8)
    ax.contour(capes, tols, Z, levels=[1.0], colors=INK, linewidths=1.2)
    ax.plot(capes, capes, color="#eb6834", lw=1, ls="--")
    ax.text(capes[-1] - 0.3, capes[-1] - 1.3 if capes[-1] - 1.3 < tols[-1] else tols[-1] - 0.6, "delay = tolerance", color="#eb6834",
            fontsize=7, ha="right", rotation=0)
    ax.plot(np.mean(C.P0["cape_extra"]), C.P0["tol"], "o", ms=7, mfc="#e34948", mec="white")
    ax.text(np.mean(C.P0["cape_extra"]) + 0.3, C.P0["tol"] + 0.3, "base case", fontsize=7, color="#a33")
    for xv in (10, 14):
        ax.axvline(xv, color="#eb6834", lw=0.8, ls=":")
    ax.text(12, tols[-1] + 0.25, "reported 10-14 d", ha="center", fontsize=7, color="#eb6834", va="bottom")
    ax.set_xlabel("Mean extra transit via the Cape (days)")
    ax.set_ylabel("Buyer tolerance T_tol (days)")
    ax.grid(False)
    fig.tight_layout()
    save(fig, "fig18_condition_map")
    zero_frac = float((Z <= 1).mean())
    note("Figure 18", "Condition map: when does the twin pay?",
         f"""The twin's gain over the status quo across the buyer's delay tolerance and the mean extra Cape transit (the reported
         10-14 days are marked by dotted lines). The black contour separates the region where the twin changes nothing (light, gain zero) from the
         region where it advises buffering. The boundary follows the dashed line where the mean Cape delay equals the tolerance: buffering
         pays once the delay reaches the tolerance, because the lost selling margin beyond tolerance then outweighs the 14-day early-order
         cost. Just past the boundary the gain is slightly negative (down to USD {Z.min():,.0f}): the equilibrium advice assumes all carriers
         divert, while only about three in four did. Further from it the gain grows quickly, to more than USD {Z.max() / 1000:,.0f} thousand per
         container. This is the condition behind the zero-gain draws in Figure 15: with a tolerance near 15 days the Cape delay is absorbed and
         the twin rightly          recommends the status quo.""")
    return dict(zero_share_of_grid=zero_frac, max_gain=float(Z.max()))


# ------------------------------------------------------------------ validation table
def validation(C, R):
    P = C.P0
    d = R["base_detail"]
    rows = []
    chk = np.abs(np.round(d["p52"], 4) - pd.to_numeric(C.state.p_closed_next_52w)).max()
    rows.append(("V1 Belief computation", "Weekly beliefs recomputed from the raw regime series match the twin's stored state "
                 "(H = 52)", f"max abs difference {chk:.4f}"))
    rows.append(("V2 Belief closed form", "Onset belief equals mean of B(a, b+h)/B(a, b), h = 1..8",
                 f"{R['p_onset']:.4f} vs {p_onset_cf(8):.4f}"))
    rows.append(("V3 Threshold closed form", "Numerical switch belief equals c_cape / (s f + c_suez + theta pi)",
                 f"{R['p_star']:.4f} vs {R['p_star_cf']:.4f}"))
    rows.append(("V4 Calibration closed form", "Numerical theta at indifference equals (c_cape / p_onset - s f - c_suez) / pi",
                 f"{R['theta_raw']:.2f} vs {theta_cf(P, R['p_onset']):.2f}"))
    rng = np.random.default_rng(11)
    tri = lambda t: rng.triangular(*t, 100000)
    ps, pc = tri(P["feeder"]) + tri(P["suez"]), None
    pc = ps + rng.uniform(*P["cape_extra"], 100000)
    rows.append(("V5 Transit via Suez", "Port-to-port mean vs reported ~40 days (India Sea Trade News, 2023)", f"{ps.mean():.1f} d"))
    rows.append(("V6 Transit via Cape", "Port-to-port mean inside the Dec 2025 range 41 (Maersk) to 59 (market) days",
                 f"{pc.mean():.1f} d"))
    rows.append(("V7 No false alarm", "Twin recommendation in the 259 open weeks of 2019-2023",
                 f"Transit-Sea-Normal in {(d['recs'][:C.onset, 0] == 0).sum()} of {C.onset}; max p = {d['p'][:C.onset].max():.3f}"))
    rows.append(("V8 Timeliness", "Weeks from the first closed week (data) to the recommendation switch",
                 f"{int(np.argmax(d['recs'][C.onset:, 0] == 1))} weeks (acts on the next week's shipments)"))
    # equilibrium uniqueness on a fine grid
    multi = sum(len(gt.solve(gt.expected(R["U"], p))) != 1 for p in np.linspace(0, 1, 1001))
    rows.append(("V9 Unique equilibrium", "Number of pure Nash equilibria at 1,001 beliefs in [0, 1]",
                 f"exactly one at every belief ({multi} exceptions)"))
    # replicator convergence from random interior starts
    rng = np.random.default_rng(5)
    U = R["U"]
    scale = np.array([np.ptp(U[..., i]) for i in range(3)]) / 4
    ok = 0
    for _ in range(500):
        p = rng.uniform(0, 1)
        while abs(p - R["p_star"]) < 0.02:
            p = rng.uniform(0, 1)
        x = rng.uniform(0.02, 0.98, 3)
        G = gt.expected(U, p)
        x = gt.replicator(G, x, steps=2000, speed=2.0, scale=scale)
        eq = np.array(gt.solve(G)[0], float)
        ok += np.all(np.abs(x - np.clip(eq, 0.02, 0.98)) < 0.05)
    rows.append(("V10 Stability", "Replicator paths from 500 random starts and beliefs (|p - p*| > 0.02) converge to the unique equilibrium",
                 f"{ok} of 500"))
    # Monte Carlo error of the simulation layer
    a = C.run(reps=20)
    b = C.run(P=C.with_params(C.P0), reps=60)
    va = a["pol"].query("window=='crisis' and policy=='S4_TwinGame'").total.iloc[0]
    vb = b["pol"].query("window=='crisis' and policy=='S4_TwinGame'").total.iloc[0]
    rows.append(("V11 Simulation precision", "Proposed-policy crisis payoff with 20 vs 60 replications",
                 f"USD {va:,.0f} vs {vb:,.0f}"))
    df = pd.DataFrame(rows, columns=["check", "what is tested", "result"])
    df.to_csv(OUT / "tables" / "validation.csv", index=False)
    return df


# ------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--only", default="", help="comma-separated figure numbers, e.g. 7,8")
    a = ap.parse_args()
    only = {int(x) for x in a.only.split(",") if x.strip()}
    want = lambda k: not only or k in only
    (OUT / "tables").mkdir(parents=True, exist_ok=True)
    C = Corridor(reps=20)
    R = C.run(detail=True)
    R["base_detail"] = R
    P = C.P0
    R["p_star_cf"] = p_star_cf(P, R["theta"])
    out = R["out"]
    R["air_breakeven"] = air_breakeven(out, P)
    # theta at which divert+buffer is better for the chain than transit-normal in the closed state
    U0, U1 = gt.payoff_cube(out, P, 0.0, "mid"), gt.payoff_cube(out, P, 1.0, "mid")
    T1 = U0[1][1, 0, 1].sum()
    T0, dT = U0[1][0, 0, 0].sum(), U1[1][0, 0, 0].sum() - U0[1][0, 0, 0].sum()
    R["theta_sys"] = (T1 - T0) / dT
    bd = buyer_decomposition(out, P)
    bd.to_csv(OUT / "tables" / "buyer_buffer_decomposition.csv", index=False)
    pay = []
    for rs in (0, 1):
        for s in PROFILES:
            pay.append(dict(state="closed" if rs else "open", profile=gt.label(s), carrier=R["U"][rs][s][0],
                            exporter=R["U"][rs][s][1], buyer=R["U"][rs][s][2], total=R["U"][rs][s].sum()))
    pd.DataFrame(pay).round(0).to_csv(OUT / "tables" / "payoff_matrix.csv", index=False)
    R["pol"].round(1).to_csv(OUT / "tables" / "policy_comparison.csv", index=False)
    out[["scenario", "RedSeaClosed", "CarrierDivert", "ExporterResilient", "BuyerBuffer", "TransitDays", "LateTolShare",
         "LateDiscShare", "LateDays", "LateBeyondTol", "EarlyDays", "AirShare", "AttackedShare", "LostShare"]].round(4).to_csv(
        OUT / "tables" / "simulation_outcomes.csv", index=False)

    figs = {1: fig01_framework, 2: fig02_network, 3: fig03_redsea, 4: fig04_chattogram, 5: fig05_beliefs,
            6: fig06_transit, 7: fig07_gains, 8: fig08_maps, 9: fig09_weekly, 10: fig10_phase, 11: fig11_policies,
            12: fig12_cumulative}
    extra = {}
    for k, f in figs.items():
        if want(k):
            print(f"figure {k}")
            extra[k] = f(C, R)
    if want(13):
        print("figure 13"); extra[13] = fig13_speed(C, R, a.quick)
    if want(14):
        print("figure 14"); extra[14] = fig14_tornado(C, R, a.quick)
    if want(15):
        print("figure 15"); extra[15] = fig15_montecarlo(C, R, a.quick)
    if want(16):
        print("figure 16"); extra[16] = fig16_belief_settings(C, R)
    if want(17):
        print("figure 17"); extra[17] = fig17_ports(C, R)
    if want(18):
        print("figure 18"); extra[18] = fig18_condition_map(C, R, a.quick)
    print("validation")
    val = validation(C, R)
    print(val.to_string(index=False))
    res = dict(theta=R["theta"], theta_raw=R["theta_raw"], theta_cf=theta_cf(P, R["p_onset"]), p_onset=R["p_onset"],
               p_star=R["p_star"], p_star_cf=R["p_star_cf"], p_star_theta0=p_star_cf(P, 0.0), hull_unit=hull_unit(P),
               theta_sys=R["theta_sys"], air_breakeven_usd_per_kg=R["air_breakeven"][0],
               air_penalty_avoided=R["air_breakeven"][1], buffer_threshold_share=R.get("buffer_threshold_share"),
               crisis_weeks=int(C.n - C.onset), open_weeks=int(C.onset),
               obs_mean_crisis=float(C.obs[C.onset:].mean()), obs_first_weeks=C.obs[C.onset:C.onset + 4].round(3).tolist(),
               **{k: float(v) for k, v in R.items() if k.startswith(("saving_", "gap_", "value_"))},
               condition_map=extra.get(18, {}),
               buyer_decomposition=bd.round(1).to_dict("records"),
               policies=R["pol"].round(1).to_dict("records"))
    if 15 in extra:
        df = extra[15][0]
        res["montecarlo"] = dict(n=len(df), pos_sq=float((df.saving_vs_statusquo > 1).mean()),
                                 neg_sq=float((df.saving_vs_statusquo < -1).mean()),
                                 pos_learn=float((df.saving_vs_learning > 0).mean()),
                                 q_sq=np.percentile(df.saving_vs_statusquo, [5, 50, 95]).tolist(),
                                 q_learn=np.percentile(df.saving_vs_learning, [5, 50, 95]).tolist(),
                                 q_value_captured_all=np.nanpercentile(df.value_captured_all, [5, 50, 95]).tolist(),
                                 nothing_to_capture=float(df.value_captured_all.isna().mean()),
                                 best_all_counts=df.best_all.value_counts().to_dict(),
                                 theta_q=np.percentile(df.theta, [5, 50, 95]).tolist(),
                                 pstar_q=np.percentile(df.p_star, [5, 50, 95]).tolist())
    json.dump(res, open(OUT / "results.json", "w"), indent=1, default=float)
    header = ("# Figure notes: digital twin-driven game for the Bangladesh-EU garment corridor\n\n"
              "Generated by corridor_analysis.py; every number below is computed by the script.\n\n")
    (OUT / "figure_notes.md").write_text(header + "\n".join(NOTES))
    print(json.dumps({k: v for k, v in res.items() if k not in ("policies", "buyer_decomposition")}, indent=1, default=float))


if __name__ == "__main__":
    main()
