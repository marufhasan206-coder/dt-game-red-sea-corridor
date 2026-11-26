"""
game_twin.py - the game module of the export-corridor digital twin (conference version).

Three players decide each week, for the containers shipped that week:
    Carrier   T = transit Suez         D = divert via the Cape of Good Hope
    Exporter  S = sea only             A = standby air (fly when the foreseen delay > tolerance)
    Buyer     N = normal lead time     B = buffer (order 14 days earlier)

Pipeline (each step is one function below):
  1. beliefs()      weekly probability that the Red Sea is closed over the next H weeks
                    (Bayesian Beta posteriors on the weekly regime from PortWatch)
  2. simulate()     outcomes of every strategy profile in each Red Sea state. This is a Python copy
                    of the SIMIO what-if logic; pass --outcomes simio_results.csv to use SIMIO instead
  3. payoffs()      USD per container for each player, priced with Table 2 (literature_parameters.csv)
  4. solve()        expected payoffs at belief p -> best responses, pure Nash equilibria
     replicator()   three-population replicator dynamics (how players would learn without the twin)
  5. calibrate()    carrier safety weight theta: the carrier diverts in the first closed week
  6. weekly loop    the twin's recommendation each week and the realised cost of six policies
                    over the 2023-2026 crisis

Run:  python game_twin.py             (reads files next to the script, writes ./game_outputs)
      python game_twin.py --help
Needs: numpy, pandas, matplotlib.
"""
import argparse
import json
from itertools import product
from math import exp, lgamma
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
PROFILES = list(product((0, 1), repeat=3))           # (carrier, exporter, buyer), 1 = cautious move
NAMES = {"C": ("Transit", "Divert"), "E": ("Sea only", "Standby air"), "B": ("Normal", "Buffer")}
PLAYERS = ("C", "E", "B")


def label(p):
    return "".join(f"{k}{v}" for k, v in zip(PLAYERS, p))          # e.g. C1E0B1


# ------------------------------------------------------------------ inputs
def find(name, folders):
    for f in folders:
        hits = sorted(Path(f).glob(f"**/*{name}"))
        if hits:
            return hits[0]
    raise SystemExit(f"Cannot find {name} in {', '.join(map(str, folders))}")


def load_params(path):
    lit = pd.read_csv(path)
    P = {}
    for _, r in lit.iterrows():
        try:
            P[r["symbol"]] = float(r["base"])
        except (TypeError, ValueError):
            pass
    P["V"] = P["v_kg"] * P["q_feu"]                                   # FOB value per container
    # SIMIO-side values (SIM_Inputs); the three marked * are assumptions
    P.update(T_plan=46.0, tol=P["T_tol"], disc=15.0, buf=P["k_buf"], cape_extra=(10.0, 14.0),
             truck=(1, 1.5, 3), dwell=(2, 4, 7), feeder=(15, 20, 24), suez=(16, 20, 25),
             air_days=3.0, attack_delay=(2.0, 7.0),
             stop_days=(2, 3, 5, 6), stop_p=(8 / 11, 1 / 11, 1 / 11, 1 / 11))
    return P


# ------------------------------------------------------------------ 1. beliefs
def _beta(x, y):
    return exp(lgamma(x) + lgamma(y) - lgamma(x + y))


_CHAIN_CACHE = {}


def _open_to_closed(a, b, ar, br, hs, n=120):
    """E[P(closed h weeks on | open now)] for a two-state Markov chain whose weekly closing chance eta ~ Beta(a, b)
    and reopening chance rho ~ Beta(ar, br), averaged over hs. P = eta/(eta+rho) * (1 - (1-eta-rho)^h).
    Expectation by equal-probability quantile nodes (deterministic)."""
    key = (a, b, ar, br, tuple(hs), n)
    if key not in _CHAIN_CACHE:
        from scipy.stats import beta as _B
        q = (np.arange(n) + 0.5) / n
        eta = _B.ppf(q, a, b)[:, None]
        rho = _B.ppf(q, ar, br)[None, :]
        s_ = eta + rho
        vals = []
        for h in hs:
            f = np.where(s_ > 1e-12, eta * (1 - (1 - s_) ** h) / np.maximum(s_, 1e-12), eta * h)
            vals.append(f.mean())
        _CHAIN_CACHE[key] = float(np.mean(vals))
    return _CHAIN_CACHE[key]


def beliefs(closed, H=8, prior_close=(1, 52), prior_reopen=(1, 1), point=False, reset_on_reopen=True,
            chain_open=False):
    """Expected share of the next H weeks with the Red Sea closed, using only data up to each week.
    Closed now: reopening chance q ~ Beta(1 + reopenings, 1 + closed-to-closed), P(still closed h
    weeks on) = E[(1-q)^h]. Open now: closing chance a ~ Beta(1 + closures, 52 + open-to-open),
    P(closed by week h) = 1 - E[(1-a)^h] (chance of at least one closure), or, with chain_open=True, the
    probability of being closed h weeks on in the two-state chain (a closure may also end before week h).
    Same default formulas as build_simio_inputs.py (H = 52 there)."""
    out, oo, oc, co, cc, prev = [], 0, 0, 0, 0, None
    for s in closed:
        if prev is not None:
            oo += prev == 0 and s == 0
            oc += prev == 0 and s == 1
            co += prev == 1 and s == 0
            cc += prev == 1 and s == 1
            if reset_on_reopen and prev == 1 and s == 0:
                oo, oc = 0, 1          # after a reopening the open-week counts restart from the prior plus this closure
        prev = s
        hs = [H] if point else range(1, H + 1)        # point=True: probability of being closed exactly H weeks on
        if s == 1:
            a, b = prior_reopen[0] + co, prior_reopen[1] + cc
            out.append(np.mean([_beta(a, b + h) / _beta(a, b) for h in hs]))
        elif chain_open:
            out.append(_open_to_closed(prior_close[0] + oc, prior_close[1] + oo,
                                       prior_reopen[0] + co, prior_reopen[1] + cc, list(hs)))
        else:
            a, b = prior_close[0] + oc, prior_close[1] + oo
            out.append(1 - np.mean([_beta(a, b + h) / _beta(a, b) for h in hs]))
    return np.array(out)


# ------------------------------------------------------------------ 2. outcomes
def simulate(c, e, b, rs, rate, P, reps=20, n=2868, seed=7):
    """Python copy of the SIMIO what-if logic for one profile. The same seed for every profile gives
    common random numbers. Returns per-container averages (the SIMIO responses + LateBeyondTol)."""
    rng = np.random.default_rng(seed)
    tri = lambda lo_mo_hi, size: rng.triangular(*lo_mo_hi, size)
    rows = []
    for _ in range(reps):
        # random Chattogram stoppages: Poisson arrivals, empirical durations, chained if overlapping
        k = rng.poisson(rate * (n + 120) / 365)
        st = np.sort(rng.uniform(0, n + 120, k))
        du = rng.choice(P["stop_days"], size=k, p=P["stop_p"])
        ends, until = np.empty(k), 0.0
        for i in range(k):
            until = max(until, st[i]) + du[i]
            ends[i] = until

        def pdu(x):                                 # PortDownUntil as the model holds it at time x
            i = np.searchsorted(st, x, side="right") - 1
            return np.where(i >= 0, ends[np.clip(i, 0, None)] if k else 0.0, 0.0)

        t = np.arange(n, dtype=float)
        # draw everything for every container so all profiles share the same random numbers
        truck, dwell, feeder, suez = (tri(P[k_], n) for k_ in ("truck", "dwell", "feeder", "suez"))
        cape_x = rng.uniform(*P["cape_extra"], n)
        u_att, u_sev = rng.random(n), rng.random(n)
        att_delay = rng.uniform(*P["attack_delay"], n)

        due = t + P["T_plan"] + P["buf"] * b
        foresee = np.maximum(0, pdu(t) - t) + np.mean(P["cape_extra"]) * c - P["buf"] * b
        air = (e == 1) & (foresee > P["tol"])
        rel = t + truck + dwell
        rel = rel + np.maximum(0, pdu(rel) - rel)
        hub = rel + feeder
        cape = np.full(n, c == 1)
        attacked = (~cape) & (rs == 1) & (u_att < P["p_attack"]) & ~air
        lost = attacked & (u_sev < P["p_severe"])
        arr = hub + suez + np.where(cape, cape_x, 0) + np.where(attacked & ~lost, att_delay, 0)
        arr = np.where(air, np.maximum(t + P["air_days"], due), arr)
        late = arr - due
        d = ~lost
        nd = d.sum()
        rows.append(dict(
            Delivered=nd, TransitDays=(arr - t)[d].mean(),
            LateTolShare=(late[d] > P["tol"]).mean(), LateDiscShare=(late[d] > P["disc"]).mean(),
            LateDays=np.maximum(0, late[d]).mean(), LateBeyondTol=np.maximum(0, late[d] - P["tol"]).mean(),
            BeyondTolOver15=(np.maximum(0, late[d] - P["tol"]) * (late[d] > P["disc"])).mean(),
            EarlyDays=np.maximum(0, -late[d]).mean(), AirShare=air[d].mean(), CapeShare=(cape & ~air)[d].mean(),
            AttackedShare=attacked.mean(), LostShare=lost.mean(), Stoppages=k))
    return pd.DataFrame(rows).mean().to_dict()


def outcome_table(P, rates, reps):
    rows = []
    for rs in (0, 1):
        for lvl, rate in rates.items():
            for c, e, b in PROFILES:
                o = simulate(c, e, b, rs, rate, P, reps=reps)
                rows.append(dict(scenario=f"RS{rs}_{lvl}_{label((c, e, b))}", RedSeaClosed=rs,
                                 PortStoppageRatePerYear=rate, CarrierDivert=c, ExporterResilient=e,
                                 BuyerBuffer=b, **o))
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ 3. payoffs
def payoffs(o, c, e, b, rs, P, theta):
    """USD per container (FEU) for carrier, exporter, buyer. Freight is paid by the buyer (FOB);
    air by the exporter; the late discount is a transfer from exporter to buyer."""
    V, sea = P["V"], 1 - o["AirShare"]
    surcharge = P["s_detour"] if (c == 1 and rs == 1) else 0.0     # charged only for a crisis detour
    freight = P["f_pre"] * (1 + surcharge)
    route = P["c_cape"] if c == 1 else (P["c_suez"] if rs == 1 else 0.0)
    # expected hull loss per FEU: attack probability x severe share x hull value per FEU. The expected
    # attack rate is used (not the simulated attack count) so the carrier's payoff carries no sampling
    # noise and matches the closed-form threshold p* = c_cape / (s f + c_suez + theta * p_att p_sev H / n)
    attacked = P["p_attack"] * sea if (c == 0 and rs == 1) else 0.0
    hull_risk = attacked * P["p_severe"] * P["H_hull"] / P["n_feu"]
    u_c = sea * (freight - route) - theta * hull_risk

    air_rate = P["a_peak"] if rs == 1 else P["a_norm"]
    # a container more than 15 days late is cancelled with probability p_cancel (exporter recovers r of
    # its value) and otherwise delivered with the discount d; the discount is paid only on delivered units
    pc = P["p_cancel"]
    penalty = (1 - pc) * P["d_late"] * V + pc * (1 - P["r_salv"]) * V          # per container late > 15 d
    u_e = -(P["e_fee"] * V if e else 0) - o["AirShare"] * air_rate * P["q_feu"] - o["LateDiscShare"] * penalty

    # lost contribution per day late: retail price net of VAT and variable selling costs, minus FOB
    mu = P["m_retail"] * (1 - P.get("omega", 0.0)) / (1 + P.get("vat", 0.0)) - 1
    margin_day = mu * V / P["L_season"]
    # lost selling D counts delivered units only: cancelled units leave D, and their lost margin is ignored
    # (conservative: it understates the buyer's gain from buffering)
    D = o["LateBeyondTol"] - pc * o.get("BeyondTolOver15", 0.0)
    u_b = (-sea * freight - margin_day * D - P["h"] * V * o["EarlyDays"] / 365
           - (P["e_early"] * V * P["buf"] / 7 if b else 0) + o["LateDiscShare"] * (1 - pc) * P["d_late"] * V)
    return np.array([u_c, u_e, u_b])


def payoff_cube(out, P, theta, rate_level):
    """U[rs][c, e, b, player] for one port-rate level."""
    U = np.zeros((2, 2, 2, 2, 3))
    for _, r in out[out.scenario.str.contains(f"_{rate_level}_")].iterrows():
        rs, c, e, b = int(r.RedSeaClosed), int(r.CarrierDivert), int(r.ExporterResilient), int(r.BuyerBuffer)
        U[rs, c, e, b] = payoffs(r, c, e, b, rs, P, theta)
    return U


# ------------------------------------------------------------------ 4. the game
def expected(U, p):
    return (1 - p) * U[0] + p * U[1]                                # [c, e, b, player]


def solve(G):
    """Best responses and pure Nash equilibria of the 2x2x2 game G[c, e, b, player]."""
    eq = []
    for s in PROFILES:
        ok = True
        for i in range(3):
            alt = list(s)
            alt[i] = 1 - s[i]
            if G[tuple(alt)][i] > G[s][i] + 1e-9:
                ok = False
        if ok:
            eq.append(s)
    return eq


def gains(G, x):
    """Payoff gain of the cautious move for each player when the others mix with shares x."""
    out = []
    for i in range(3):
        g = 0.0
        for s in PROFILES:
            if s[i] != 1:
                continue
            w = np.prod([x[j] if s[j] else 1 - x[j] for j in range(3) if j != i])
            alt = list(s)
            alt[i] = 0
            g += w * (G[s][i] - G[tuple(alt)][i])
        out.append(g)
    return np.array(out)


def replicator(G, x0, steps=1, speed=2.0, scale=None, floor=0.02):
    """Discrete three-population replicator dynamics (one step per week): each population moves
    towards the move that pays more, faster the larger the gain relative to its payoff scale.
    `floor` keeps 2% of each population trying the other move, so a population that has
    abandoned a move can still rediscover it when conditions change."""
    x = np.array(x0, float)
    scale = np.ones(3) if scale is None else scale
    for _ in range(steps):
        x = np.clip(x + speed * x * (1 - x) * np.tanh(gains(G, x) / scale), floor, 1 - floor)
    return x


# ------------------------------------------------------------------ 5. calibration
def calibrate_theta(U0, p_onset):
    """Smallest safety weight theta at which diverting pays for the carrier at the twin's belief in
    the first closed week (carriers diverted within days in Dec 2023)."""
    base = expected(U0(0.0), p_onset)
    dgain = gains(base, np.array([0.5, 0.0, 0.0]))[0]                      # divert minus transit
    unit = gains(expected(U0(1.0), p_onset), np.array([0.5, 0.0, 0.0]))[0] - dgain   # per unit theta
    return max(0.0, -dgain / unit) if unit > 0 else 0.0


# ------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default=str(HERE), help="folder holding the twin files (searched recursively)")
    ap.add_argument("--out", default=str(HERE / "game_outputs"))
    ap.add_argument("--outcomes", default="", help="SIMIO results CSV to use instead of the Python copy")
    ap.add_argument("--horizon", type=int, default=8, help="shipment horizon for beliefs, weeks")
    ap.add_argument("--reps", type=int, default=20)
    ap.add_argument("--speed", type=float, default=2.0, help="replicator learning speed per week (assumption)")
    ap.add_argument("--no-plots", action="store_true")
    a = ap.parse_args()
    out_dir = Path(a.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    folders = [Path(a.data), HERE, HERE.parent]

    P = load_params(find("literature_parameters.csv", folders))
    feed = pd.read_csv(find("weekly_feed.csv", folders), parse_dates=["week_ending", "available_from"])
    state = pd.read_csv(find("twin_weekly_state.csv", folders), parse_dates=["week_ending"])

    # 1. beliefs
    closed = feed.redsea_closed.astype(int).to_numpy()
    wk = pd.DataFrame({"week_ending": feed.week_ending, "available_from": feed.available_from,
                       "redsea_closed": closed})
    wk["p_ship"] = beliefs(closed, H=a.horizon)
    wk["p_52w"] = beliefs(closed, H=52)
    check = np.abs(wk.p_52w.round(4) - pd.to_numeric(state.p_closed_next_52w)).max()
    lo = pd.to_numeric(state.diversion_share_low, errors="coerce")
    hi = pd.to_numeric(state.diversion_share_high, errors="coerce")
    wk["observed_divert"] = np.where(closed == 1, ((lo + hi) / 2).fillna(0), 0.0)

    # 2. outcomes
    rates = {"low": 0.782, "mid": 1.401, "high": 2.051}
    if a.outcomes:
        out = pd.read_csv(a.outcomes)
        if "LateBeyondTol" not in out:
            raise SystemExit("SIMIO results need a LateBeyondTol response: SumLateBeyondTol / Math.Max(1, NDelivered)")
        src = f"SIMIO ({a.outcomes})"
    else:
        out = outcome_table(P, rates, a.reps)
        src = f"Python copy of the SIMIO logic, {a.reps} replications x 2,868 containers"
    out.to_csv(out_dir / "outcomes.csv", index=False)

    # 3-5. payoffs, calibration
    cube = lambda th: payoff_cube(out, P, th, "mid")
    onset = int(np.argmax(closed == 1))
    p_onset = float(wk.p_ship.iloc[onset])
    theta = calibrate_theta(cube, p_onset)
    theta = float(np.ceil(theta * 1.02))                     # just above indifference
    U = cube(theta)

    pay_rows = []
    for rs in (0, 1):
        for s in PROFILES:
            pay_rows.append(dict(state="closed" if rs else "open", profile=label(s),
                                 carrier=U[rs][s][0], exporter=U[rs][s][1], buyer=U[rs][s][2],
                                 total=U[rs][s].sum()))
    pay = pd.DataFrame(pay_rows)
    pay.to_csv(out_dir / "payoffs_mid_rate.csv", index=False)

    grid = np.round(np.linspace(0, 1, 101), 2)
    eq_rows = []
    for p in grid:
        G = expected(U, p)
        eqs = solve(G)
        best = max(PROFILES, key=lambda s: G[s].sum())
        eq_rows.append(dict(p=p, equilibria=" ".join(label(s) for s in eqs),
                            system_optimum=label(best),
                            divert_gain=gains(G, [0.5, 0, 0])[0], buffer_gain_if_divert=gains(G, [1, 0, 0])[2],
                            buffer_gain_if_transit=gains(G, [0, 0, 0])[2],
                            air_gain_if_divert_no_buffer=gains(G, [1, 0, 0])[1]))
    eqdf = pd.DataFrame(eq_rows)
    eqdf.to_csv(out_dir / "equilibrium_vs_belief.csv", index=False)
    switch_c = float(eqdf.loc[eqdf.divert_gain > 0, "p"].min())

    # 6. weekly loop: the twin's recommendation and how players would learn without it
    scale = np.array([np.ptp(U[..., i]) for i in range(3)]) / 4
    x = np.array([0.02, 0.02, 0.02])                          # almost nobody cautious before the crisis
    recs, learn = [], []
    for w in range(len(wk)):
        G = expected(U, wk.p_ship.iloc[w])
        eqs = solve(G)
        recs.append(label(eqs[0]) if eqs else "none")
        x = replicator(G, x, steps=1, speed=a.speed, scale=scale)
        learn.append(x.copy())
    wk["twin_recommendation"] = recs
    wk[["learn_divert", "learn_air", "learn_buffer"]] = np.array(learn)
    # twin rule without the game (SIM_Decisions): divert once closed, buffer once p_52w > 0.5
    wk["rule"] = [label((int(c), 0, int(p > 0.5))) for c, p in zip(closed, wk.p_52w)]

    # realised payoff of each policy, week by week, in the state that actually happened
    def realised(shares, rs):
        x_ = np.array(shares, float)
        tot = np.zeros(3)
        for s in PROFILES:
            w_ = np.prod([x_[j] if s[j] else 1 - x_[j] for j in range(3)])
            tot += w_ * U[rs][s]
        return tot

    # a week's decision acts on the next week's shipments
    lag = lambda col: wk[col].shift(1).fillna("C0E0B0")
    shares = lambda lab: tuple(int(ch) for ch in lab[1::2])          # "C1E0B1" -> (1, 0, 1)
    learn_cols = ["learn_divert", "learn_air", "learn_buffer"]
    policies = {
        "P0_NeverAdapt": lambda w: (0, 0, 0),
        "P1_AlwaysCautious": lambda w: (1, 0, 1),
        "P2_ObservedCarrier": lambda w: (wk.observed_divert.iloc[w], 0, 0),
        "P3_TwinRule": lambda w: shares(lag("rule").iloc[w]),
        "P4_TwinGame": lambda w: shares(lag("twin_recommendation").iloc[w]),
        "P5_Learning": lambda w: tuple(wk[learn_cols].iloc[max(w - 1, 0)]),
    }
    windows = {"crisis": wk.index[wk.week_ending >= wk.week_ending.iloc[onset]], "all": wk.index}
    pol_rows = []
    for win, idx in windows.items():
        for name, f in policies.items():
            vals = np.array([realised(f(w), int(closed[w])) for w in idx])
            pol_rows.append(dict(window=win, policy=name, carrier=vals[:, 0].mean(),
                                 exporter=vals[:, 1].mean(), buyer=vals[:, 2].mean(),
                                 total=vals.sum(1).mean()))
    pol = pd.DataFrame(pol_rows)
    pol.to_csv(out_dir / "policy_comparison.csv", index=False)
    wk.to_csv(out_dir / "weekly_twin_game.csv", index=False)

    # sensitivity: what would make standby air worth it for the exporter?
    Gc = U[1]
    air_gap = Gc[1, 1, 0][1] - Gc[1, 0, 0][1]
    sens = dict(theta=theta, p_onset=p_onset, carrier_switch_belief=switch_c,
                exporter_air_gap_closed_divert_nobuffer=air_gap,
                buyer_buffer_gain_closed_divert=Gc[1, 0, 1][2] - Gc[1, 0, 0][2],
                buyer_buffer_gain_closed_transit=Gc[0, 0, 1][2] - Gc[0, 0, 0][2],
                belief_check_vs_twin_weekly_state=float(check), outcome_source=src)
    json.dump(sens, open(out_dir / "summary.json", "w"), indent=1, default=float)

    # data for the explainer page
    page = dict(params={k: v for k, v in P.items() if isinstance(v, float)}, theta=theta,
                outcomes=out[out.scenario.str.contains("_mid_")].to_dict("records"),
                weekly=wk.assign(week_ending=wk.week_ending.dt.strftime("%Y-%m-%d"),
                                 available_from=wk.available_from.dt.strftime("%Y-%m-%d")).round(4).to_dict("records"),
                policies=pol.round(1).to_dict("records"), summary=sens, onset=onset)
    json.dump(page, open(out_dir / "game_results.json", "w"), default=float)

    print(f"outcomes: {src}")
    print(f"belief check vs twin_weekly_state (H=52): max diff {check:.4f}")
    print(f"theta = {theta:.0f}; twin belief in the first closed week p = {p_onset:.3f}; carrier diverts above p = {switch_c:.2f}")
    print("\npayoffs, USD per container (mid stoppage rate):")
    print(pay.round(0).to_string(index=False))
    print("\nequilibrium by belief (every 0.1):")
    print(eqdf.iloc[::10][["p", "equilibria", "system_optimum"]].to_string(index=False))
    print("\npolicies, mean USD per container (crisis = Dec 2023-Nov 2026; all = 2019-2026):")
    print(pol.round(0).to_string(index=False))
    if not a.no_plots:
        plots(wk, eqdf, U, pol, out_dir, switch_c)


def plots(wk, eqdf, U, pol, out_dir, p_star):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.spines.top": False,
                         "axes.spines.right": False})
    c1, c2, c3 = "#2a78d6", "#eb6834", "#1baf7a"
    fig, ax = plt.subplots(figsize=(7.5, 3.4))
    sub = wk[wk.week_ending >= "2023-09-01"]
    rec_b = sub.twin_recommendation.str[-1].astype(int)
    ax.fill_between(sub.week_ending, 0, 1.02, where=rec_b == 1, color=c3, alpha=0.08, step="post",
                    label="Twin recommends divert + buffer")
    ax.plot(sub.week_ending, sub.p_ship, color="#555", lw=1.2, label="Twin belief p (8-week horizon)")
    ax.axhline(p_star, color="#555", lw=0.8, ls="--")
    ax.text(sub.week_ending.iloc[2], p_star + 0.02, f"carrier switches above p* = {p_star:.2f}", fontsize=7.5, color="#555")
    ax.plot(sub.week_ending, sub.learn_divert, color=c1, lw=1.6, label="Carriers diverting, without the twin")
    ax.plot(sub.week_ending, sub.learn_buffer, color=c2, lw=1.6, label="Buyers buffering, without the twin")
    ax.plot(sub.week_ending, sub.observed_divert, color=c1, lw=1, ls=":", label="Observed diversion share")
    ax.set_ylim(0, 1.02)
    ax.set_ylabel("Share or probability")
    ax.legend(frameon=False, fontsize=7.5, ncol=2, loc="lower right")
    ax.set_title("The twin recommends buffering at once; learning buyers lag the carriers", loc="left", fontsize=10)
    fig.tight_layout()
    fig.savefig(out_dir / "fig_weekly_twin.png", dpi=200)
    plt.close("all")


if __name__ == "__main__":
    main()
