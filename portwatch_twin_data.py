#!/usr/bin/env python3
"""
portwatch_twin_data.py - data feed for the Bangladesh-Europe export-corridor digital twin.

Downloads daily IMF PortWatch series and turns them into the tables the twin's
synchronization layer uses:

  Chattogram (Chittagong) daily port calls        -> port stoppage events
  Bab el-Mandeb, Suez Canal, Cape of Good Hope     -> Red Sea open/closed regime,
                                                      carrier diversion share

Outputs (in --out, default ./twin_data):
  raw/port_daily.csv               Chattogram records, all PortWatch fields
  raw/chokepoints_daily.csv        records for the three chokepoints
  raw/meta.json                    layer names, IDs, field lists, download time
  processed/port_daily_flags.csv   daily value, causal baseline, ratio, disruption flag
  processed/port_events.csv        stoppage events: start, end, days, depth, lost calls
  processed/redsea_daily.csv       chokepoint ratios to pre-crisis reference, diversion proxies
  processed/redsea_spells.csv      Red Sea open/closed spells (weekly)
  processed/weekly_feed.csv        one row per week: the twin's input feed
  processed/threshold_sensitivity.csv
  processed/summary.json           counts, rates, durations, Markov transitions, posteriors
  figures/overview.png

Everything in the weekly feed is causal (each value uses only data up to that date),
so the feed can be replayed week by week as if it arrived in real time. The column
`available_from` adds PortWatch's publication lag.

Usage:
  pip install pandas numpy requests matplotlib
  python portwatch_twin_data.py                  # download + process -> ./twin_data
  python portwatch_twin_data.py --process-only   # reprocess raw files already downloaded
  python portwatch_twin_data.py --selftest       # synthetic check, no internet needed

Data source: IMF PortWatch (portwatch.imf.org), daily AIS-based estimates. Cite it.
"""
import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

BASE = "https://services9.arcgis.com/weJ1QsnbMYJlCHdG/arcgis/rest/services"
PORT_LAYERS = ["Daily_Ports_Data", "Daily_Trade_Data"]       # tried in order
CHOKE_LAYERS = ["Daily_Chokepoints_Data"]
PORTS_DB = "PortWatch_ports_database"          # small lookup layer (name searches work here)
# IDs checked against the live PortWatch databases on 2026-11-12. The large daily tables
# reject name/country searches, so the download filters by these IDs only.
DEFAULT_PORT_ID = "port241"                     # listed as "Chittagong", Bangladesh
CHOKEPOINTS = {                                 # key -> (portid, name in PortWatch)
    "bab_el_mandeb": ("chokepoint4", "Bab el-Mandeb Strait"),
    "suez": ("chokepoint1", "Suez Canal"),
    "cape": ("chokepoint7", "Cape of Good Hope"),
}
PORT_METRICS = ["portcalls", "portcalls_cargo", "portcalls_container"]
# Container ships carry the garments, so container transits are the default chokepoint metric.
CHOKE_METRICS = ["n_container", "n_total", "n_cargo", "capacity"]

# Documented events, used only as a check on the detection (never as input).
KNOWN_PORT_EVENTS = [("Chattogram port workers' strike", "2026-01-31", "2026-02-07")]
REDSEA_ONSET_WINDOW = ("2023-11-15", "2024-01-31")   # carriers began rerouting mid-Dec 2023

PUBLICATION_LAG_DAYS = 5   # PortWatch publishes weekly; latest day is a few days old


# --------------------------------------------------------------------------- download
def _get(url, params, tries=6):
    import requests
    for _ in range(tries):
        r = requests.get(url, params=params, timeout=120)
        if r.status_code == 429:
            print("  rate limited by PortWatch, waiting 60 s ...")
            time.sleep(60)
            continue
        r.raise_for_status()
        js = r.json()
        if "error" in js:
            if js["error"].get("code") == 429:
                print("  rate limited by PortWatch, waiting 60 s ...")
                time.sleep(60)
                continue
            raise RuntimeError(f"ArcGIS error from {url}: {js['error']}")
        return js
    raise RuntimeError(f"Gave up after {tries} tries: {url}")


def _layer_url(layer):
    return f"{BASE}/{layer}/FeatureServer/0"


def layer_info(layer):
    js = _get(_layer_url(layer), {"f": "json"})
    fields = js.get("fields") or []
    return {
        "layer": layer,
        "fields": [f["name"] for f in fields],
        "oid": js.get("objectIdField") or next(
            (f["name"] for f in fields if f.get("type") == "esriFieldTypeOID"), None),
        "max": int(js.get("maxRecordCount") or 1000),
    }


def first_working_layer(candidates):
    for name in candidates:
        try:
            info = layer_info(name)
            if info["fields"]:
                print(f"  using layer {name} ({len(info['fields'])} fields)")
                return info
        except Exception as e:  # noqa: BLE001
            print(f"  layer {name} not usable: {e}")
    raise RuntimeError(f"None of these PortWatch layers responded: {candidates}")


def field(info, want):
    """Actual field name for a lower-case wanted name (ArcGIS casing varies)."""
    for f in info["fields"]:
        if f.lower() == want:
            return f
    raise RuntimeError(f"Field '{want}' not in layer {info['layer']}; fields: {info['fields']}")


def query_all(info, where, out_fields="*"):
    """Page through a query, 1,000 records at a time. If the server rejects ordering by the
    object ID, the same query is retried without it."""
    use_order = bool(info["oid"])
    rows, offset, page = [], 0, min(info["max"], 2000)
    while True:
        params = {"where": where, "outFields": out_fields,
                  "resultOffset": offset, "resultRecordCount": page, "f": "json"}
        if use_order:
            params["orderByFields"] = info["oid"]
        try:
            js = _get(_layer_url(info["layer"]) + "/query", params)
        except Exception:  # noqa: BLE001  (ArcGIS error JSON or HTTP 400)
            if use_order and offset == 0:
                print("  server rejected ordered paging; retrying without it")
                use_order = False
                continue
            raise
        feats = js.get("features", [])
        rows += [f["attributes"] for f in feats]
        print(f"    {len(rows)} records", end="\r")
        if not feats or (len(feats) < page and not js.get("exceededTransferLimit")):
            break
        offset += len(feats)
    print()
    df = pd.DataFrame(rows)
    oid = (info["oid"] or "").lower()
    if oid and oid in [c.lower() for c in df.columns]:       # guard against overlapping pages
        col = next(c for c in df.columns if c.lower() == oid)
        df = df.drop_duplicates(subset=col)
    return df


def list_ports(country):
    """Print the PortWatch port IDs for a country (uses the small ports database layer)."""
    info = layer_info(PORTS_DB)
    js = _get(_layer_url(PORTS_DB) + "/query",
              {"where": f"{field(info, 'country')}='{country}'",
               "outFields": f"{field(info, 'portid')},{field(info, 'portname')}", "f": "json"})
    df = pd.DataFrame([f["attributes"] for f in js.get("features", [])])
    print(df.to_string(index=False) if not df.empty else f"No ports listed for '{country}'.")


def download(out, port_id=None):
    raw = out / "raw"
    raw.mkdir(parents=True, exist_ok=True)
    port_id = port_id or DEFAULT_PORT_ID

    print("Port layer:")
    pinfo = first_working_layer(PORT_LAYERS)
    print(f"  downloading port {port_id}")
    port = query_all(pinfo, f"{field(pinfo, 'portid')}='{port_id}'")
    if port.empty:
        raise RuntimeError(f"No records for port '{port_id}'. "
                           "Find the right ID with: --list-ports Bangladesh")
    names = port[next(c for c in port.columns if c.lower() == "portname")].unique()
    print(f"  port name in PortWatch: {', '.join(map(str, names))}")

    print("Chokepoint layer:")
    cinfo = first_working_layer(CHOKE_LAYERS)
    choke_ids = {k: v[0] for k, v in CHOKEPOINTS.items()}
    ids = ",".join(f"'{v}'" for v in choke_ids.values())
    print(f"  downloading chokepoints {ids}")
    choke = query_all(cinfo, f"{field(cinfo, 'portid')} IN ({ids})")
    cname = next(c for c in choke.columns if c.lower() == "portname")
    cid = next(c for c in choke.columns if c.lower() == "portid")
    for key, (pid_, expected) in CHOKEPOINTS.items():
        got = choke.loc[choke[cid] == pid_, cname].unique()
        if len(got) == 0 or expected not in got:
            raise RuntimeError(f"Chokepoint {pid_}: expected '{expected}', got {list(got)}. "
                               "PortWatch may have renumbered; update CHOKEPOINTS.")
        print(f"  {key}: {pid_} ({expected}), {int((choke[cid] == pid_).sum())} days")

    port.to_csv(raw / "port_daily.csv", index=False)
    choke.to_csv(raw / "chokepoints_daily.csv", index=False)
    meta = {"downloaded_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "source": "IMF PortWatch, portwatch.imf.org (ArcGIS REST services)",
            "port_layer": pinfo["layer"], "port_id": port_id, "port_fields": pinfo["fields"],
            "choke_layer": cinfo["layer"], "choke_ids": choke_ids,
            "choke_fields": cinfo["fields"]}
    (raw / "meta.json").write_text(json.dumps(meta, indent=2))
    print(f"Raw data saved in {raw}")
    return meta


# --------------------------------------------------------------------------- processing
def normalise(df):
    df = df.copy()
    df.columns = [c.lower() for c in df.columns]
    if "date" not in df:
        raise RuntimeError(f"No 'date' field. Columns: {list(df.columns)}")
    d = df["date"]
    if pd.api.types.is_numeric_dtype(d):
        df["date"] = pd.to_datetime(d, unit="ms", utc=True)
    else:
        df["date"] = pd.to_datetime(d, utc=True)
    df["date"] = df["date"].dt.tz_localize(None).dt.normalize()
    df["portid"] = df["portid"].astype(str)
    return df


def pick_metric(df, wanted, candidates):
    if wanted and wanted != "auto":
        if wanted not in df:
            raise RuntimeError(f"Metric '{wanted}' not in data. Columns: {list(df.columns)}")
        return wanted
    for m in candidates:
        if m in df and df[m].notna().any():
            return m
    raise RuntimeError(f"None of {candidates} in data. Columns: {list(df.columns)}")


def daily_series(df, metric, start, missing_as_zero):
    s = df.groupby("date")[metric].sum(min_count=1).sort_index()
    s = s[s.index >= pd.Timestamp(start)]
    idx = pd.date_range(s.index.min(), s.index.max(), freq="D")
    s = s.reindex(idx)
    n_missing = int(s.isna().sum())
    if missing_as_zero:
        s = s.fillna(0.0)
    return s.astype(float), n_missing


def runs(mask, min_len=2, max_gap=1):
    """Runs of True (gaps of <= max_gap days merged), as (start, end) dates."""
    m = mask.fillna(False).astype(bool).to_numpy()
    idx, out, i, n = mask.index, [], 0, len(m)
    while i < n:
        if m[i]:
            j = i
            while j + 1 < n and m[j + 1]:
                j += 1
            out.append([i, j])
            i = j + 1
        else:
            i += 1
    merged = []
    for a, b in out:
        if merged and a - merged[-1][1] - 1 <= max_gap:
            merged[-1][1] = b
        else:
            merged.append([a, b])
    return [(idx[a], idx[b]) for a, b in merged if b - a + 1 >= min_len]


def port_flags(s, thr, base_win=90, base_lag=8):
    """Daily value vs. a causal baseline: median of days t-97..t-8 (robust to past events)."""
    base = s.shift(base_lag).rolling(base_win, min_periods=int(base_win * 0.66)).median()
    base = base.where(base > 0)
    df = pd.DataFrame({"value": s, "baseline": base})
    df["ratio_daily"] = df["value"] / df["baseline"]
    df["low"] = df["ratio_daily"] < thr
    return df


def port_events(flags, thr, min_len, max_gap=1):
    """A stoppage = a run of low days (single normal days inside it bridged) with at least
    `min_len` low days. It is confirmed on its `min_len`-th low day, so the twin knows of it
    at most min_len - 1 days after it starts; `confirmed` records that date."""
    rows = []
    for a, b in runs(flags["low"], min_len=1, max_gap=max_gap):
        ev = flags.loc[a:b]
        low_days = int(ev["low"].sum())
        if low_days < min_len or ev["ratio_daily"].mean() >= thr:   # too short or too shallow
            continue
        confirmed = ev.index[np.flatnonzero(ev["low"].to_numpy())[min_len - 1]]
        rows.append({
            "start": a.date(), "end": b.date(), "days": (b - a).days + 1, "low_days": low_days,
            "confirmed": confirmed.date(),
            "min_ratio": round(float(ev["ratio_daily"].min()), 3),
            "mean_ratio": round(float(ev["ratio_daily"].mean()), 3),
            "lost_activity": round(float((ev["baseline"] - ev["value"]).clip(lower=0).sum()), 1),
        })
    return pd.DataFrame(rows, columns=["start", "end", "days", "low_days", "confirmed",
                                       "min_ratio", "mean_ratio", "lost_activity"])


def event_days(events, index):
    """Daily 0/1 series marking days inside stoppage events."""
    m = pd.Series(0, index=index)
    for _, e in events.iterrows():
        m.loc[pd.Timestamp(e["start"]):pd.Timestamp(e["end"])] = 1
    return m


def weekly_reference(s, ref_start, ref_end):
    """Pre-crisis mean by ISO week (1-52), smoothed over 3 weeks, wrapped around the year."""
    pre = s[(s.index >= pd.Timestamp(ref_start)) & (s.index <= pd.Timestamp(ref_end))]
    woy = pre.index.isocalendar().week.clip(upper=52).to_numpy()
    ref = pre.groupby(woy).mean().reindex(range(1, 53)).interpolate(limit_direction="both")
    a = ref.to_numpy()
    return pd.Series((np.roll(a, 1) + a + np.roll(a, -1)) / 3, index=range(1, 53))


def on_dates(ref, index):
    w = index.isocalendar().week.clip(upper=52).to_numpy()
    return pd.Series(ref.loc[w].to_numpy(), index=index)


def regime(weekly_ratio, close_thr, open_thr):
    """Weekly Red Sea state with hysteresis: 1 = closed, 0 = open."""
    state, out = 0, []
    for r in weekly_ratio.to_numpy():
        if not np.isnan(r):
            if state == 0 and r < close_thr:
                state = 1
            elif state == 1 and r > open_thr:
                state = 0
        out.append(state)
    return pd.Series(out, index=weekly_ratio.index)


def spells(state):
    rows, start, cur = [], state.index[0], state.iloc[0]
    for t, v in state.iloc[1:].items():
        if v != cur:
            rows.append((start, prev, cur))
            start, cur = t, v
        prev = t
    rows.append((start, state.index[-1], cur))
    return pd.DataFrame([{"week_start_end": a.date(), "week_last_end": b.date(),
                          "weeks": int(((b - a).days) / 7) + 1,
                          "state": "closed" if v else "open"} for a, b, v in rows])


def posterior_interval(sampler, n=200_000, seed=1):
    x = sampler(np.random.default_rng(seed), n)
    return [round(float(np.quantile(x, q)), 4) for q in (0.05, 0.5, 0.95)]


def process(out, port_raw, choke_raw, choke_ids, args):
    proc, figs = out / "processed", out / "figures"
    proc.mkdir(parents=True, exist_ok=True)
    figs.mkdir(parents=True, exist_ok=True)
    port_raw, choke_raw = normalise(port_raw), normalise(choke_raw)
    summary = {"settings": {k: getattr(args, k) for k in
                            ("start", "thr", "min_days", "close_thr", "open_thr",
                             "ref_start", "ref_end", "missing_as_zero")}}

    # ---- Chattogram ----------------------------------------------------------
    pm = pick_metric(port_raw, args.port_metric, PORT_METRICS)
    s, n_miss = daily_series(port_raw, pm, args.start, args.missing_as_zero)
    flags = port_flags(s, args.thr)
    events = port_events(flags, args.thr, args.min_days)
    flags.round(4).to_csv(proc / "port_daily_flags.csv", index_label="date")
    events.to_csv(proc / "port_events.csv", index=False)

    years = (s.index.max() - s.index.min()).days / 365.25
    a0, b0 = 1.0, 1.0   # weak Gamma prior on events per year
    n_ev = len(events)
    d = events["days"].to_numpy() if n_ev else np.array([])
    checks = []
    for name, a, b in KNOWN_PORT_EVENTS:
        a, b = pd.Timestamp(a), pd.Timestamp(b)
        if s.index.max() < a:
            checks.append({"event": name, "result": "outside data range"})
            continue
        hit = events[(pd.to_datetime(events["start"]) <= b) & (pd.to_datetime(events["end"]) >= a)]
        checks.append({"event": name, "window": [str(a.date()), str(b.date())],
                       "detected": bool(len(hit)),
                       "matched": hit[["start", "end", "days"]].astype(str).to_dict("records")})
    summary["port"] = {
        "metric": pm, "first_day": str(s.index.min().date()), "last_day": str(s.index.max().date()),
        "years": round(years, 2), "missing_days_filled": n_miss if args.missing_as_zero else 0,
        "missing_days": n_miss, "mean_daily_value": round(float(s.mean()), 2),
        "n_events": n_ev, "events_per_year": round(n_ev / years, 3),
        "events_by_year": {str(k): int(v) for k, v in
                           pd.to_datetime(events["start"]).dt.year.value_counts().sort_index().items()}
        if n_ev else {},
        "duration_days": {"mean": round(float(d.mean()), 2) if n_ev else None,
                          "median": float(np.median(d)) if n_ev else None,
                          "max": int(d.max()) if n_ev else None, "all": d.tolist()},
        "gamma_poisson_rate": {"prior_shape": a0, "prior_rate_years": b0,
                               "post_shape": a0 + n_ev, "post_rate_years": round(b0 + years, 3),
                               "post_mean_per_year": round((a0 + n_ev) / (b0 + years), 3),
                               "post_q05_q50_q95": posterior_interval(
                                   lambda g, n: g.gamma(a0 + n_ev, 1 / (b0 + years), n))},
        "known_event_checks": checks,
    }

    sens = []
    for thr in (0.4, 0.5, 0.6, 0.7):
        f2 = port_flags(s, thr)
        for ml in (2, 3):
            e2 = port_events(f2, thr, ml)
            strike = any(((pd.to_datetime(e2["start"]) <= pd.Timestamp(b))
                          & (pd.to_datetime(e2["end"]) >= pd.Timestamp(a))).any()
                         for _, a, b in KNOWN_PORT_EVENTS) if len(e2) else False
            sens.append({"threshold": thr, "min_days": ml, "n_events": len(e2),
                         "events_per_year": round(len(e2) / years, 3),
                         "mean_days": round(float(e2["days"].mean()), 2) if len(e2) else None,
                         "known_strike_detected": bool(strike)})
    pd.DataFrame(sens).to_csv(proc / "threshold_sensitivity.csv", index=False)

    # ---- Red Sea and carrier diversion ---------------------------------------
    cm = pick_metric(choke_raw, args.choke_metric, CHOKE_METRICS)
    daily, ma7, ref = {}, {}, {}
    for key, cid in choke_ids.items():
        sub = choke_raw[choke_raw["portid"] == str(cid)]
        if sub.empty:
            raise RuntimeError(f"No rows for chokepoint {key} ({cid})")
        daily[key], _ = daily_series(sub, cm, args.start, args.missing_as_zero)
        ma7[key] = daily[key].rolling(7, min_periods=7).mean()
        ref[key] = on_dates(weekly_reference(daily[key], args.ref_start, args.ref_end),
                            daily[key].index)
    rs = pd.DataFrame({f"{k}_value": daily[k] for k in daily})
    for k in daily:
        rs[f"{k}_ma7"] = ma7[k]
        rs[f"{k}_ref"] = ref[k]
        rs[f"{k}_ratio"] = ma7[k] / ref[k]
    rs["diversion_share_bem"] = (1 - rs["bab_el_mandeb_ratio"]).clip(0, 1)
    rs["diversion_share_cape"] = ((rs["cape_ma7"] - rs["cape_ref"]) /
                                  rs["bab_el_mandeb_ref"]).clip(0, 1)
    rs.round(4).to_csv(proc / "redsea_daily.csv", index_label="date")

    wk = rs[["bab_el_mandeb_ratio", "suez_ratio", "cape_ratio",
             "diversion_share_bem", "diversion_share_cape"]].resample("W-SUN").mean()
    wk["redsea_closed"] = regime(wk["bab_el_mandeb_ratio"], args.close_thr, args.open_thr)
    sp = spells(wk["redsea_closed"])
    sp.to_csv(proc / "redsea_spells.csv", index=False)

    st = wk["redsea_closed"].to_numpy()
    tr = {"open_to_open": int(((st[:-1] == 0) & (st[1:] == 0)).sum()),
          "open_to_closed": int(((st[:-1] == 0) & (st[1:] == 1)).sum()),
          "closed_to_open": int(((st[:-1] == 1) & (st[1:] == 0)).sum()),
          "closed_to_closed": int(((st[:-1] == 1) & (st[1:] == 1)).sum())}
    closed = wk.index[wk["redsea_closed"] == 1]
    onset = closed.min() if len(closed) else None
    win_a, win_b = (pd.Timestamp(x) for x in REDSEA_ONSET_WINDOW)
    summary["redsea"] = {
        "metric": cm, "reference_period": [args.ref_start, args.ref_end],
        "weeks": int(len(wk)), "closed_weeks": int(st.sum()),
        "first_closed_week_ending": str(onset.date()) if onset is not None else None,
        "onset_check": {"window": list(REDSEA_ONSET_WINDOW),
                        "inside": bool(onset is not None and win_a <= onset <= win_b)},
        "state_now": "closed" if st[-1] else "open",
        "transitions": tr,
        "p_close_per_week_beta": {"a": 1 + tr["open_to_closed"], "b": 1 + tr["open_to_open"],
                                  "q05_q50_q95": posterior_interval(lambda g, n: g.beta(
                                      1 + tr["open_to_closed"], 1 + tr["open_to_open"], n))},
        "p_reopen_per_week_beta": {"a": 1 + tr["closed_to_open"], "b": 1 + tr["closed_to_closed"],
                                   "q05_q50_q95": posterior_interval(lambda g, n: g.beta(
                                       1 + tr["closed_to_open"], 1 + tr["closed_to_closed"], n))},
        "spells": sp.astype(str).to_dict("records"),
        "mean_diversion_share_closed_weeks": {
            "bem_proxy": round(float(wk.loc[closed, "diversion_share_bem"].mean()), 3)
            if len(closed) else None,
            "cape_proxy": round(float(wk.loc[closed, "diversion_share_cape"].mean()), 3)
            if len(closed) else None},
    }

    # ---- weekly twin feed ----------------------------------------------------
    pw = pd.DataFrame({
        "port_value_mean": flags["value"].resample("W-SUN").mean(),
        "port_baseline_mean": flags["baseline"].resample("W-SUN").mean(),
        "port_ratio_mean": flags["ratio_daily"].resample("W-SUN").mean(),
        "port_stoppage_days": event_days(events, flags.index).resample("W-SUN").sum(),
    })
    # events counted in the week the twin could confirm them (causal)
    if n_ev:
        conf = pd.Series(1, index=pd.to_datetime(events["confirmed"]))
        pw["port_events_confirmed"] = (conf.resample("W-SUN").sum()
                                       .reindex(pw.index).fillna(0).astype(int))
    else:
        pw["port_events_confirmed"] = 0
    feed = pw.join(wk, how="outer")
    feed.insert(0, "available_from", (feed.index + pd.Timedelta(days=PUBLICATION_LAG_DAYS)).date)
    feed.index.name = "week_ending"
    feed.round(4).to_csv(proc / "weekly_feed.csv")
    summary["weekly_feed"] = {"rows": int(len(feed)),
                              "first_week": str(feed.index.min().date()),
                              "last_week": str(feed.index.max().date())}

    (proc / "summary.json").write_text(json.dumps(summary, indent=2, default=str))
    try:
        plot(flags, events, wk, figs / "overview.png", args.thr)
    except Exception as e:  # noqa: BLE001
        print(f"  (figure skipped: {e})")
    return summary


def plot(flags, events, wk, path, thr):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    ink, ink2, grid, surf = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"
    s1, s2, s3, band = "#2a78d6", "#eb6834", "#1baf7a", "#d9d8d3"
    plt.rcParams.update({"font.size": 9, "axes.edgecolor": grid, "axes.labelcolor": ink2,
                         "xtick.color": ink2, "ytick.color": ink2, "axes.titlecolor": ink,
                         "figure.facecolor": surf, "axes.facecolor": surf})
    fig, ax = plt.subplots(3, 1, figsize=(10, 8.2), sharex=True)
    closed = wk["redsea_closed"] == 1

    r = flags["ratio_daily"].rolling(7, min_periods=4).mean().clip(upper=2)
    ax[0].plot(r.index, r, color=s1, lw=1, label="Port calls / causal baseline (7-day mean)")
    if len(events):
        ax[0].scatter(pd.to_datetime(events["start"]), events["min_ratio"], s=42, color=s2,
                      edgecolor=surf, linewidth=1.5, zorder=3,
                      label=f"Detected stoppage ({len(events)}), at its lowest daily ratio")
    ax[0].axhline(thr, color=ink2, lw=0.8, ls="--")
    ax[0].set_ylim(-0.05, 1.8)
    ax[0].set_title("Chattogram: port activity relative to its recent normal; "
                    f"dashed = stoppage threshold ({thr})", loc="left")
    ax[0].set_ylabel("Ratio to baseline")

    for k, c, lab in (("bab_el_mandeb_ratio", s1, "Bab el-Mandeb"),
                      ("suez_ratio", s2, "Suez Canal"), ("cape_ratio", s3, "Cape of Good Hope")):
        ax[1].plot(wk.index, wk[k], color=c, lw=2, label=lab)
    ax[1].set_title("Chokepoint transits relative to the pre-crisis week of year; "
                    "shaded = Red Sea closed", loc="left")
    ax[1].set_ylabel("Ratio to reference")

    ax[2].plot(wk.index, wk["diversion_share_bem"], color=s1, lw=2,
               label="From the Bab el-Mandeb shortfall")
    ax[2].plot(wk.index, wk["diversion_share_cape"], color=s3, lw=2,
               label="From the Cape excess")
    ax[2].set_ylim(0, 1)
    ax[2].set_title("Carrier diversion share (observed proxy for the carrier player)", loc="left")
    ax[2].set_ylabel("Share diverted")

    for i, a in enumerate(ax):
        a.grid(axis="y", color=grid, lw=0.6)
        a.spines[["top", "right"]].set_visible(False)
        if i > 0 and closed.any():
            for sa, sb in runs(closed, min_len=1, max_gap=0):
                a.axvspan(sa - pd.Timedelta(days=6), sb, color=band, alpha=0.45, lw=0, zorder=0)
        a.legend(frameon=False, loc="upper left", fontsize=8, labelcolor=ink2)
    fig.text(0.01, 0.005, "Source: IMF PortWatch (AIS-based daily estimates).",
             color=ink2, fontsize=7.5)
    fig.tight_layout(rect=(0, 0.015, 1, 1))
    fig.savefig(path, dpi=160)
    plt.close(fig)


# --------------------------------------------------------------------------- self-test
def synthetic(seed=7):
    """Synthetic PortWatch-shaped data with known injected events."""
    rng = np.random.default_rng(seed)
    days = pd.date_range("2019-01-01", "2026-10-31", freq="D")
    n, t = len(days), np.arange(len(days)) / 365.25
    lam = 12 * (1 + 0.03 * t) * (1 + 0.08 * np.sin(2 * np.pi * days.dayofyear / 365.25))
    injected = [("2020-07-14", 3, 0.10), ("2022-03-02", 2, 0.15), ("2023-08-20", 4, 0.25),
                ("2024-10-05", 1, 0.00), ("2026-01-31", 6, 0.05)]
    mult = np.ones(n)
    for d0, L, dep in injected:
        i = days.get_loc(pd.Timestamp(d0))
        mult[i:i + L] = dep
    epoch_ms = (days - pd.Timestamp("1970-01-01")) // pd.Timedelta(milliseconds=1)
    port = pd.DataFrame({"date": np.asarray(epoch_ms, dtype="int64"), "portid": "PORT_X",
                         "portname": "Chittagong", "portcalls": rng.poisson(lam * mult)})

    def pos(d0):
        return days.get_loc(pd.Timestamp(d0))
    f = np.ones(n)
    a, b, c, e = pos("2023-11-20"), pos("2024-01-10"), pos("2025-10-31"), n - 1
    f[a:b] = np.linspace(1, 0.3, b - a)
    f[b:c] = 0.3
    f[c:] = np.linspace(0.3, 0.6, e - c + 1)
    season = 1 + 0.05 * np.sin(2 * np.pi * days.dayofyear / 365.25)
    rows = []
    for pid, name, mean in (("CP_BEM", "Bab el-Mandeb Strait", 70 * season * f),
                            ("CP_SUEZ", "Suez Canal", 60 * season * f),
                            ("CP_CAPE", "Cape of Good Hope", 40 * season + 0.8 * 70 * (1 - f))):
        rows.append(pd.DataFrame({"date": days.strftime("%Y-%m-%d"), "portid": pid,
                                  "portname": name, "n_total": rng.poisson(mean)}))
    choke = pd.concat(rows, ignore_index=True)
    return port, choke, {"bab_el_mandeb": "CP_BEM", "suez": "CP_SUEZ", "cape": "CP_CAPE"}, injected


def selftest(args):
    out = Path(args.out)
    port, choke, ids, injected = synthetic()
    summ = process(out, port, choke, ids, args)
    ev = pd.read_csv(out / "processed" / "port_events.csv", parse_dates=["start", "end"])
    ok = True
    print("Injected port events (true) vs detected:")
    matched = set()
    for d0, L, dep in injected:
        a = pd.Timestamp(d0)
        b = a + pd.Timedelta(days=L - 1)
        hit = ev[(ev["start"] <= b) & (ev["end"] >= a)]
        must = L >= args.min_days
        good = (len(hit) == 1 and abs(int(hit["days"].iloc[0]) - L) <= 1) if must else True
        matched |= set(hit.index)
        print(f"  {d0} {L} d -> {hit[['start', 'end', 'days']].astype(str).values.tolist()} "
              f"{'ok' if good else 'FAIL'}{'' if must else ' (shorter than min_days, may be missed)'}")
        ok &= good
    false_pos = len(set(ev.index) - matched)
    print(f"  false positives: {false_pos} {'ok' if false_pos <= 2 else 'FAIL'}")
    ok &= false_pos <= 2
    rs = summ["redsea"]
    print(f"Red Sea first closed week: {rs['first_closed_week_ending']} "
          f"{'ok' if rs['onset_check']['inside'] else 'FAIL'}")
    ok &= rs["onset_check"]["inside"]
    dv = rs["mean_diversion_share_closed_weeks"]
    good = 0.55 <= dv["bem_proxy"] <= 0.85 and 0.40 <= dv["cape_proxy"] <= 0.75
    print(f"Diversion share in closed weeks: {dv} (true about 0.67 and 0.54) "
          f"{'ok' if good else 'FAIL'}")
    ok &= good
    print("SELFTEST", "PASSED" if ok else "FAILED")
    return 0 if ok else 1


# --------------------------------------------------------------------------- main
def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", default="twin_data")
    p.add_argument("--start", default="2019-01-01")
    p.add_argument("--port-id", default=None,
                   help=f"PortWatch portid (default {DEFAULT_PORT_ID}, Chittagong)")
    p.add_argument("--list-ports", metavar="COUNTRY", default=None,
                   help="print PortWatch port IDs for a country, e.g. Bangladesh, and exit")
    p.add_argument("--port-metric", default="auto", help="default: portcalls")
    p.add_argument("--choke-metric", default="auto",
                   help="default: n_container (also n_total, n_cargo, capacity)")
    p.add_argument("--thr", type=float, default=0.5, help="port stoppage ratio threshold")
    p.add_argument("--min-days", type=int, default=2, help="minimum stoppage length (days)")
    p.add_argument("--close-thr", type=float, default=0.5, help="Red Sea closes below this ratio")
    p.add_argument("--open-thr", type=float, default=0.75, help="Red Sea reopens above this ratio")
    p.add_argument("--ref-start", default="2019-01-01")
    p.add_argument("--ref-end", default="2023-10-31")
    p.add_argument("--missing-as-nan", dest="missing_as_zero", action="store_false",
                   help="treat missing days as no data (default: zero activity)")
    p.add_argument("--process-only", action="store_true")
    p.add_argument("--selftest", action="store_true")
    args = p.parse_args()

    if args.list_ports:
        list_ports(args.list_ports)
        return
    if args.selftest:
        if args.out == "twin_data":
            args.out = "twin_data_selftest"
        sys.exit(selftest(args))

    out = Path(args.out)
    if args.process_only:
        meta = json.loads((out / "raw" / "meta.json").read_text())
    else:
        meta = download(out, args.port_id)
    port = pd.read_csv(out / "raw" / "port_daily.csv")
    choke = pd.read_csv(out / "raw" / "chokepoints_daily.csv")
    summ = process(out, port, choke, meta["choke_ids"], args)
    pt, rs = summ["port"], summ["redsea"]
    print(f"\nChattogram ({pt['metric']}, {pt['first_day']} to {pt['last_day']}): "
          f"{pt['n_events']} stoppages, {pt['events_per_year']}/yr, "
          f"mean {pt['duration_days']['mean']} days")
    for c in pt["known_event_checks"]:
        print(f"  check - {c['event']}: {c.get('detected', c.get('result'))}")
    print(f"Red Sea ({rs['metric']}): first closed week {rs['first_closed_week_ending']}, "
          f"{rs['closed_weeks']} closed weeks, now {rs['state_now']}")
    print(f"Outputs in {out.resolve()}")


if __name__ == "__main__":
    main()
