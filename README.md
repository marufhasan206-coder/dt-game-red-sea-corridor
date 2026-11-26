# Digital twin-driven game for the Bangladesh-EU garment corridor

Code and data for the paper "A Digital Twin-Driven Game-Theoretic Framework for Adaptive Supply Chain Resilience
Under Disruption and Uncertainty: An Application to the Bangladesh-EU Garment Corridor" by Mahia Hossain and
A.S.M Maruf Hasan (Department of Industrial and Production Engineering, Bangladesh University of Engineering and
Technology), 9th IEOM Bangladesh International Conference, Dhaka, 26-27 December 2026.

Each week the model reads IMF PortWatch transits, updates a Bayesian belief that the Red Sea will be closed when the
week's cargo reaches it, simulates the joint choices of carrier (transit or divert), exporter (sea or standby air) and
buyer (normal or earlier orders), solves the game and advises the shippers. The replay covers 410 weeks
(1 January 2019 to 8 November 2026).

## Contents

| Path | What it is |
|---|---|
| `game_twin.py` | Model layers: belief (Eq. 1), discrete-event simulation, payoffs (Eqs. 2-4), game solver, carrier calibration (Eq. 6) |
| `corridor_analysis.py` | Shared set-up: parameters, data loading, Table 1 ranges, plotting style |
| `corridor_v3.py` | Everything in the paper: policy replay with an 11-week order lead time (S0-S5, S2R, S2T, S4, S4C), Tables 2-5 and Figures 1-5, verification and validation, robustness, paired replications, Monte Carlo and partial rank correlations |
| `portwatch_twin_data.py` | Downloads the PortWatch series and builds the weekly feed (needs internet access; optional) |
| `data/raw/` | IMF PortWatch daily records: three chokepoints (to 8 Nov 2026) and Chattogram port calls (to 6 Nov 2026), downloaded 12 Nov 2026 |
| `data/processed/` | Weekly feed, port stoppage flags and events, stored weekly model state, parameter table with sources (`literature_parameters.csv`, Table 1) |
| `outputs/paper_outputs_v7/` | The figures, `results.json` and every table behind the paper, as produced by `corridor_v3.py` |

Figure files map to the paper as follows: `fig01` = Figure 1, `fig02` = Figure 2, `fig04` = Figure 3,
`fig06` = Figure 4, `fig07` = Figure 5 (`fig03` and `fig05` are extra figures not used in the paper).

## Running

Python 3.11 or later with numpy, pandas, scipy and matplotlib (tested with Python 3.13, numpy 2.5, pandas 3.0,
scipy 1.18, matplotlib 3.11).

```
pip install -r requirements.txt
python corridor_v3.py            # full analysis, writes outputs/paper_outputs_v7/ (the Monte Carlo is the slow part)
python corridor_v3.py --skip-mc  # everything except the Monte Carlo
python corridor_v3.py --quick    # short check with fewer replications
python corridor_v3.py --figs     # redraw the figures from the saved tables
python corridor_v3.py --reuse-mc # summarise the saved Monte Carlo table instead of re-running it
python portwatch_twin_data.py --out twin_data   # rebuild the feed from PortWatch (optional)
```

All random draws use fixed seeds (simulation: common random numbers per profile; Monte Carlo: `default_rng(2026)`),
so a rerun reproduces the saved tables. The base case should print a gain of the coordinated advice (S4C) of
USD 1,765.1 per container over learning and USD 1,743.2 over the status quo during the crisis:

```
python -c "import corridor_v3 as v; r = v.Corridor(reps=20).run(); print(r['c_gain_vs_learning'], r['c_gain_vs_statusquo'])"
```

## Notes

- The simulation is a Python implementation of the SIMIO model design; all outcomes in the paper come from this code.
- Parameters without a published source are marked "Assumption" in `literature_parameters.csv` and Table 1.

## Data source and licence

- PortWatch data: Source: International Monetary Fund, PortWatch, https://portwatch.imf.org. The raw files are
  redistributed unchanged under the IMF's terms for statistical data (https://www.imf.org/en/about/copyright-and-terms);
  the processed files are derived from them as described in Section 4 of the paper.
- Code: MIT licence (see `LICENSE`).

## Citation

Hossain, M. and Hasan, A.S.M M., A digital twin-driven game-theoretic framework for adaptive supply chain resilience
under disruption and uncertainty: An application to the Bangladesh-EU garment corridor, *Proceedings of the 9th
Bangladesh International Conference on Industrial Engineering and Operations Management*, Dhaka, Bangladesh,
December 26-27, 2026.
