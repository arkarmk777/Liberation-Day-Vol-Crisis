# Liberation Day Volatility Crisis

[Read the 10-page report](report/report.pdf) · [Explore the figures](figures/) · [Inspect the results](results/) · [Review the hedge test](src/ldvol/hedging.py)

How did S&P 500 options reprice through the April 2025 tariff crash, and which of the numbers can be trusted once the listed strikes no longer cover the left tail?

Between 2 and 7 April 2025 the S&P 500 future fell 15.2%. By the close on 9 April, the day the 90-day tariff pause was announced, it had recovered 74% of that. This project uses three-second option quotes to measure how that was priced: implied volatility, SABR fits, risk-neutral distributions, a volatility index built from scratch, and what the smile's behaviour means for hedging.

![ES future and volatility indices, 1 to 10 April 2025](figures/fig1_overview.png)

*Grey bands are overnight sessions. The black line is where the data switch from the April to the May option expiry. A: tariffs announced. B: China retaliates. C: false pause report. D: China raises its tariff again. E: 90-day pause.*

The brief, event calendar and market data came from QF620 Stochastic Modelling in Finance. The code and report were written with an AI coding assistant (Claude).

## Findings

- **The crash came in two legs.** VIX went from 21.4 at the close on 2 April to a highest recorded 60.1 on 7 April. Within the April expiry, at-the-money volatility rose from 19.7% to 44.3% in two sessions. The first leg lifted the whole smile; the second, on the day China retaliated, also steepened it.
- **The distribution widened as well as shifted.** The risk-neutral probability of SPX settling below 5000 in mid-April went from 1% to 33%.
- **A Black-76 delta missed by a predictable amount.** At-the-money volatility moved 1.9 times as much as a fixed smile implies (the skew stickiness ratio). Correcting for that, using only earlier sessions, cut the squared error of a five-minute hedge by 41% (95% interval 30% to 54%), at mid prices and before costs.
- **SABR described the stressed May smile well and the calm April smile poorly.** Median error is 0.49 volatility points in the April expiry and 0.24 in May. Before 4 April only 14% to 39% of fitted points sat inside the bid-ask spread. Part of the later improvement is simply wider spreads.
- **Volatility followed the market; a pull back to its mean could not be shown.** The index moved about -7.2% per +1% in the future in the April expiry and -4.5% in May. A regression suggests a half-life of about 118 minutes, but simulated random walks look the same (p = 0.80). The test is weak: it would catch a true two-hour half-life only 38% of the time.
- **The rebound that held started at 13:18 to 13:19 on 9 April.** At-the-money volatility fell from 39% to about 31% in some ten minutes. An earlier rally on 7 April, on a false report, reversed within half an hour.

## Why the change of expiry matters

Each date has only one option expiry, and it changes over the weekend of 5 and 6 April from about 13 to 39 days. Across that weekend at-the-money volatility went from 45.4% to 45.2%, as if nothing had happened, while VIX went from 45.3 to 60.1. Levels, skews, densities and SABR parameters are therefore compared only within an expiry.

## Run the tests

Use Python 3.12 or 3.13 in a virtual environment. The tests use synthetic quotes and check the published results without requiring the course files.

```bash
python -m pip install -r requirements.txt
python -m pip install -e . --no-deps
python -m pytest -q
```

For the full set of pinned dependencies, use `requirements-lock.txt` in the first command. The [synthetic example](tests/test_e2e.py) builds option quotes from a known SABR smile and checks whether the fitted parameters recover the inputs.

## Rebuild the historical study

The public release excludes the source quotes and original course calendar. With local copies of both, run the following from the repository root. The standard run overwrites the generated tables, figures, report and README.

```bash
python -m ldvol --data-dir /path/to/data --events /path/to/events.csv
```

The event CSV uses Eastern time and requires the columns `Date_ET` (DD/MM/YYYY), `Time_ET` (HH:MM), `Country_or_Actor`, `Event_Type` and `Event_Description`. Without `--events`, the program looks for `data/events/2025_Liberation_Day_Tariff_Main_Events.csv` in this repository.

The quote directory should follow this layout.

```text
data/RTH/2025-04-02_assets.csv                 time, SPX, ES_BID, ES_ASK, VIX
data/RTH/2025-04-02_call_bid_20250416.csv      time, then one column per strike (4600 to 6600)
data/RTH/..._call_ask_..., _put_bid_..., _put_ask_...
data/ETH/...                                   same names, 20:15 to 09:15 the next day
```

The PDF build needs `pdflatex`. Add `--no-pdf` to skip compilation or `--settlement pm` to test the alternate settlement convention in `results/pm/` without replacing the main report. The [configuration](src/ldvol/config.py) lists the 15 required sessions.

## How it works

| Module | Purpose |
|---|---|
| `config.py` | Paths, conventions and main parameters |
| `data.py` | Loading, session handling, clean snapshots |
| `black.py`, `smile.py` | Black-76 implied volatility; forwards from put-call parity |
| `volindex.py` | VIX-style index with an explicit estimate of the unlisted tails |
| `sabr.py` | Hagan calibration, and a Monte Carlo check of Hagan's formula |
| `density.py` | Non-negative Breeden-Litzenberger densities; SVI cross-check |
| `dynamics.py` | Unit-root simulation, volatility-return regression, model comparison |
| `hedging.py` | Hedging error of a Black-76 delta, with and without a skew correction |
| `events.py` | Event windows, coverage and time-stamp audit |
| `analysis.py`, `figures.py`, `report.py`, `pipeline.py` | The study, charts, report numbers, entry point |

Numbers in the report and in this README are filled in from the results tables by templates in `report/`.

## Limitations

- Listed strikes stop at 4600. At the low, 27% of the risk-neutral mass is below that, so the index depends on an extrapolated tail. The index then reads 35.6% from listed strikes alone and 54.0% with the tail.
- There are no data from 16:15 to 20:15, which hides much of the reaction to the 2 April announcement, or from the night of 9 April.
- 15 sessions in one crisis are a small sample. The dynamics describe this episode and nothing wider.
- The options are assumed to be AM-settled. If they are PM-settled, volatilities are 1% to 3% higher in relative terms and densities are unchanged.
- Some event time stamps disagree with prices, and the report says which.
- The hedging test uses mid prices and ignores trading costs. There is no trading strategy or backtest here.
