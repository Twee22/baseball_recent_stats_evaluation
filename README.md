# MLB Rolling Plate Appearance Analysis

How well do a batter's last N plate appearances predict the next one, and does recent
form tell you anything that a longer track record doesn't?

Data: Statcast, every regular-season game 2013–2023 (1.86M plate appearances, 1,748 batters).

## Answer

**Recent form is a very weak predictor. The more history you use, the better.**

Correlation between the last N plate appearances and the next outcome:

| Last N PAs | AVG | OBP | SLG |
|---:|---:|---:|---:|
| 1 | .007 | .014 | .009 |
| 10 | .012 | .019 | .016 |
| 25 | .016 | .022 | .021 |
| 50 | .021 | .027 | .027 |
| 100 | .026 | .033 | .033 |
| 250 | .035 | .040 | .042 |

![Correlation by window](results/correlation_1_250.png)

- **There is no best short window.** Correlation climbs all the way to 250. Extending it
  (on batters with 1,000+ prior PAs) it levels off at around 750–1,000 PAs, at .043–.048.
- **All of these are small**, because a single plate appearance is mostly luck. The curve
  rises mainly because more PAs measure a batter's *talent* better, not his form.

**There is a small real effect of being hot or cold.** Comparing batters whose last 25 PAs
were furthest above and below their own norm:

| | Last 25 PAs, hot vs cold | Next PA, hot minus cold, after allowing for their own baselines (95% interval) |
|---|---|---|
| AVG | .430 vs .109 | +.006 (.002 to .011) |
| OBP | .502 vs .170 | +.016 (.011 to .020) |
| SLG | .827 vs .160 | +.023 (.015 to .031) |

So only about 2–5% of a hot/cold gap carries over to the next PA. In the same way, a single
PA from the last 5 says about twice as much as one from 500–1,000 ago:

![Information by recency](results/recency_by_lag.png)

This is an upper limit on a true "hot hand": opponents, parks, injuries and the
league's scoring level also persist over a few weeks, and are not adjusted for.

## Running it

```bash
pip install -r requirements.txt
python recent_stats_evaluation.py   # downloads data on the first run (slow), then takes 1–2 min
python -m unittest                  # checks on synthetic data
```

The first run downloads 11 seasons from Baseball Savant into two CSVs, which are not
committed: `statcast_data.csv` (days 1–28 of each month) and `statcast_month_ends.csv`
(days 29–31). Later runs reuse them. To change the seasons, edit `START_YEAR` and
`END_YEAR` in `fetch_data.py` and move both CSVs away first, or the old data is reused.

## Files

| File | What it is |
|---|---|
| `fetch_data.py` | Downloads the data and loads it as one row per plate appearance |
| `recent_stats_evaluation.py` | Runs the analysis and draws the charts |
| `test_analysis.py` | Tests, including simulated batters with and without streaks |
| `results/correlation_table.csv` | Correlations with 95% intervals for every window, 1–250 |
| `results/correlation_long_windows.csv` | The same for selected windows up to 1,000 PAs |
| `results/recency_by_lag.csv` | How informative one past PA is, by how long ago it was |
| `results/hot_cold.csv` | What hot and cold batters did next |
| `results/*.png` | Charts of the correlations (1–250, 1–10, 11–250) and of recency |

## Method

- One row per completed plate appearance, regular season only. Pitchers' batting is excluded.
- Official definitions: AVG and SLG are per at-bat, OBP excludes sacrifice bunts.
- Windows only look backwards, never mix batters, and do run across seasons.
- Every window size is tested on the same target PAs (those with 250+ prior PAs), so
  windows can be compared. This leaves out batters with short careers.
- 95% intervals resample whole batters, since one batter's PAs are not independent.
- Hot/cold is judged against PAs 526–1,025 ago, while the result is compared with PAs
  26–525 ago. Using one baseline for both would create a fake hot hand.

## Limitations

- The data ends with the 2023 season.
- Nothing is adjusted for the pitcher, park, platoon matchup or injuries.
- Batters with fewer than 250 prior PAs in the data are never predicted, and the
  long-window, recency and hot/cold results need 1,000 or more. They describe
  established hitters.
