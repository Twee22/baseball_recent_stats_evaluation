"""How well do a batter's last N plate appearances predict the next one?

Outputs (in results/):
  correlation_table.csv      correlation of last-N AVG/OBP/SLG with the next outcome
  correlation_*.png          plots of the above
  recency_by_lag.csv/.png    is a PA 1-10 ago more informative than one 250-500 ago?
  hot_cold.csv               what hot and cold batters actually do next
"""
import os
from concurrent.futures import ProcessPoolExecutor

# One process per metric; without this their BLAS threads fight and run ~3x slower.
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from fetch_data import load_plate_appearances

OUT = "results"
MAX_WINDOW = 250
LONG_WINDOWS = [350, 500, 750, 1000]
LONG_HISTORY = 1000
LAG_BINS = [(1, 5), (6, 10), (11, 25), (26, 50), (51, 100), (101, 250), (251, 500), (501, 1000)]
HOT_WINDOW = 25
N_BOOT = 500
METRICS = ["avg", "obp", "slg"]
COLORS = {"avg": "#2a78d6", "obp": "#1baf7a", "slg": "#e34948"}

HITS = {"single": 1, "double": 2, "triple": 3, "home_run": 4}
WALKS = {"walk", "intent_walk", "hit_by_pitch"}
SAC_FLIES = {"sac_fly", "sac_fly_double_play"}
SAC_BUNTS = {"sac_bunt", "sac_bunt_double_play"}
NOT_A_PA = {"truncated_pa", "ejection", "game_advisory"}


# ----------------------------------- plate appearances

def prepare(events):
    """Add official AVG/OBP/SLG numerators (num_*) and denominators (den_*) to each PA."""
    df = events[~events["events"].isin(NOT_A_PA)].copy()

    # Pitchers hit until 2022. Leaving them in would inflate correlations by making
    # "tell a pitcher from a hitter" part of the task. Two-way players count as hitters.
    batted, pitched = df["batter"].value_counts(), df["pitcher"].value_counts()
    is_pitcher = pitched.reindex(batted.index, fill_value=0) > batted
    df = df[~df["batter"].isin(is_pitcher.index[is_pitcher])]

    e = df["events"]
    hit, walk = e.isin(HITS), e.isin(WALKS)
    no_ab = walk | e.isin(SAC_FLIES | SAC_BUNTS) | (e == "catcher_interf")
    df["num_avg"], df["den_avg"] = hit, ~no_ab
    df["num_obp"], df["den_obp"] = hit | walk, ~(e.isin(SAC_BUNTS) | (e == "catcher_interf"))
    df["num_slg"], df["den_slg"] = e.map(HITS).fillna(0), ~no_ab
    cols = [f"{k}_{m}" for m in METRICS for k in ("num", "den")]
    df[cols] = df[cols].astype(float)
    return df.reset_index(drop=True)


class Series:
    """One metric for all batters, laid end to end (rows sorted by batter, then time)."""

    def __init__(self, df, metric):
        self.num, self.den = df[f"num_{metric}"].to_numpy(), df[f"den_{metric}"].to_numpy()
        self.cnum, self.cden = (np.concatenate([[0], np.cumsum(x)]) for x in (self.num, self.den))
        self.batter = pd.factorize(df["batter"])[0]
        self.n_batters = self.batter.max() + 1
        self.prior = df.groupby("batter").cumcount().to_numpy()  # PAs before this one
        self.game = pd.factorize(df["game_pk"])[0]

    def targets(self, history):
        """PAs that count towards the metric and have at least `history` PAs before them."""
        return np.flatnonzero((self.prior >= history) & (self.den > 0))

    def rate(self, t, near, far):
        """Rate over the PAs from `far` to `near` PAs before t, inclusive (1 = previous PA)."""
        num = self.cnum[t - near + 1] - self.cnum[t - far]
        den = self.cden[t - near + 1] - self.cden[t - far]
        return np.divide(num, den, out=np.full(len(t), np.nan), where=den > 0)


# ----------------------------------- correlation, with batter-level bootstrap

def batter_sums(x, y, batter, n_batters):
    """Per-batter n, x, y, xx, yy, xy sums, skipping NaN x. `batter` must be sorted."""
    ok = ~np.isnan(x)
    x, y = np.where(ok, x, 0), np.where(ok, y, 0)
    starts = np.flatnonzero(np.diff(batter, prepend=-1))
    out = np.zeros((6, n_batters))
    for i, v in enumerate((ok.astype(float), x, y, x*x, y*y, x*y)):
        out[i, batter[starts]] = np.add.reduceat(v, starts)
    return out


def corr_from_sums(s):
    n, x, y, xx, yy, xy = s
    return (n*xy - x*y) / np.sqrt((n*xx - x*x) * (n*yy - y*y))


def boot_weights(n_batters):
    """Resample whole batters: one batter's PAs are not independent observations."""
    rng = np.random.default_rng(0)
    return rng.multinomial(n_batters, np.full(n_batters, 1/n_batters), N_BOOT).T.astype(float)


def corr_ci(s, w):
    lo, hi = np.nanpercentile(corr_from_sums(s @ w), [2.5, 97.5])
    return corr_from_sums(s.sum(axis=1)), lo, hi


def window_correlations(s, windows, history):
    # The same target PAs are used for every window, so windows are comparable.
    t, w = s.targets(history), boot_weights(s.n_batters)
    rows = []
    for n in windows:
        r, lo, hi = corr_ci(batter_sums(s.rate(t, 1, n), s.num[t], s.batter[t], s.n_batters), w)
        rows.append({"window": n, "corr": r, "lo": lo, "hi": hi, "n_targets": len(t)})
    return pd.DataFrame(rows)


def lag_correlations(s):
    """Average correlation between a PA and a single PA k earlier, by distance k.

    If only fixed talent mattered this would be flat. A bump at short lags is recent
    form (plus shared context). Pairs from the same game share a pitcher and a park,
    so they are left out.
    """
    t, w = s.targets(LONG_HISTORY), boot_weights(s.n_batters)
    y, b, g = s.num[t], s.batter[t], s.game[t]
    rows = []
    for lo_lag, hi_lag in LAG_BINS:
        total = 0
        for k in np.unique(np.linspace(lo_lag, hi_lag, 25).astype(int)):  # up to 25 lags per bin
            p = t - k
            x = np.where((s.den[p] > 0) & (s.game[p] != g), s.num[p], np.nan)
            total = total + batter_sums(x, y, b, s.n_batters)
        r, lo, hi = corr_ci(total, w)
        rows.append({"lag_from": lo_lag, "lag_to": hi_lag, "corr": r, "lo": lo, "hi": hi})
    return pd.DataFrame(rows)


def hot_cold(s):
    """What batters do next when their last 25 PAs were far above or below their norm.

    Hot/cold is judged against PAs 526-1025 ago, but the outcome is compared with PAs
    26-525 ago. Using one baseline for both would fake a hot hand: "hot" would partly
    select batters whose baseline was unluckily low, who then beat it by default.
    """
    t = s.targets(LONG_HISTORY + HOT_WINDOW)
    mid = HOT_WINDOW + LONG_HISTORY // 2
    recent, base = s.rate(t, 1, HOT_WINDOW), s.rate(t, HOT_WINDOW + 1, mid)
    selection = s.rate(t, mid + 1, HOT_WINDOW + LONG_HISTORY)
    d = pd.DataFrame({"recent": recent, "baseline": base, "selection": selection, "next": s.num[t], "batter": s.batter[t]}).dropna()
    pct = (d["recent"] - d["selection"]).rank(pct=True)
    d["group"] = pd.cut(pct, [0, .1, .9, 1], labels=["coldest 10%", "middle 80%", "hottest 10%"])
    out = d.groupby("group", observed=True).agg(
        n=("next", "size"), recent=("recent", "mean"), baseline=("baseline", "mean"), next=("next", "mean"))

    # Hot-minus-cold gap in (next - baseline), with a batter-level bootstrap interval
    d["resid"] = d["next"] - d["baseline"]
    w = boot_weights(s.n_batters)
    means = {}
    for name in ("hottest 10%", "coldest 10%"):
        q = d[d["group"] == name]
        n = np.bincount(q["batter"], minlength=s.n_batters)
        r = np.bincount(q["batter"], q["resid"], s.n_batters)
        means[name] = np.append((r @ w) / (n @ w), r.sum() / n.sum())
    gap = means["hottest 10%"] - means["coldest 10%"]
    out["hot_minus_cold"], (out["gap_lo"], out["gap_hi"]) = gap[-1], np.percentile(gap[:-1], [2.5, 97.5])
    return out.reset_index()


def analyse(args):
    df, metric = args
    s = Series(df, metric)
    return {"short": window_correlations(s, range(1, MAX_WINDOW + 1), MAX_WINDOW),
            "long": window_correlations(s, [1, 5, 10, 25, 50, 100, 250] + LONG_WINDOWS, LONG_HISTORY),
            "lag": lag_correlations(s),
            "hot": hot_cold(s)}


# ----------------------------------- plots

def style(ax, title, xlabel, ylabel):
    ax.set_title(title, loc="left")
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.grid(True, color="#e5e5e5", lw=.8)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False)


def save(fig, name):
    fig.tight_layout()
    fig.savefig(f"{OUT}/{name}", dpi=130)
    plt.close(fig)


def plot_windows(table, lo, hi):
    fig, ax = plt.subplots(figsize=(9, 5.2))
    for m in METRICS:
        d = table[(table["metric"] == m) & table["window"].between(lo, hi)]
        ax.plot(d["window"], d["corr"], color=COLORS[m], lw=2, label=m.upper())
        ax.fill_between(d["window"], d["lo"], d["hi"], color=COLORS[m], alpha=.13, lw=0)
    ax.set_xlim(lo, hi)
    ax.set_ylim(bottom=0)
    style(ax, f"How well the last N plate appearances predict the next one (N = {lo}–{hi})",
          "N, prior plate appearances (shading: 95% interval)", "Correlation with next outcome")
    save(fig, f"correlation_{lo}_{hi}.png")


def plot_lags(table):
    fig, ax = plt.subplots(figsize=(9, 5.2))
    for i, m in enumerate(METRICS):
        d = table[table["metric"] == m]
        ax.errorbar(np.arange(len(d)) + (i - 1) * .12, d["corr"],
                    yerr=[d["corr"] - d["lo"], d["hi"] - d["corr"]],
                    color=COLORS[m], marker="o", lw=2, elinewidth=1.2, label=m.upper())
    ax.set_xticks(range(len(LAG_BINS)), [f"{a}–{b}" for a, b in LAG_BINS])
    ax.set_ylim(bottom=min(0, table["lo"].min()))
    style(ax, "Information in a single past plate appearance, by how long ago it was",
          "Plate appearances ago (same game excluded; bars: 95% interval)", "Correlation with next outcome")
    save(fig, "recency_by_lag.png")


# ----------------------------------- main

def main():
    os.makedirs(OUT, exist_ok=True)
    print("Loading plate appearances...")
    df = prepare(load_plate_appearances())
    print(f"{len(df):,} PAs, {df['batter'].nunique():,} batters, {df['game_pk'].nunique():,} games")

    print("Analysing...")
    keep = ["batter", "game_pk"]
    with ProcessPoolExecutor(3) as ex:
        res = dict(zip(METRICS, ex.map(
            analyse, [(df[keep + [f"num_{m}", f"den_{m}"]], m) for m in METRICS])))
    tables = {k: pd.concat([res[m][k].assign(metric=m) for m in METRICS], ignore_index=True)
              for k in ("short", "long", "lag", "hot")}

    for k, name in [("short", "correlation_table"), ("long", "correlation_long_windows"),
                    ("lag", "recency_by_lag"), ("hot", "hot_cold")]:
        t = tables[k]
        t[["metric"] + [c for c in t if c != "metric"]].round(5).to_csv(f"{OUT}/{name}.csv", index=False)
    for lo, hi in [(1, MAX_WINDOW), (1, 10), (11, MAX_WINDOW)]:
        plot_windows(tables["short"], lo, hi)
    plot_lags(tables["lag"])

    s = tables["short"]
    print(s[s["window"].isin([1, 5, 10, 25, 50, 100, 250])].round(4).to_string(index=False))
    for k in ("long", "lag", "hot"):
        print(f"\n{k}\n{tables[k].round(4).to_string(index=False)}")


if __name__ == "__main__":
    main()
