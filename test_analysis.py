"""Checks on synthetic data: python -m unittest"""
import unittest

import numpy as np
import pandas as pd

import recent_stats_evaluation as r


def events(ev, batter=1, game=None):
    n = len(ev)
    return pd.DataFrame({"events": ev, "batter": batter, "pitcher": 999_999 + np.arange(n),
                         "game_pk": np.arange(n) // 4 if game is None else game})


class Tests(unittest.TestCase):
    def test_official_stats(self):
        d = r.prepare(events(["single", "home_run", "walk", "intent_walk", "sac_fly", "sac_bunt",
                              "strikeout", "field_error", "truncated_pa", "catcher_interf"]))
        s = d.filter(regex="num|den").sum()
        self.assertEqual((s.num_avg, s.den_avg), (2, 4))
        self.assertEqual((s.num_obp, s.den_obp), (4, 7))
        self.assertEqual((s.num_slg, s.den_slg), (5, 4))

    def test_pitchers_dropped(self):
        a, b = events(["single"] * 5, batter=1), events(["single"] * 2, batter=2)
        a["pitcher"] = 2
        self.assertEqual(set(r.prepare(pd.concat([a, b])).batter), {1})

    def test_windows_match_brute_force(self):
        rng = np.random.default_rng(1)
        ev = lambda n: list(rng.choice(["single", "double", "walk", "strikeout", "sac_bunt"], n))
        d = r.prepare(pd.concat([events(ev(40), 1), events(ev(50), 2)]))
        for m in r.METRICS:
            s, n = r.Series(d, m), 7
            t = s.targets(n)
            xs = []
            for i in t:
                w = d.iloc[i-n:i]                       # strictly before the target
                self.assertEqual(set(w.batter), {d.batter[i]})  # never crosses batters
                xs.append(w[f"num_{m}"].sum() / w[f"den_{m}"].sum())
            np.testing.assert_allclose(s.rate(t, 1, n), xs)
            got = r.window_correlations(s, [n], n)["corr"][0]
            self.assertAlmostEqual(got, np.corrcoef(xs, s.num[t])[0, 1])

    def simulate(self, streaky):
        """400 batters x 2000 PAs with fixed talent, optionally plus drifting form."""
        rng = np.random.default_rng(2)
        p = np.repeat(rng.normal(.25, .03, (400, 1)), 2000, axis=1)
        if streaky:
            p += np.repeat(rng.normal(0, .08, (400, 100)), 20, axis=1)
        d = pd.DataFrame({"batter": np.repeat(np.arange(400), 2000),
                          "game_pk": np.tile(np.arange(2000) // 4, 400),
                          "num_avg": (rng.random(p.shape) < p).ravel().astype(float), "den_avg": 1.0})
        s = r.Series(d, "avg")
        return r.lag_correlations(s), r.hot_cold(s)

    def test_no_streakiness_found_when_none_exists(self):
        lag, hot = self.simulate(False)
        self.assertLess(abs(lag["corr"][0] - lag["corr"].iloc[-1]), .005)
        self.assertLess(abs(hot.hot_minus_cold[0]), .007)

    def test_streakiness_found_when_it_exists(self):
        lag, hot = self.simulate(True)
        self.assertGreater(lag["corr"][0], 2 * lag["corr"].iloc[-1])
        self.assertGreater(hot.gap_lo[0], .03)


if __name__ == "__main__":
    unittest.main()
