"""Offline tests for the live edge tool. Run: py -m unittest tests.test_live_edge -v

No network: odds payloads are built in the shape of each vendor's public docs,
and the live feed is a fake. The parity test pins the Python port to values
computed by the app's own TypeScript (predict.ts / seriesState.ts, plus the
live.ts liveProba formula) against the app's v1.4.0 artifacts.
"""
import json
import sys
import time
import unittest
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

import live_odds  # noqa: E402
from live_engine import (Model, Quote, Series, american_to_decimal, decimal_to_american,  # noqa: E402
                         evaluate, min_american_for_edge)
from live_odds import MatchKey, parse_kalshi, parse_oddspapi, parse_polymarket  # noqa: E402

APP_ARTIFACTS = ROOT.parent / "lol-predictor-app" / "src" / "data" / "phone_artifacts.json"
MODEL = Model.load(ROOT / "model" / "phone_artifacts.json")
KEY = MatchKey("Gen.G", "Bilibili Gaming", 2)


class Parity(unittest.TestCase):
    @unittest.skipUnless(APP_ARTIFACTS.exists(), "app repo not checked out next to the model repo")
    def test_matches_app_typescript(self):
        ts = json.loads((ROOT / "tests" / "fixtures" / "live_parity_app_v1.4.0.json").read_text())
        m = Model.load(APP_ARTIFACTS)
        pairs = [("Gen.G", "Bilibili Gaming"), ("T1", "Hanwha Life Esports"), ("G2 Esports", "Team Liquid")]
        for (b, r), want in zip(pairs, ts["pre"]):
            self.assertAlmostEqual(m.pregame_blue(b, r), want, places=12)
        cases = [(0.6, 3.2, 4, 15), (0.45, -5.1, -6, 20), (0.55, 1.0, 2, 10), (0.7, -2, 1, 25)]
        for c, want in zip(cases, ts["live"]):
            self.assertAlmostEqual(m.live_blue(*c), want, places=12)
        s = Series.start(m, "Gen.G", "Bilibili Gaming", 5)
        self.assertAlmostEqual(s.series_p(), ts["series0"], places=12)
        s = s.record(1, True, True, 0.8)
        self.assertAlmostEqual(s.series_p(), ts["series1"], places=12)
        s.next_blue_a = False
        self.assertAlmostEqual(s.series_p(), ts["series1b"], places=12)
        self.assertAlmostEqual(s.next_map_p(), ts["map2"], places=12)
        s = s.record(2, False, False, 0.3)
        self.assertAlmostEqual(s.series_p(), ts["series2"], places=12)


class Engine(unittest.TestCase):
    def test_odds_conversions(self):
        self.assertEqual(decimal_to_american(american_to_decimal(-167)), -167)
        self.assertEqual(decimal_to_american(american_to_decimal(128)), 128)
        # 60% model, 5% edge needs decimal 1.75 = -133
        self.assertEqual(min_american_for_edge(0.60), -133)

    def test_live_series_moves_with_map(self):
        s = Series.start(MODEL, "Gen.G", "Bilibili Gaming", 5, a=1, b=1)
        base = s.series_p()
        self.assertGreater(s.series_p(0.9), base)
        self.assertLess(s.series_p(0.1), base)
        # current map certain -> equals between-maps value at the next score
        up = Series.start(MODEL, "Gen.G", "Bilibili Gaming", 5, a=2, b=1)
        up.prev_win = 1
        self.assertAlmostEqual(s.series_p(1.0), (0.378 * up._dp(2, 1, True, 1, {}) +
                                                 0.622 * up._dp(2, 1, False, 1, {})), places=9)

    def test_below_10_min_is_pregame(self):
        self.assertEqual(MODEL.live_blue(0.58, 3.0, 2, 7.5), 0.58)

    def _q(self, dec, team="Gen.G", bettable=True, age=5.0, src="oddspapi:bet365"):
        return Quote(src, "series", team, dec, None, age, bettable)

    def test_rule_favourite_bet(self):
        v = evaluate(self._q(2.0), 0.62, best_of=3, model=MODEL)
        self.assertEqual(v.label, "BET")
        self.assertLessEqual(v.frac, 0.5)  # in-play cap
        self.assertAlmostEqual(v.stake, round(0.24 * v.frac * 100, 2))

    def test_rule_underdog_quarter_and_cap(self):
        v = evaluate(self._q(2.8), 0.40, best_of=3, model=MODEL)  # ROI +12%
        self.assertEqual(v.label, "BET")
        self.assertEqual(v.frac, 0.25)
        v = evaluate(self._q(3.5), 0.40, best_of=3, model=MODEL)  # ROI +40%
        self.assertEqual(v.label, "SKIP dog >20%")
        self.assertEqual(v.stake, 0)

    def test_rule_stale_bo1_noedge_refonly(self):
        self.assertEqual(evaluate(self._q(2.0, age=300), 0.62, best_of=3, model=MODEL).label, "STALE")
        self.assertEqual(evaluate(self._q(2.0), 0.62, best_of=1, model=MODEL).label, "SKIP Bo1")
        self.assertEqual(evaluate(self._q(1.6), 0.62, best_of=3, model=MODEL).label, "no edge")
        v = evaluate(self._q(2.0, bettable=False, src="kalshi"), 0.62, best_of=3, model=MODEL)
        self.assertEqual((v.label, v.stake), ("ref only", 0.0))

    def test_sharp_disagrees_halves(self):
        a = evaluate(self._q(2.0), 0.66, best_of=3, model=MODEL)
        b = evaluate(self._q(2.0), 0.66, best_of=3, model=MODEL, sharp_fair_p=0.45)
        self.assertLess(b.frac, a.frac)
        self.assertIn("disagrees", b.note)


def iso(ts):
    return datetime.fromtimestamp(ts, timezone.utc).isoformat().replace("+00:00", "Z")


class Parsers(unittest.TestCase):
    def test_kalshi(self):
        now = time.time()
        rows = [
            {"event_ticker": "KXLOLGAME-26NOV141600GENBLG", "yes_sub_title": "Gen.G", "status": "active",
             "yes_bid_dollars": "0.4100", "yes_ask_dollars": "0.4300", "updated_time": iso(now - 3)},
            {"event_ticker": "KXLOLGAME-26NOV141600GENBLG", "yes_sub_title": "Bilibili Gaming", "status": "active",
             "yes_bid_dollars": "0.5700", "yes_ask_dollars": "0.5900", "updated_time": iso(now - 3)},
            {"event_ticker": "KXLOLGAME-26NOV141600T1HLE", "yes_sub_title": "T1", "status": "active",
             "yes_bid_dollars": "0.5", "yes_ask_dollars": "0.52"},
        ]
        q = parse_kalshi(rows, MODEL, KEY, "series", now=now)
        self.assertEqual(len(q), 2)
        gen = next(x for x in q if x.team == "Gen.G")
        self.assertAlmostEqual(gen.decimal, 1 / 0.43)
        self.assertAlmostEqual(gen.fair_p, 0.42)
        self.assertFalse(gen.bettable)
        self.assertLess(gen.age_s, 10)

    def test_kalshi_map_filter(self):
        rows = []
        for n in (1, 2):
            for t, p in (("Gen.G", 0.6), ("Bilibili Gaming", 0.4)):
                rows.append({"event_ticker": f"KXLOLMAP-26NOV141600GENBLG-{n}", "yes_sub_title": t,
                             "yes_bid_dollars": str(p - 0.01), "yes_ask_dollars": str(p + 0.01)})
        q = parse_kalshi(rows, MODEL, KEY, "map")
        self.assertEqual({x.market for x in q}, {"map2"})

    def test_polymarket(self):
        ev = [{"slug": "lol-gen-blg-2026-11-14", "markets": [
            {"question": "LoL: Gen.G vs Bilibili Gaming (BO5)", "outcomes": '["Gen.G", "Bilibili Gaming"]',
             "outcomePrices": '["0.44", "0.56"]', "bestBid": 0.43, "bestAsk": 0.45},
            {"question": "LoL: Gen.G vs Bilibili Gaming - Game 2 Winner", "outcomes": '["Gen.G", "Bilibili Gaming"]',
             "outcomePrices": '["0.7", "0.3"]', "bestBid": 0.69, "bestAsk": 0.71},
            {"question": "LoL: Gen.G vs Bilibili Gaming - Game 1 Winner", "outcomes": '["Gen.G", "Bilibili Gaming"]',
             "outcomePrices": '["1", "0"]', "closed": True},
        ]}, {"slug": "nba-x", "markets": []}]
        q = parse_polymarket(ev, MODEL, KEY)
        self.assertEqual(sorted((x.market, x.team) for x in q),
                         [("map2", "Bilibili Gaming"), ("map2", "Gen.G"),
                          ("series", "Bilibili Gaming"), ("series", "Gen.G")])
        blg = next(x for x in q if x.market == "series" and x.team == "Bilibili Gaming")
        self.assertAlmostEqual(blg.decimal, 1 / (1 - 0.43))

    def test_polymarket_skips_settled(self):
        ev = [{"slug": "lol-gen-blg-2026-08-01", "markets": [
            {"question": "LoL: Gen.G vs Bilibili Gaming (BO1)", "groupItemTitle": "Match Winner",
             "outcomes": '["Gen.G", "Bilibili Gaming"]', "outcomePrices": '["1", "0"]',
             "bestBid": 0.999, "bestAsk": 1, "sportsMarketType": "moneyline"}]}]
        self.assertEqual(parse_polymarket(ev, MODEL, KEY), [])

    def test_oddspapi(self):
        now = time.time()
        fixture = {"fixtureId": "id1800", "participant1Name": "Gen.G", "participant2Name": "Bilibili Gaming"}
        odds = {"bookmakerOdds": {
            "pinnacle": {"markets": {"181": {"outcomes": {
                "181": {"players": {"0": {"price": 2.30, "changedAt": iso(now - 20)}}},
                "182": {"players": {"0": {"price": 1.65, "changedAt": iso(now - 20)}}}}}}},
            "bet365": {"markets": {"181": {"outcomes": {
                "181": {"players": {"0": {"price": 2.50, "changedAt": iso(now - 30)}}},
                "182": {"players": {"0": {"price": 1.53, "changedAt": iso(now - 30)}}}}}}},
            "1xbet": {"suspended": True},
        }}
        q = parse_oddspapi(fixture, odds, MODEL, KEY, now=now)
        self.assertEqual(len(q), 4)
        pin = next(x for x in q if x.source == "oddspapi:pinnacle" and x.team == "Gen.G")
        self.assertTrue(pin.bettable)
        self.assertAlmostEqual(pin.fair_p, (1 / 2.3) / (1 / 2.3 + 1 / 1.65))
        self.assertEqual(parse_oddspapi({**fixture, "participant2Name": "T1"}, odds, MODEL, KEY), [])

    def test_budget_caps(self):
        import tempfile
        with tempfile.TemporaryDirectory() as d:
            b = live_odds.Budget(Path(d) / "b.json", 2)
            self.assertTrue(b.take() and b.take())
            self.assertFalse(b.take())
            self.assertFalse(live_odds.Budget(Path(d) / "b.json", 2).take())  # persisted


class FakeFeed:
    """Bo3 GEN vs BLG, game 2 live at ~15 min with GEN (blue) ahead."""

    def __init__(self, t0):
        self.t0 = t0

    def live_matches(self):
        return [{"matchId": "m1", "league": "Test", "bestOf": 3, "teams": [
            {"code": "GEN", "name": "Gen.G", "result": {"gameWins": 1}},
            {"code": "BLG", "name": "Bilibili Gaming", "result": {"gameWins": 0}}]}]

    def event(self, mid):
        return {"match": {"teams": [{"id": "a", "code": "GEN"}, {"id": "b", "code": "BLG"}], "games": [
            {"number": 1, "id": "g1", "state": "completed", "teams": [{"id": "a", "side": "blue"}, {"id": "b", "side": "red"}]},
            {"number": 2, "id": "g2", "state": "inProgress", "teams": [{"id": "a", "side": "blue"}, {"id": "b", "side": "red"}]},
            {"number": 3, "id": "g3", "state": "unstarted", "teams": []}]}}

    def game_start(self, gid):
        return None  # first-frames window unavailable: exercises the gold fallback

    def window(self, gid, latest=True):
        frames = []
        for i in range(10):
            t = self.t0 + i * 1
            frames.append({"rfc460Timestamp": iso(t), "gameState": "in_game",
                           "blueTeam": {"totalGold": 29000, "totalKills": 8, "towers": 3, "barons": 0, "dragons": ["ocean"]},
                           "redTeam": {"totalGold": 25000, "totalKills": 4, "towers": 1, "barons": 0, "dragons": []}})
        return {"frames": frames, "gameMetadata": {"blueTeamMetadata": {"participantMetadata": [{"championId": "Rumble"}]},
                                                   "redTeamMetadata": {"participantMetadata": [{"championId": "Azir"}]}}}


class WatcherOffline(unittest.TestCase):
    def test_clock_from_first_frames(self):
        import live_edge
        args = SimpleNamespace(no_oddspapi=True, oddspapi_cap=200, oddspapi_every=600, odds_every=10**9,
                               bankroll=100.0, max_age=60.0, minutes_offset=None)
        feed = FakeFeed(time.time() - 9)
        feed.game_start = lambda gid: feed.t0 - 22 * 60
        w = live_edge.Watcher(args, MODEL, feed, feed.live_matches()[0])
        w.log = Path("/tmp/live_edge_test.jsonl")
        w.odds_at = time.time()
        s = w.poll()
        self.assertTrue(21.5 < s["game"]["minutes"] < 22.5, s["game"]["minutes"])
        self.assertEqual(s["game"]["bucket"], 20)

    def test_one_poll_end_to_end(self):
        import live_edge
        args = SimpleNamespace(no_oddspapi=True, oddspapi_cap=200, oddspapi_every=600, odds_every=0,
                               bankroll=100.0, max_age=60.0, minutes_offset=None)
        feed = FakeFeed(time.time() - 9)
        now = time.time()

        def fake_kalshi(model, key):
            return [Quote("kalshi", "series", "Gen.G", 1 / 0.80, 0.79, 2.0),
                    Quote("kalshi", "series", "Bilibili Gaming", 1 / 0.22, 0.21, 2.0)]

        orig = (live_odds.fetch_kalshi, live_odds.fetch_polymarket)
        live_odds.fetch_kalshi = fake_kalshi
        live_odds.fetch_polymarket = lambda m, k: []
        try:
            w = live_edge.Watcher(args, MODEL, feed, feed.live_matches()[0])
            w.log = Path("/tmp/live_edge_test.jsonl")
            s = w.poll()
        finally:
            live_odds.fetch_kalshi, live_odds.fetch_polymarket = orig
        g = s["game"]
        self.assertEqual(g["number"], 2)
        # joined mid-game: clock back-dated from gold, (27000-2500)/1650 ~ 14.8 min
        self.assertTrue(13.5 < g["minutes"] < 16.5, g["minutes"])
        self.assertGreater(g["live_p_blue"], g["pre_p_blue"])
        self.assertGreater(s["series_p_a"], 0.5)
        self.assertEqual(len(s["verdicts"]), 2)
        text = w.render(s)
        self.assertIn("min price 5% edge", text)
        self.assertIn("ref only", text)
        del now


if __name__ == "__main__":
    unittest.main()
