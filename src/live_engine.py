"""Live win probability + edge engine (stdlib only, no sklearn/joblib).

Ports the app's served math (lol-predictor-app src/model/predict.ts, live.ts,
seriesState.ts, kelly.ts) to Python so the live edge tool can run on the PC
from model/phone_artifacts.json alone:

  pre-game per-map p   standardized LR + isotonic (nodraft model, like the
                       app's Live tab; bans are not in the feed)
  live per-map p       per-bucket LR on [pre_logit, golddiff_k*2, killdiff]
                       + isotonic (the 2x is the app's serve-time correction)
  series p             stateful series model: Bayesian update per finished
                       map + backward-induction DP over remaining maps, with
                       the live per-map p used for the map in progress
  edge / stake         ROI edge = p*decimal - 1, Kelly in $ on a bankroll,
                       alert rule from the handoff (section 8), American odds
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass, field, replace
from pathlib import Path

LIVE_BUCKETS = (10, 15, 20, 25)
LOSER_BLUE_PROB = 0.622
SIGMA0_DEFAULT = 0.5
PREV_WIN_COEF = 0.14


def sigmoid(z: float) -> float:
    return 1.0 / (1.0 + math.exp(-z))


def logit(p: float) -> float:
    c = min(max(p, 1e-6), 1 - 1e-6)
    return math.log(c / (1 - c))


# --------------------------------------------------------------------------
# odds helpers
# --------------------------------------------------------------------------

def american_to_decimal(a: float) -> float | None:
    if a is None or not math.isfinite(a) or a == 0:
        return None
    return 1 + 100 / abs(a) if a < 0 else 1 + a / 100


def decimal_to_american(d: float) -> int | None:
    if d is None or not math.isfinite(d) or d <= 1:
        return None
    return round((d - 1) * 100) if d >= 2 else round(-100 / (d - 1))


def prob_to_american(p: float) -> int | None:
    if p is None or p <= 0 or p >= 1:
        return None
    return decimal_to_american(1 / p)


def fmt_american(a: int | None) -> str:
    if a is None:
        return "n/a"
    return f"+{a}" if a > 0 else str(a)


# --------------------------------------------------------------------------
# model artifacts
# --------------------------------------------------------------------------

def isotonic(p_raw: float, cal: dict) -> float:
    """sklearn IsotonicRegression(out_of_bounds='clip') replica (predict.ts)."""
    p = min(max(p_raw, cal["x_min"]), cal["x_max"])
    xs, ys = cal["xs"], cal["ys"]
    if p <= xs[0]:
        y = ys[0]
    elif p >= xs[-1]:
        y = ys[-1]
    else:
        lo, hi = 0, len(xs)
        while lo < hi:  # bisect_right
            mid = (lo + hi) // 2
            if xs[mid] <= p:
                lo = mid + 1
            else:
                hi = mid
        i = lo - 1
        x0, x1, y0, y1 = xs[i], xs[i + 1], ys[i], ys[i + 1]
        y = y0 + (p - x0) * (y1 - y0) / (x1 - x0) if x1 > x0 else y0
    return min(max(y, 1e-6), 1 - 1e-6)


def _norm(s: str) -> str:
    return "".join(ch for ch in s.casefold() if ch.isalnum())


class Model:
    def __init__(self, artifacts: dict):
        self.a = artifacts
        self.version = artifacts.get("model_version", "?")
        self.teams: dict = artifacts["teams"]
        self.blue_edge: float = artifacts["blue_edge"]
        offsets = artifacts.get("region_offsets") or {}
        self.region_offsets: dict = offsets.get("offsets_elo", {}) if isinstance(offsets, dict) else {}
        self.aliases: dict = {k.casefold(): v for k, v in artifacts.get("team_aliases", {}).items()}
        self._by_norm = {_norm(t): t for t in self.teams}
        for k, v in self.aliases.items():
            self._by_norm.setdefault(_norm(k), v)

    @classmethod
    def load(cls, path: str | Path) -> "Model":
        with open(path, encoding="utf-8") as f:
            return cls(json.load(f))

    # ---- team names -------------------------------------------------------
    def resolve_team(self, *names: str) -> str | None:
        """First of names (code, full name, ...) that maps to a model team."""
        for n in names:
            if not n:
                continue
            if n in self.teams:
                return n
            hit = self.aliases.get(n.casefold().strip())
            if hit:
                return hit
            hit = self._by_norm.get(_norm(n))
            if hit:
                return hit
            # common suffix noise in exchange/book names
            stripped = _norm(n)
            for suf in ("esports", "gaming", "esport", "team"):
                if stripped.endswith(suf) and stripped[: -len(suf)] in self._by_norm:
                    return self._by_norm[stripped[: -len(suf)]]
        return None

    # ---- pre-game ---------------------------------------------------------
    def pregame_blue(self, blue: str, red: str, elo_field: str = "elo") -> float:
        """Calibrated P(blue wins this map), pre-draft (nodraft model)."""
        m = self.a["models"]["nodraft"]
        tb, tr = self.teams.get(blue), self.teams.get(red)
        eb = tb[elo_field] if tb else 1500.0
        er = tr[elo_field] if tr else 1500.0
        offb = self.region_offsets.get((tb or {}).get("region", ""), 0.0)
        offr = self.region_offsets.get((tr or {}).get("region", ""), 0.0)
        feats = {
            "elo_diff": eb - er,
            "elo_diff_adj": eb - er + offb - offr,
            "eg_gold_diff": (tb["eg_gold"] if tb else 0.0) - (tr["eg_gold"] if tr else 0.0),
            "blue_edge": self.blue_edge,
        }
        z = m["intercept"]
        for i, name in enumerate(m["features"]):
            z += (feats[name] - m["scaler_mean"][i]) / m["scaler_scale"][i] * m["coef"][i]
        return isotonic(sigmoid(z), m["calibration"])

    # ---- live -------------------------------------------------------------
    @staticmethod
    def bucket_for(minutes: float) -> int | None:
        b = None
        for t in LIVE_BUCKETS:
            if minutes >= t:
                b = t
        return b

    def live_blue(self, pre_p_blue: float, gold_diff_k: float, kill_diff: float, minutes: float) -> float:
        """Calibrated P(blue wins this map) given live state. Below 10 min the
        pre-game p is returned unchanged (same as the app)."""
        b = self.bucket_for(minutes)
        if b is None:
            return pre_p_blue
        m = self.a["live_models"].get(str(b))
        if not m or len(m["features"]) != 3:
            return pre_p_blue
        # 2x serve-time correction: live models were trained on 2x team gold diff
        x = (logit(pre_p_blue), gold_diff_k * 2, kill_diff)
        z = m["intercept"] + sum(c * v for c, v in zip(m["coef"], x))
        return isotonic(sigmoid(z), m["calibration"])

    def calibration_bin_n(self, p: float) -> int:
        table = self.a.get("calibration_table") or []
        if not table:
            return 0
        for b in table:
            if p < b["pred_range"][1]:
                return b["n"]
        return table[-1]["n"]


# --------------------------------------------------------------------------
# series state (port of seriesState.ts; team A fixed for the series)
# --------------------------------------------------------------------------

@dataclass
class Series:
    team_a: str
    team_b: str
    best_of: int
    mu: float
    lam: float
    p_neutral: float
    s: float  # side logit bonus for A
    a: int = 0
    b: int = 0
    prev_win: int = 0
    streak_a: int = 0
    prev_win_coef: float = PREV_WIN_COEF
    next_blue_a: bool | None = None
    recorded: set = field(default_factory=set)

    @property
    def need(self) -> int:
        return self.best_of // 2 + 1

    @classmethod
    def start(cls, model: Model, team_a: str, team_b: str, best_of: int,
              a: int = 0, b: int = 0) -> "Series":
        as_blue = model.pregame_blue(team_a, team_b)
        as_red = 1 - model.pregame_blue(team_b, team_a)
        neutral = (as_blue + as_red) / 2
        s = (logit(as_blue) - logit(as_red)) / 2
        # started mid-series: restart from the prior at the live score
        # (no per-map history, so no posterior update and no momentum term)
        return cls(team_a, team_b, best_of, logit(neutral), 1 / SIGMA0_DEFAULT ** 2,
                   neutral, s, a=a, b=b)

    def map_p(self, a: int, b: int, blue_a: bool | None, prev_win: int) -> float:
        side = 0.0 if blue_a is None else (self.s if blue_a else -self.s)
        return sigmoid(self.mu + side + self.prev_win_coef * prev_win)

    def _dp(self, a, b, blue_a, prev_win, memo, first_p=None) -> float:
        if a >= self.need:
            return 1.0
        if b >= self.need:
            return 0.0
        key = (a, b, blue_a, prev_win, first_p)
        if key in memo:
            return memo[key]
        p = first_p if first_p is not None else self.map_p(a, b, blue_a, prev_win)
        pi = LOSER_BLUE_PROB
        v_a = (1 - pi) * self._dp(a + 1, b, True, 1, memo) + pi * self._dp(a + 1, b, False, 1, memo)
        v_b = pi * self._dp(a, b + 1, True, -1, memo) + (1 - pi) * self._dp(a, b + 1, False, -1, memo)
        v = p * v_a + (1 - p) * v_b
        memo[key] = v
        return v

    def series_p(self, current_map_p_a: float | None = None) -> float:
        """P(A wins series). current_map_p_a = live P(A wins the map in
        progress); None = between maps (uses the model's next-map p)."""
        if self.a >= self.need:
            return 1.0
        if self.b >= self.need:
            return 0.0
        memo: dict = {}
        if current_map_p_a is not None:
            return self._dp(self.a, self.b, self.next_blue_a, self.prev_win, memo, first_p=current_map_p_a)
        if self.next_blue_a is not None:
            return self._dp(self.a, self.b, self.next_blue_a, self.prev_win, memo)
        return (self._dp(self.a, self.b, True, self.prev_win, memo)
                + self._dp(self.a, self.b, False, self.prev_win, memo)) / 2

    def next_map_p(self) -> float:
        return self.map_p(self.a, self.b, self.next_blue_a, self.prev_win)

    def record(self, game_number: int, winner_a: bool, blue_a: bool, closing_c: float = 0.5) -> "Series":
        """Fold a finished map in (Bayesian Newton step, weight from the live
        model's closing estimate). Idempotent per game number."""
        if game_number in self.recorded or self.a >= self.need or self.b >= self.need:
            return self
        p_hat = self.map_p(self.a, self.b, blue_a, self.prev_win)
        c = min(max(closing_c, 0.0), 1.0)
        w = 0.5 + abs(c - 0.5)
        y = 1.0 if winner_a else 0.0
        lam = self.lam + w * p_hat * (1 - p_hat)
        mu = self.mu + w * (y - p_hat) / lam
        return replace(
            self, mu=mu, lam=lam,
            a=self.a + (1 if winner_a else 0), b=self.b + (0 if winner_a else 1),
            prev_win=1 if winner_a else -1,
            streak_a=(self.streak_a + 1 if self.streak_a > 0 else 1) if winner_a
            else (self.streak_a - 1 if self.streak_a < 0 else -1),
            next_blue_a=None, recorded=self.recorded | {game_number},
        )


# --------------------------------------------------------------------------
# edge, Kelly, alert rule
# --------------------------------------------------------------------------

@dataclass
class Quote:
    """One price for one side, from one source."""
    source: str          # 'kalshi', 'polymarket', 'oddspapi:pinnacle', ...
    market: str          # 'series' or 'map<N>'
    team: str            # model team name
    decimal: float       # price you'd get (ask for exchanges, book price)
    fair_p: float | None = None  # de-vigged / mid implied prob, when known
    age_s: float | None = None   # seconds since the price last changed / was read
    bettable: bool = False       # True only for Thomas's Ontario books

    @property
    def american(self) -> int | None:
        return decimal_to_american(self.decimal)


ONTARIO_BOOKS = ("pinnacle", "bet365", "betway", "betrivers", "draftkings")


@dataclass
class Verdict:
    quote: Quote
    p: float
    roi_edge: float
    kelly_full: float
    frac: float
    stake: float
    label: str     # 'BET', 'no edge', 'STALE', 'SKIP Bo1', 'SKIP dog >20%', ...
    note: str = ""


def kelly_full(p: float, dec: float) -> float:
    b = dec - 1
    return (b * p - (1 - p)) / b if b > 0 else 0.0


def min_american_for_edge(p: float, roi_edge: float = 0.05) -> int | None:
    """Worst price still worth betting: decimal >= (1 + edge) / p."""
    if p <= 0 or p >= 1:
        return None
    return decimal_to_american((1 + roi_edge) / p)


def evaluate(quote: Quote, p: float, *, best_of: int, model: Model, bankroll: float = 100.0,
             sharp_fair_p: float | None = None, max_age_s: float = 60.0,
             in_play: bool = True) -> Verdict:
    """Apply the handoff's alert rule (section 8) to one quote.

    FAVOURITE p>=50%: ROI edge >= 5%, adaptive Kelly.
    UNDERDOG p<50%:   ROI edge 5-20% only, quarter Kelly max.
    Bo1: skip. Sharp reference disagrees: halve Kelly (floor quarter).
    GUESS (in-play only): fraction capped at half Kelly, since the adaptive
    rule's evidence (calibration bin n) comes from PRE-game holdout data.
    """
    roi = p * quote.decimal - 1
    kf = kelly_full(p, quote.decimal)
    if quote.age_s is not None and quote.age_s > max_age_s:
        return Verdict(quote, p, roi, kf, 0, 0, "STALE", f"price {quote.age_s:.0f}s old, no stake")
    if best_of <= 1:
        return Verdict(quote, p, roi, kf, 0, 0, "SKIP Bo1")
    if roi < 0.05:
        return Verdict(quote, p, roi, kf, 0, 0, "no edge")
    fav = p >= 0.5
    if not fav and roi > 0.20:
        return Verdict(quote, p, roi, kf, 0, 0, "SKIP dog >20%", "model likely wrong at this size")
    prob_edge = p - 1 / quote.decimal
    bin_n = model.calibration_bin_n(p)
    if prob_edge < 0.03 or bin_n < 30:
        frac = 0.25
    elif prob_edge >= 0.08 and bin_n >= 300:
        frac = 1.0
    else:
        frac = 0.5
    if in_play:
        frac = min(frac, 0.5)
    if not fav:
        frac = min(frac, 0.25)
    note = ""
    if sharp_fair_p is not None:
        if sharp_fair_p <= 1 / quote.decimal:
            frac = 0.5 if frac == 1.0 else 0.25
            note = f"sharp ref disagrees ({sharp_fair_p:.1%}), sized down"
        else:
            note = f"sharp ref agrees ({sharp_fair_p:.1%})"
    stake = round(max(kf, 0) * frac * bankroll, 2)
    label = "BET" if quote.bettable else "ref only"
    if not quote.bettable:
        stake = 0.0
        note = (note + "; " if note else "") + "not an Ontario book, reference price only"
    return Verdict(quote, p, roi, kf, frac, stake, label, note)


def devig_two_way(p1: float, p2: float) -> tuple[float, float]:
    s = p1 + p2
    return (p1 / s, p2 / s) if s > 0 else (0.5, 0.5)
