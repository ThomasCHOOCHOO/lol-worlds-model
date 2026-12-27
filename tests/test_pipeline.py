"""Run: py -3.13 -m pytest tests  (or py -3.13 tests/test_pipeline.py)"""
import json
import os
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "src"))

import pipeline  # noqa: E402
import predict  # noqa: E402
from shipped_model import ARTIFACT_PATH, bundle_from_artifact  # noqa: E402


def test_cli_matches_app_math_predraft():
    """predict.py (models from the shipped artifact) == the app's math."""
    with open(ARTIFACT_PATH, encoding="utf-8") as f:
        art = json.load(f)
    bundle, snaps, cp = predict.load_bundle()
    for blue, red, _ in pipeline.SAMPLE_GAMES[:4]:
        # pre-draft only depends on Elo/gold/blue edge; use the artifact's own
        # team values so this holds even if snapshots.joblib is newer
        snaps["elo"][blue] = art["teams"][blue]["elo_raw"]
        snaps["elo"][red] = art["teams"][red]["elo_raw"]
        snaps["eg_gold"][blue] = art["teams"][blue]["eg_gold"]
        snaps["eg_gold"][red] = art["teams"][red]["eg_gold"]
        p_cli, _ = predict.predict_game(blue, red, None, bundle, snaps, cp)
        assert abs(p_cli - pipeline.app_math(art, blue, red, None)) < 1e-12


def test_bundle_has_both_models():
    with open(ARTIFACT_PATH, encoding="utf-8") as f:
        b = bundle_from_artifact(json.load(f))
    assert b["features_nodraft"][0] == "elo_diff_adj"
    assert len(b["features_full"]) == 6


def test_versions_and_windows():
    assert pipeline.bump("1.4.1", "patch") == "1.4.2"
    assert pipeline.bump("1.4.1", "minor") == "1.5.0"
    assert pipeline.windows_ending("2026-10-01") == ("2026-07-01", "2026-09-01", "2026-10-01")


def test_new_season_csv_keeps_the_old_one():
    real, pipeline.RAW_DIR = pipeline.RAW_DIR, tempfile.mkdtemp()
    try:
        for day in ("2026-12-20", "2027-01-15", "2027-01-20"):
            src = os.path.join(tempfile.mkdtemp(), "download.csv")
            with open(src, "w", encoding="utf-8") as f:
                f.write(f"gameid,date,x\ng1,{day} 10:00:00,1\n")
            pipeline.install_csv(src, "test")
        names = [os.path.basename(p) for p in pipeline.season_csvs(pipeline.RAW_DIR)]
        assert names == ["2026.csv", "2027.csv"]  # and not 2027_backup_2027-01-15.csv
        assert pipeline.max_game_date(os.path.join(pipeline.RAW_DIR, "2027.csv")) == "2027-01-20"
    finally:
        pipeline.RAW_DIR = real


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
