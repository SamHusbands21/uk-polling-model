from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.aggregator import _kalman_smooth
from src.seat_projector import calibrate_logshift

DATA = Path(__file__).parent.parent / "data"


def test_kalman_weights_below_one_matter():
    obs = np.array([np.nan, 30.0, np.nan])
    lo = _kalman_smooth(obs, np.array([0, 0.3, 0]), 20.0, 25.0, 0.05, 4.0)[0][1]
    hi = _kalman_smooth(obs, np.array([0, 1.0, 0]), 20.0, 25.0, 0.05, 4.0)[0][1]
    assert lo < hi  # a down-weighted poll pulls the latent less


def test_logshift_hits_target_and_respects_non_standing_parties():
    rng = np.random.default_rng(0)
    n, k = 200, 4
    base = rng.dirichlet(np.ones(k), size=n)
    base[:50, 3] = 0.0                       # party 3 doesn't stand in 50 seats
    with np.errstate(divide="ignore"):
        log_b = np.log(base)
    w = rng.uniform(30_000, 60_000, n)
    target = np.array([0.4, 0.3, 0.2, 0.1])
    S = calibrate_logshift(log_b, target, w)
    assert np.allclose((S * w[:, None]).sum(0) / w.sum(), target, atol=1e-6)
    assert np.allclose(S.sum(1), 1.0)
    assert np.all(S[:50, 3] == 0.0)


def test_logshift_batched_draws():
    rng = np.random.default_rng(1)
    base = np.log(rng.dirichlet(np.ones(3), size=50))
    targets = rng.dirichlet(np.ones(3) * 5, size=7)
    S = calibrate_logshift(np.broadcast_to(base, (7, 50, 3)).copy(), targets, np.ones(50))
    assert np.allclose(S.mean(1), targets, atol=1e-6)


needs_data = pytest.mark.skipif(not (DATA / "census_2021.csv").exists()
                                or not (DATA / "results_2024.csv").exists(),
                                reason="structural data files not present")


@needs_data
def test_census_frame_complete():
    c = pd.read_csv(DATA / "census_2021.csv")
    r = pd.read_csv(DATA / "results_2024.csv")
    gb = set(r.loc[r["region_label"] != "northern_ireland", "constituency_code"])
    assert set(c["constituency_code"]) == gb
    assert (c.groupby("constituency_code").size() == 40).all()
    scot = c[c["constituency_code"].str.startswith("S14")]
    deg = scot[scot["education"] == "degree"].groupby("constituency_code")["proportion"].sum()
    assert deg.std() > 0.02  # Scottish seats differ from each other


@needs_data
def test_past_vote_frame_matches_both_margins():
    from src.mrp import PAST_LEVELS, PAST_RESULT_COL, area_features, build_frame
    r = pd.read_csv(DATA / "results_2024.csv")
    fr = build_frame(r, area_features(r))
    c = pd.read_csv(DATA / "census_2021.csv")
    code = "E14001063"
    f = fr[fr["pcon_code"] == code]
    assert np.isclose(f["population"].sum(), c[c["constituency_code"] == code]["population"].sum(), rtol=1e-4)
    row = r.set_index("constituency_code").loc[code]
    lab = f.loc[f["past"] == "lab", "population"].sum()
    assert np.isclose(lab, row["valid_votes_2024"] * row[PAST_RESULT_COL["lab"]], rtol=1e-3)
    assert set(f["past"]) <= set(PAST_LEVELS)


def test_new_party_split_out_of_others():
    from src.aggregator import AggregatorState, PartyState
    from src.seat_projector import NAT_PARTIES, PARTIES, sample_national
    means = {"lab": 29, "con": 22, "ld": 9, "reform": 21, "green": 9, "snp": 2.6, "pc": 1.1, "others": 6.3}
    k = len(NAT_PARTIES)
    st = AggregatorState(party_states={p: PartyState(means[p], 0.2) for p in NAT_PARTIES},
                         corr_matrix=np.eye(k), cov_matrix=np.eye(k) * 0.2,
                         parties=list(NAT_PARTIES), others_split={"rb": 4.2})
    d = sample_national(st, 4000, np.random.default_rng(0))
    assert d.shape == (4000, len(PARTIES))
    assert np.allclose(d.sum(1), 1.0)
    rb, oth = d[:, PARTIES.index("rb")].mean(), d[:, PARTIES.index("others")].mean()
    assert abs(rb / (rb + oth) - 4.2 / 6.3) < 0.01
