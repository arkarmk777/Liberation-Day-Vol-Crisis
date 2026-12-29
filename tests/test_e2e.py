"""End to end on synthetic files: known SABR smile -> raw CSVs -> snapshots -> forwards -> vols -> SABR."""


import numpy as np
import pandas as pd

from ldvol import analysis, black, data, sabr, smile
from ldvol.config import Config

K = np.arange(4600.0, 6601.0, 25.0)


def make(root, r=0.05, kind="RTH", date="2025-04-08", expiry="20250515", settle="2025-05-16 09:30"):
    d = root / kind
    d.mkdir(parents=True)
    idx = pd.date_range(f"{date} 10:00:01", periods=200, freq="3s")
    T = np.asarray((pd.Timestamp(settle) - idx).total_seconds()) / (365 * 86400)
    F = np.linspace(5210, 5190, 200)
    iv = np.array([sabr.hagan_iv(f, K, t, 0.35, 1.0, -0.6, 1.5) for f, t in zip(F, T)])
    D = np.exp(-r * T)[:, None]
    for side, c in (("call", True), ("put", False)):
        mid = D * black.price(F[:, None], K, T[:, None], iv, c)
        for ba, s in (("bid", -1), ("ask", 1)):
            pd.DataFrame(mid + s * 0.02 * mid.clip(5), idx, K).to_csv(d / f"{date}_{side}_{ba}_{expiry}.csv")
    pd.DataFrame({"SPX": F, "ES_BID": F, "ES_ASK": F + .5, "VIX": 40.0}, idx).to_csv(d / f"{date}_assets.csv")
    return F, T


def test_raw_files_to_smile(tmp_path):
    make(tmp_path)
    cfg = Config(data_dir=tmp_path)
    sess = data.load_all(tmp_path)
    snaps = analysis.make_snapshots(sess, cfg)
    pooled = smile.pooled_rates(smile.implied_rates(snaps, cfg))
    assert abs(pooled["20250515"] - 0.05) < 1e-3
    p = smile.build_panel(snaps[0], pooled["20250515"], cfg)
    truth = np.array([sabr.hagan_iv(f, K, t, 0.35, 1.0, -0.6, 1.5) for f, t in zip(p.F, p.T)])
    ok = np.isfinite(p.iv)
    assert ok.mean() > 0.9
    np.testing.assert_allclose(p.iv[ok], truth[ok], atol=2e-4)
    st = analysis.panel_states(p, cfg)
    np.testing.assert_allclose(st[["alpha", "rho", "nu"]].median(), [0.35, -0.6, 1.5], rtol=0.01)
    # half-spread is in vol units: price it back
    i = 0
    j = np.flatnonzero(K == 5000)[0]
    up = black.price(p.F[i], K[j], p.T[i], p.iv[i, j] + p.half[i, j], False) - black.price(p.F[i], K[j], p.T[i], p.iv[i, j], False)
    assert abs(up / p.otm_half[i, j] - 1) < 0.02
    k, v, h = smile.put_equivalents(p, 0)
    np.testing.assert_allclose(v, p.put[0], rtol=1e-3, atol=0.05)
