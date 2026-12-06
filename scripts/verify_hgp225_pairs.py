"""Verify the published HGP225 paired statistics from per-frame flags."""
import json
from pathlib import Path

import numpy as np
from scipy.stats import binomtest


def main():
    results = Path(__file__).resolve().parents[1] / "results"
    folder = results / "hgp225_paired"
    manifest = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
    summary = json.loads((results / "figure_data/hgp225_noise_sweep.json").read_text(encoding="utf-8"))
    with np.load(folder / "failure_flags.npz", allow_pickle=False) as archive:
        batches = {(b["p"], b["seed"]): b for b in manifest["batches"]}
        for row in summary:
            totals = np.zeros(4, dtype=int)
            for repeat in row["repeats"]:
                batch = batches[row["p"], repeat["seed"]]
                raw = archive[batch["key"]]
                assert raw.dtype == np.bool_ and raw.shape == (batch["shots"], 3)
                mpt, tess, runtime = raw.T
                assert not (runtime & ~tess).any()
                assert runtime.sum() == repeat["tesseract_runtime_errors"]
                counts = [(~mpt & ~tess).sum(), (~mpt & tess).sum(),
                          (mpt & ~tess).sum(), (mpt & tess).sum()]
                np.testing.assert_array_equal(counts, [repeat[k] for k in ("n00", "n01", "n10", "n11")])
                totals += counts
            both_ok, only_mpt, only_tess, both_failed = totals
            np.testing.assert_array_equal(totals, [row[k] for k in ("n00", "n01", "n10", "n11")])
            assert totals.sum() == row["shots"]
            assert only_tess + both_failed == row["failures"]["mpt"]
            assert only_mpt + both_failed == row["failures"]["tesseract"]
            discordant = only_mpt + only_tess
            p_value = binomtest(only_mpt, discordant).pvalue if discordant else 1.0
            np.testing.assert_allclose(p_value, row["paired_p"], rtol=1e-10, atol=0)
            print(f"p={row['p']:.4f}, frames={row['shots']}, McNemar p={p_value:.6g}")


if __name__ == "__main__":
    main()
