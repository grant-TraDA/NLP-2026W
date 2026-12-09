import numpy as np
import pytest

from src.annotation.rates import boot_means, ci, issue_key, majority


def test_majority_and_ties():
    maj, soft = majority([3, 1, 2, 0], [0, 2, 2, 3])
    assert list(maj) == [1.0, 0.0, 0.5, 0.0]
    assert soft == pytest.approx([1.0, 1 / 3, 0.5, 0.0])


def test_issue_key_per_source():
    assert issue_key("https://polona.pl/item/abc", "1928-04-07", "Robotnik") == "https://polona.pl/item/abc"
    assert issue_key("rzeczpospolita.zip 1993-01 199301100002", "1993-01-10", "Rzeczpospolita") \
        == "rzeczpospolita 1993-01-10"
    assert issue_key("gdelt-gfg 20190429120000 link 22", "2019-04-29", "https://dorzeczy.pl/") \
        == "gdelt-gfg 20190429120000 https://dorzeczy.pl/"


def test_issue_bootstrap_is_wider_for_clustered_data():
    # 20 issues of 10 identical headlines each: resampling headlines ignores the clustering
    values = np.repeat([0.0, 1.0] * 10, 10)
    clusters = np.repeat(np.arange(20), 10)
    rng = np.random.default_rng(0)
    lo_h, hi_h = ci(boot_means(values, None, rng))
    lo_c, hi_c = ci(boot_means(values, clusters, rng))
    assert hi_c - lo_c > 2 * (hi_h - lo_h)
    assert lo_c < 0.5 < hi_c
