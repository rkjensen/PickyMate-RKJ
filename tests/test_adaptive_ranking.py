import numpy as np
import pytest
from pickymate.adaptive_ranking import distance, classifier_scores, rank_rows

@pytest.mark.parametrize("method", ["shrinkage", "cosine", "knn"])
def test_distances(method):
    rng = np.random.default_rng(42)
    pos = rng.normal(3, .1, (5, 32))
    close = np.full((1, 32), 3.)
    far = -close
    s = distance(pos, np.vstack([close, far]), method)
    assert np.isfinite(s).all()
    assert s[0] < s[1]

def test_logistic_and_uncertainty():
    pos = np.array([[2., 2.], [3., 3.]])
    neg = -pos
    x = np.array([[3., 3.], [0., 0.], [-3., -3.]])
    scores = classifier_scores(pos, neg, x)
    assert scores[0] < scores[1] < scores[2]
    assert np.argmin(classifier_scores(pos, neg, x, uncertainty=True)) == 1

def test_pooled_reference_and_loo():
    a = np.array([[1., 1.], [1., 2.], [2., 1.], [-1., -1.]])
    rows = [(0, 0), (1, 1), (2, 2)]
    scores, n = rank_rows(rows, rows, [], a, method="cosine", leave_one_out=True)
    assert n == 3 and len(scores) == 3
    scores, n = rank_rows([(3, 3)], [], [], a, extra_pos=a[:3], method="cosine")
    assert n == 3 and scores[3] > 1

def test_reject_training_overlap():
    a = np.arange(12.).reshape(6, 2)
    with pytest.raises(ValueError, match="separate"):
        rank_rows([(0, 0)], [(0, 0), (1, 1)], [(2, 2), (3, 3)], a, method="logistic")
