from src.evaluation import compare_outputs, quality_status, text_similarity, token_agreement


def test_exact_agreement():
    assert token_agreement([1, 2, 3], [1, 2, 3]) == 1.0
    assert abs(token_agreement([1, 2, 3], [1, 9, 3]) - 2 / 3) < 1e-3


def test_empty():
    assert token_agreement([], []) == 1.0
    assert token_agreement([], [1]) == 0.0


def test_similarity_normalised():
    assert text_similarity("Hello  World", "hello world") == 1.0


def test_compare_and_reject_below_threshold():
    base = [{"prompt": "p", "text": "aaaa", "token_ids": [1, 2, 3, 4]}]
    cand = [{"prompt": "p", "text": "zzzz", "token_ids": [9, 9, 9, 9]}]
    q = compare_outputs(base, cand)
    assert q["token_agreement"] == 0.0
    assert quality_status(q, 0.8, 0.5) == "REJECTED"
    assert quality_status(q, 0.0, 0.5) == "ACCEPTED"  # threshold 0 accepts (documented behaviour)


def test_not_evaluated():
    assert quality_status(None, 0.8, 0.5) == "NOT_EVALUATED"
