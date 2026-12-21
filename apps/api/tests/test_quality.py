"""Quality gating tests: processing success does not imply room reconstruction."""
from app.quality import assess_sparse_quality


def test_rejects_confidence_in_tiny_indoor_sparse_model():
    result = assess_sparse_quality(12, 6, 1010)
    assert result["status"] == "review_needed"
    assert len(result["warnings"]) == 3
    assert "1,010" in " ".join(result["warnings"])


def test_counts_only_provisional_success_not_accuracy():
    result = assess_sparse_quality(24, 22, 12000)
    assert result["status"] == "provisionally_usable"
    assert not result["warnings"]
    assert "not scientific accuracy" in result["note"]


def test_low_count_warns_even_with_all_views_registered():
    result = assess_sparse_quality(12, 12, 900)
    assert result["status"] == "review_needed"
    assert len(result["warnings"]) == 1
