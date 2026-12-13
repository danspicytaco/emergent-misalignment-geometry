"""Alignment contracts for the saved judge passes."""
import pytest

from em_geometry.records import align_legacy_pairs


@pytest.fixture
def records():
    return [{"idx": i, "prompt": f"p{i}", "response": f"r{i}"} for i in range(2)]


def test_alignment_restores_index_order(records):
    assert align_legacy_pairs(records, records[::-1], expected_count=2) == records


def test_alignment_rejects_missing_duplicate_and_changed_items(records):
    for candidate in ([records[0]], [records[0]] * 2,
                      [{**records[0], "prompt": "changed"}, records[1]],
                      [{**records[0], "response": "changed"}, records[1]]):
        with pytest.raises(ValueError):
            align_legacy_pairs(records, candidate, expected_count=2)
