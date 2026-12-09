"""Tests for historical purchase sequence construction."""

import numpy as np
import pandas as pd
import pytest

from src.features.purchase_sequences import (
    build_customer_sequences,
    build_purchase_events,
    validate_max_sequence_length,
    validate_purchase_events,
)


CUTOFF = "2011-09-01"


@pytest.fixture
def transactions() -> pd.DataFrame:
    """Provide historical and future transaction examples."""

    return pd.DataFrame(
        {
            "customer_id": [1, 1, 1, 1, 1, 2, 2],
            "invoice": [
                "A", "A", "B", "C", "D", "E", "F"
            ],
            "invoice_date": pd.to_datetime(
                [
                    "2011-08-01",
                    "2011-08-01",
                    "2011-08-08",
                    "2011-09-01",
                    "2011-08-10",
                    "2011-08-03",
                    "2011-09-05",
                ]
            ),
            "description": [
                "CANDLE",
                "MUG",
                "GIFT TAG",
                "MUG",
                "CANDLE",
                "GARDEN PLANTER",
                "TOY",
            ],
            "transaction_type": [
                "purchase",
                "purchase",
                "purchase",
                "purchase",
                "return",
                "purchase",
                "purchase",
            ],
            "transaction_value": [
                100.0,
                20.0,
                80.0,
                500.0,
                -30.0,
                60.0,
                200.0,
            ],
        }
    )


@pytest.fixture
def events(
    transactions: pd.DataFrame,
) -> pd.DataFrame:
    """Return valid historical purchase events."""

    return build_purchase_events(
        transactions,
        CUTOFF,
    )


def test_invoice_aggregation(events):
    assert len(events) == 3

    first = events.loc[
        events["invoice"].eq("A")
    ].iloc[0]

    assert first["purchase_amount"] == 120.0


def test_future_exclusion(events):
    assert events["purchase_date"].lt(
        pd.Timestamp(CUTOFF)
    ).all()

    assert "C" not in events["invoice"].values
    assert "F" not in events["invoice"].values


def test_return_exclusion(events):
    assert "D" not in events["invoice"].values


def test_dominant_category(events):
    first = events.loc[
        events["invoice"].eq("A")
    ].iloc[0]

    assert first["category"] == "home_decor"


def test_purchase_gap(events):
    second = events.loc[
        events["invoice"].eq("B")
    ].iloc[0]

    assert second["purchase_gap_days"] == 7.0


def test_first_purchase_gap(events):
    first = events.groupby("customer_id").head(1)

    assert first["purchase_gap_days"].eq(0).all()


def test_cutoff_distance(events):
    first = events.loc[
        events["invoice"].eq("A")
    ].iloc[0]

    assert first["days_before_cutoff"] == 31.0


def test_single_purchase_customer(events):
    sequences = build_customer_sequences(
        events,
        pd.Series([2]),
        CUTOFF,
        max_length=100,
    )

    assert len(sequences[2]) == 1


def test_sequence_truncation(events):
    sequences = build_customer_sequences(
        events,
        pd.Series([1]),
        CUTOFF,
        max_length=1,
    )

    assert len(sequences[1]) == 1
    assert sequences[1].iloc[0]["invoice"] == "B"


def test_gap_preserved_after_truncation(events):
    sequences = build_customer_sequences(
        events,
        pd.Series([1]),
        CUTOFF,
        max_length=1,
    )

    assert (
        sequences[1].iloc[0]["purchase_gap_days"]
        == 7.0
    )


def test_requested_customers_only(events):
    sequences = build_customer_sequences(
        events,
        pd.Series([2]),
        CUTOFF,
    )

    assert set(sequences) == {2}


def test_missing_customer_history(events):
    with pytest.raises(ValueError):
        build_customer_sequences(
            events,
            pd.Series([999]),
            CUTOFF,
        )


def test_duplicate_customer_ids(events):
    with pytest.raises(ValueError):
        build_customer_sequences(
            events,
            pd.Series([1, 1]),
            CUTOFF,
        )


def test_missing_customer_ids(events):
    with pytest.raises(ValueError):
        build_customer_sequences(
            events,
            pd.Series([1, None]),
            CUTOFF,
        )


def test_empty_customer_ids(events):
    with pytest.raises(ValueError):
        build_customer_sequences(
            events,
            pd.Series([], dtype=int),
            CUTOFF,
        )


@pytest.mark.parametrize(
    "value",
    [0, -1, True, 2.5, "100", None],
)
def test_invalid_max_length(value):
    with pytest.raises(ValueError):
        validate_max_sequence_length(value)


def test_valid_max_length():
    validate_max_sequence_length(100)


def test_missing_transaction_columns(transactions):
    with pytest.raises(ValueError):
        build_purchase_events(
            transactions.drop(columns=["invoice"]),
            CUTOFF,
        )


def test_nonpositive_purchase_amount(transactions):
    transactions.loc[0, "transaction_value"] = 0

    with pytest.raises(ValueError):
        build_purchase_events(
            transactions,
            CUTOFF,
        )


def test_nonfinite_purchase_amount(transactions):
    transactions.loc[0, "transaction_value"] = np.inf

    with pytest.raises(ValueError):
        build_purchase_events(
            transactions,
            CUTOFF,
        )


def test_missing_purchase_key(transactions):
    transactions.loc[0, "invoice"] = None

    with pytest.raises(ValueError):
        build_purchase_events(
            transactions,
            CUTOFF,
        )


def test_no_historical_purchases(transactions):
    with pytest.raises(ValueError):
        build_purchase_events(
            transactions,
            "2009-01-01",
        )


def test_duplicate_events(events):
    invalid = pd.concat(
        [events, events.iloc[[0]]],
        ignore_index=True,
    )

    with pytest.raises(ValueError):
        validate_purchase_events(invalid, CUTOFF)


def test_future_event_validation(events):
    events.loc[0, "purchase_date"] = pd.Timestamp(
        CUTOFF
    )

    with pytest.raises(ValueError):
        validate_purchase_events(events, CUTOFF)


def test_negative_purchase_gap(events):
    events.loc[0, "purchase_gap_days"] = -1

    with pytest.raises(ValueError):
        validate_purchase_events(events, CUTOFF)


def test_incorrect_purchase_gap(events):
    events.loc[1, "purchase_gap_days"] = 100

    with pytest.raises(ValueError):
        validate_purchase_events(events, CUTOFF)


def test_invalid_cutoff_distance(events):
    events.loc[0, "days_before_cutoff"] = 0

    with pytest.raises(ValueError):
        validate_purchase_events(events, CUTOFF)


def test_incorrect_cutoff_distance(events):
    events.loc[0, "days_before_cutoff"] = 999

    with pytest.raises(ValueError):
        validate_purchase_events(events, CUTOFF)


def test_invalid_category(events):
    events.loc[0, "category"] = "unknown_category"

    with pytest.raises(ValueError):
        validate_purchase_events(events, CUTOFF)


def test_incorrect_order(events):
    invalid = events.iloc[::-1].reset_index(drop=True)

    with pytest.raises(ValueError):
        validate_purchase_events(invalid, CUTOFF)


def test_category_tie_breaking(transactions):
    transactions.loc[0, "transaction_value"] = 20.0

    result = build_purchase_events(
        transactions,
        CUTOFF,
    )

    first = result.loc[
        result["invoice"].eq("A")
    ].iloc[0]

    assert first["category"] == "home_decor"


def test_future_changes_do_not_affect_history(
    transactions,
):
    original = build_purchase_events(
        transactions,
        CUTOFF,
    )

    changed = transactions.copy()

    future = changed["invoice_date"].ge(
        pd.Timestamp(CUTOFF)
    )

    changed.loc[future, "transaction_value"] = 999999
    changed.loc[future, "description"] = "CHRISTMAS"

    reproduced = build_purchase_events(
        changed,
        CUTOFF,
    )

    pd.testing.assert_frame_equal(
        original,
        reproduced,
    )


def test_input_transactions_unchanged(transactions):
    original = transactions.copy(deep=True)

    build_purchase_events(
        transactions,
        CUTOFF,
    )

    pd.testing.assert_frame_equal(
        original,
        transactions,
    )


def test_sequence_copy_independence(events):
    original = events.copy(deep=True)

    sequences = build_customer_sequences(
        events,
        pd.Series([1]),
        CUTOFF,
    )

    sequences[1].loc[0, "purchase_amount"] = 999

    pd.testing.assert_frame_equal(
        original,
        events,
    )