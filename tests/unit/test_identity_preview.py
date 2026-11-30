"""Unit tests for the dry-run ``preview_series_identities``.

Synthetic header-only DICOM files are written into ``tmp_path`` and previewed
with ``okapy.dicom.preview.preview_series_identities``. Covered:

- exact DataFrame columns, one row per image series (RTSTRUCT/SEG excluded),
  sorted by patient_id, study_instance_uid and modality_key;
- ``matched_by`` ("rule:<NAME>", "separator", None) and the resulting
  ``submodality``/``modality_key``;
- unmatched, several-matching-rules and duplicate ``modality_key`` series are
  reported in ``issue`` instead of raising;
- the walker config (``additional_dicom_tags``) is reused so rules can use
  extra tags;
- only headers are read (``stop_before_pixels``), nothing is written into the
  input directory;
- invalid config raises ``ValueError``; a missing directory raises
  ``NotADirectoryError``.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pydicom
import pytest

from tests.helpers.dicom_factories import write_header_dicom


COLUMNS = [
    "patient_id",
    "study_instance_uid",
    "series_instance_uid",
    "modality",
    "series_description",
    "submodality",
    "modality_key",
    "matched_by",
    "issue",
]

PANCREAS_RULES = {
    "ADC": {"SeriesDescription": "(?i)adc"},
    "T2MAP": {"SeriesDescription": "(?i)t2.?map"},
}


def _preview(input_dir, config):
    from okapy.dicom.preview import preview_series_identities

    return preview_series_identities(input_dir, config)


def _write(root: Path, name: str, **kwargs) -> Path:
    return write_header_dicom(root / name, **kwargs)


def _rows(df):
    return {row["series_instance_uid"]: row for row in df.to_dict("records")}


def _issue_parts(value) -> list[str]:
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return []
    return value.split("; ")


def _issue_kinds(value) -> list[str]:
    """Classify each "; "-joined issue part (the contract fixes the leading text)."""

    kinds = []
    for part in _issue_parts(value):
        for kind in ("unmatched", "multiple rules", "duplicate modality_key"):
            if part.startswith(kind):
                kinds.append(kind)
                break
        else:
            kinds.append(f"UNKNOWN: {part}")
    return sorted(kinds)


def _snapshot(root: Path) -> dict[str, tuple[int, int]]:
    return {
        str(p.relative_to(root)): (p.stat().st_size, p.stat().st_mtime_ns)
        for p in sorted(root.rglob("*"))
    }


@pytest.fixture
def pancreas_dir(tmp_path):
    root = tmp_path / "dicom"
    study = "1.2.840.10.1"
    _write(root, "ct.dcm", modality="CT", patient_id="P001", study_uid=study,
           series_uid="1.2.840.10.1.1", series_description="CT abdomen")
    _write(root, "adc.dcm", modality="MR", patient_id="P001", study_uid=study,
           series_uid="1.2.840.10.1.2", series_description="Pancreas ADC")
    _write(root, "t2map.dcm", modality="MR", patient_id="P001", study_uid=study,
           series_uid="1.2.840.10.1.3", series_description="pancreas t2map")
    _write(root, "sep.dcm", modality="MR", patient_id="P001", study_uid=study,
           series_uid="1.2.840.10.1.4", series_description="Pancreas --- T1 post")
    _write(root, "rt.dcm", modality="RTSTRUCT", patient_id="P001", study_uid=study,
           series_uid="1.2.840.10.1.9", series_description="RTSTRUCT")
    return root


def _config(**general):
    return {"general": {"submodalities": True, "submodality_rules": PANCREAS_RULES, **general}}


# ---------------------------------------------------------------------------
# Shape and content
# ---------------------------------------------------------------------------


def test_preview_returns_dataframe_with_exact_columns(pancreas_dir):
    df = _preview(pancreas_dir, _config())

    assert isinstance(df, pd.DataFrame)
    assert list(df.columns) == COLUMNS


def test_preview_has_one_row_per_image_series_excluding_rtstruct(pancreas_dir):
    df = _preview(pancreas_dir, _config())

    assert len(df) == 4
    assert "1.2.840.10.1.9" not in set(df["series_instance_uid"])
    assert "RTSTRUCT" not in set(df["modality"])


def test_preview_reports_modality_key_and_how_it_was_obtained(pancreas_dir):
    rows = _rows(_preview(pancreas_dir, _config()))

    ct = rows["1.2.840.10.1.1"]
    assert (ct["modality"], ct["modality_key"]) == ("CT", "CT")
    assert pd.isna(ct["submodality"])
    assert pd.isna(ct["matched_by"])
    assert _issue_parts(ct["issue"]) == []

    adc = rows["1.2.840.10.1.2"]
    assert adc["submodality"] == "ADC"
    assert adc["modality_key"] == "MR_ADC"
    assert adc["matched_by"] == "rule:ADC"
    assert adc["series_description"] == "Pancreas ADC"
    assert adc["patient_id"] == "P001"
    assert adc["study_instance_uid"] == "1.2.840.10.1"
    assert _issue_parts(adc["issue"]) == []

    t2map = rows["1.2.840.10.1.3"]
    assert (t2map["modality_key"], t2map["matched_by"]) == ("MR_T2MAP", "rule:T2MAP")

    sep = rows["1.2.840.10.1.4"]
    assert sep["submodality"] == "T1_post"
    assert sep["modality_key"] == "MR_T1_post"
    assert sep["matched_by"] == "separator"


def test_preview_rows_sorted_by_patient_study_and_modality_key(tmp_path):
    root = tmp_path / "dicom"
    # Written in an order that differs from the expected sort order.
    _write(root, "p2_pt.dcm", modality="PT", patient_id="P002", study_uid="1.2.2",
           series_uid="1.2.2.1", series_description="PET")
    _write(root, "p1b_ct.dcm", modality="CT", patient_id="P001", study_uid="1.2.1.9",
           series_uid="1.2.1.9.1", series_description="CT")
    _write(root, "p1a_t2.dcm", modality="MR", patient_id="P001", study_uid="1.2.1.1",
           series_uid="1.2.1.1.3", series_description="T2map")
    _write(root, "p1a_pt.dcm", modality="PT", patient_id="P001", study_uid="1.2.1.1",
           series_uid="1.2.1.1.1", series_description="PET")
    _write(root, "p1a_adc.dcm", modality="MR", patient_id="P001", study_uid="1.2.1.1",
           series_uid="1.2.1.1.2", series_description="ADC")
    _write(root, "p1a_ct.dcm", modality="CT", patient_id="P001", study_uid="1.2.1.1",
           series_uid="1.2.1.1.4", series_description="CT")

    df = _preview(root, _config())

    assert list(df["series_instance_uid"]) == [
        "1.2.1.1.4",  # P001 / 1.2.1.1 / CT
        "1.2.1.1.2",  # P001 / 1.2.1.1 / MR_ADC
        "1.2.1.1.3",  # P001 / 1.2.1.1 / MR_T2MAP
        "1.2.1.1.1",  # P001 / 1.2.1.1 / PT
        "1.2.1.9.1",  # P001 / 1.2.1.9 / CT
        "1.2.2.1",    # P002 / 1.2.2   / PT
    ]
    assert list(df["modality_key"]) == ["CT", "MR_ADC", "MR_T2MAP", "PT", "CT", "PT"]


def test_preview_rules_can_use_additional_dicom_tags(tmp_path):
    root = tmp_path / "dicom"
    _write(root, "a.dcm", modality="MR", patient_id="P", study_uid="1.2",
           series_uid="1.2.1", series_description="Pancreas",
           extra={"ProtocolName": "ep2d_ADC"})
    _write(root, "b.dcm", modality="MR", patient_id="P", study_uid="1.2",
           series_uid="1.2.2", series_description="Pancreas",
           extra={"ProtocolName": "T2Map_ax"})
    config = {
        "general": {
            "submodalities": True,
            "additional_dicom_tags": ["ProtocolName"],
            "submodality_rules": {
                "ADC": {"ProtocolName": "(?i)adc"},
                "T2MAP": {"ProtocolName": "(?i)t2.?map"},
            },
        }
    }

    rows = _rows(_preview(root, config))

    assert rows["1.2.1"]["modality_key"] == "MR_ADC"
    assert rows["1.2.1"]["matched_by"] == "rule:ADC"
    assert rows["1.2.2"]["modality_key"] == "MR_T2MAP"
    assert all(_issue_parts(r["issue"]) == [] for r in rows.values())


# ---------------------------------------------------------------------------
# Issues are reported, not raised
# ---------------------------------------------------------------------------


def test_preview_reports_unmatched_series_without_raising(tmp_path):
    root = tmp_path / "dicom"
    _write(root, "a.dcm", modality="MR", patient_id="P", study_uid="1.2",
           series_uid="1.2.1", series_description="Pancreas ADC")
    _write(root, "b.dcm", modality="MR", patient_id="P", study_uid="1.2",
           series_uid="1.2.2", series_description="Pancreas T1 pre")

    rows = _rows(_preview(root, _config(submodality_unmatched="error")))

    assert rows["1.2.2"]["modality_key"] == "MR"
    assert pd.isna(rows["1.2.2"]["matched_by"])
    assert _issue_kinds(rows["1.2.2"]["issue"]) == ["unmatched"]
    assert _issue_parts(rows["1.2.1"]["issue"]) == []


def test_preview_reports_several_matching_rules_without_raising(tmp_path):
    root = tmp_path / "dicom"
    _write(root, "a.dcm", modality="MR", patient_id="P", study_uid="1.2",
           series_uid="1.2.1", series_description="Pancreas ADC T2MAP")

    rows = _rows(_preview(root, _config()))

    row = rows["1.2.1"]
    assert pd.isna(row["submodality"])
    assert row["modality_key"] == "MR"
    assert "multiple rules: ADC, T2MAP" in row["issue"]
    assert "multiple rules" in _issue_kinds(row["issue"])


def test_preview_flags_every_series_sharing_a_modality_key(tmp_path):
    root = tmp_path / "dicom"
    _write(root, "a.dcm", modality="CT", patient_id="P", study_uid="1.2",
           series_uid="1.2.1", series_description="CT abdomen")
    _write(root, "b.dcm", modality="CT", patient_id="P", study_uid="1.2",
           series_uid="1.2.2", series_description="CT thorax")
    _write(root, "c.dcm", modality="MR", patient_id="P", study_uid="1.2",
           series_uid="1.2.3", series_description="Pancreas ADC")

    rows = _rows(_preview(root, _config()))

    assert _issue_kinds(rows["1.2.1"]["issue"]) == ["duplicate modality_key"]
    assert _issue_kinds(rows["1.2.2"]["issue"]) == ["duplicate modality_key"]
    assert _issue_parts(rows["1.2.3"]["issue"]) == []


def test_preview_duplicates_are_checked_per_study(tmp_path):
    root = tmp_path / "dicom"
    _write(root, "a.dcm", modality="CT", patient_id="P", study_uid="1.2.1",
           series_uid="1.2.1.1", series_description="CT")
    _write(root, "b.dcm", modality="CT", patient_id="P", study_uid="1.2.2",
           series_uid="1.2.2.1", series_description="CT")

    df = _preview(root, {})

    assert all(_issue_parts(v) == [] for v in df["issue"])


def test_preview_combines_unmatched_and_duplicate_issues(tmp_path):
    root = tmp_path / "dicom"
    _write(root, "a.dcm", modality="MR", patient_id="P", study_uid="1.2",
           series_uid="1.2.1", series_description="Pancreas T1")
    _write(root, "b.dcm", modality="MR", patient_id="P", study_uid="1.2",
           series_uid="1.2.2", series_description="Pancreas T1 bis")

    rows = _rows(_preview(root, _config()))

    for uid in ("1.2.1", "1.2.2"):
        assert _issue_kinds(rows[uid]["issue"]) == ["duplicate modality_key", "unmatched"]


def test_preview_with_submodalities_off_flags_duplicates_but_not_unmatched(tmp_path):
    root = tmp_path / "dicom"
    _write(root, "a.dcm", modality="MR", patient_id="P", study_uid="1.2",
           series_uid="1.2.1", series_description="Pancreas ADC --- ADC")
    _write(root, "b.dcm", modality="MR", patient_id="P", study_uid="1.2",
           series_uid="1.2.2", series_description="Pancreas T2 --- T2")
    _write(root, "c.dcm", modality="CT", patient_id="P", study_uid="1.2",
           series_uid="1.2.3", series_description="CT")

    rows = _rows(_preview(root, {"general": {"submodalities": False}}))

    for uid in ("1.2.1", "1.2.2"):
        assert rows[uid]["modality_key"] == "MR"
        assert pd.isna(rows[uid]["submodality"])
        assert pd.isna(rows[uid]["matched_by"])
        assert _issue_kinds(rows[uid]["issue"]) == ["duplicate modality_key"]
    assert _issue_parts(rows["1.2.3"]["issue"]) == []


# ---------------------------------------------------------------------------
# Header-only, read-only
# ---------------------------------------------------------------------------


def test_preview_writes_nothing_into_input_dir(pancreas_dir):
    before = _snapshot(pancreas_dir)

    _preview(pancreas_dir, _config())

    assert _snapshot(pancreas_dir) == before


def test_preview_reads_headers_only(pancreas_dir, monkeypatch):
    calls = []
    real_dcmread = pydicom.dcmread

    def spy(*args, **kwargs):
        calls.append(kwargs)
        return real_dcmread(*args, **kwargs)

    monkeypatch.setattr(pydicom, "dcmread", spy)

    _preview(pancreas_dir, _config())

    assert calls, "preview did not read any DICOM file"
    assert all(kwargs.get("stop_before_pixels") is True for kwargs in calls)


def test_preview_accepts_str_path(pancreas_dir):
    df = _preview(str(pancreas_dir), _config())

    assert len(df) == 4


# ---------------------------------------------------------------------------
# Errors
# ---------------------------------------------------------------------------


def test_preview_missing_input_dir_raises_not_a_directory(tmp_path):
    with pytest.raises(NotADirectoryError):
        _preview(tmp_path / "missing", _config())


def test_preview_invalid_regex_raises_value_error(pancreas_dir):
    config = {
        "general": {
            "submodalities": True,
            "submodality_rules": {"ADC": {"SeriesDescription": "(adc"}},
        }
    }

    with pytest.raises(ValueError, match="invalid regex"):
        _preview(pancreas_dir, config)


def test_preview_rule_on_unread_tag_raises_value_error(pancreas_dir):
    config = {
        "general": {
            "submodalities": True,
            "submodality_rules": {"X": {"ProtocolName": "adc"}},
        }
    }

    with pytest.raises(ValueError, match="additional_dicom_tags"):
        _preview(pancreas_dir, config)


def test_preview_rules_without_submodalities_raise_value_error(pancreas_dir):
    config = {"general": {"submodality_rules": PANCREAS_RULES}}

    with pytest.raises(ValueError, match="submodality_rules"):
        _preview(pancreas_dir, config)


# ---------------------------------------------------------------------------
# Multi-valued tags read from disk (walker returns lists, rules join with "\")
# ---------------------------------------------------------------------------


def test_preview_rule_on_multi_valued_image_type_differentiates_series(tmp_path):
    root = tmp_path / "dicom"
    _write(root, "a.dcm", modality="MR", patient_id="P", study_uid="1.2",
           series_uid="1.2.1", series_description="Pancreas",
           extra={"ImageType": ["DERIVED", "PRIMARY", "ADC"]})
    _write(root, "b.dcm", modality="MR", patient_id="P", study_uid="1.2",
           series_uid="1.2.2", series_description="Pancreas",
           extra={"ImageType": ["DERIVED", "PRIMARY", "T2MAP"]})
    config = {
        "general": {
            "submodalities": True,
            "additional_dicom_tags": ["ImageType"],
            "submodality_rules": {
                "ADC": {"ImageType": r"^DERIVED\\PRIMARY\\ADC$"},
                "T2MAP": {"ImageType": r"^DERIVED\\PRIMARY\\T2MAP$"},
            },
        }
    }

    rows = _rows(_preview(root, config))

    assert rows["1.2.1"]["matched_by"] == "rule:ADC"
    assert rows["1.2.1"]["modality_key"] == "MR_ADC"
    assert rows["1.2.2"]["matched_by"] == "rule:T2MAP"
    assert rows["1.2.2"]["modality_key"] == "MR_T2MAP"
    assert all(_issue_parts(r["issue"]) == [] for r in rows.values())


def test_preview_multi_rule_row_has_no_matched_by_and_is_not_unmatched(tmp_path):
    root = tmp_path / "dicom"
    _write(root, "a.dcm", modality="MR", patient_id="P", study_uid="1.2",
           series_uid="1.2.1", series_description="Pancreas ADC T2MAP")

    row = _rows(_preview(root, _config()))["1.2.1"]

    assert pd.isna(row["matched_by"])
    assert _issue_kinds(row["issue"]) == ["multiple rules"]
    assert "unmatched" not in row["issue"]
