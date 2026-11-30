"""Adversarial audit tests for submodality rules, per-study checks and preview.

Complements the frozen tests with edge cases and misuse the contract defines or
clearly implies:

- config oddities: non-string tag keys, an empty-match regex on an empty
  ``SeriesDescription``, a regex that is case sensitive on ``Modality``;
- a rule and a ``" --- "`` suffix giving the same key, several duplicate keys in
  one study, duplicates only checked per study, SEG masks never duplicates;
- the unmatched warning is logged exactly once per series in a pipeline run;
  multi-match and unmatched-error studies are skipped with
  ``continue_on_error`` while the other studies convert;
- preview: missing/None ``general``,
  ``patient_id`` None, ``submodality_unmatched: error`` never raising,
  multi-match fallback key sharing a key with another series, multi-valued
  numeric tags read by the walker, and agreement with the pipeline's
  ``modality_key``.
"""

from __future__ import annotations

import logging
from pathlib import Path

import pandas as pd
import pytest
import SimpleITK as sitk

from okapy.core.models import ImageGeometry, ImageVolume
from okapy.dicom.conversion.builder import build_dicom_conversion_step
from okapy.dicom.conversion.step import DicomConversionStep
from okapy.dicom.identity import (
    RULE_TAGS_ALWAYS_AVAILABLE,
    SeriesIdentityConfig,
    build_series_identity,
    match_submodality_rules,
    parse_submodality_rules,
    validate_study_series,
)
from okapy.dicom.models import DicomCollection
from tests.helpers.dicom_factories import make_series, make_study, write_header_dicom

STUDY_A = "1.2.840.99.1"
STUDY_B = "1.2.840.99.2"

PANCREAS_RULES = {
    "ADC": {"SeriesDescription": "(?i)adc"},
    "T2MAP": {"SeriesDescription": "(?i)t2.?map"},
}


def _rules_config(raw, *, unmatched="warn", readable=RULE_TAGS_ALWAYS_AVAILABLE):
    return SeriesIdentityConfig(
        use_submodalities=True,
        submodality_rules=parse_submodality_rules(raw, readable_tags=readable),
        submodality_unmatched=unmatched,
    )


def _preview(input_dir, config):
    from okapy.dicom.preview import preview_series_identities

    return preview_series_identities(input_dir, config)


def _rows(df):
    return {row["series_instance_uid"]: row for row in df.to_dict("records")}


def _issue_parts(value) -> list[str]:
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return []
    return value.split("; ")


# ---------------------------------------------------------------------------
# Stub step (same shape as the frozen step tests)
# ---------------------------------------------------------------------------


class RecordingImageConverter:
    def __init__(self, identity_config=None):
        self.identity_config = identity_config
        self.calls: list[str] = []

    def convert(self, series, output_dir):
        self.calls.append(series.series_instance_uid)
        image = sitk.Image(2, 2, 2, sitk.sitkFloat32)
        return ImageVolume(
            path=Path(output_dir) / f"{series.series_instance_uid}.nii.gz",
            image=image,
            identity=build_series_identity(series, config=self.identity_config),
            geometry=ImageGeometry.from_sitk(image),
        )


class RecordingMaskConverter:
    def __init__(self):
        self.calls: list[str] = []

    def convert(self, series, reference_image, output_dir, labels=None):
        self.calls.append(series.series_instance_uid)
        return []


class StubCollector:
    def __init__(self, *studies):
        self.collection = DicomCollection(studies=tuple(studies))

    def collect(self, root):
        return self.collection


def _step(*studies, identity_config, continue_on_error=False):
    return DicomConversionStep(
        collector=StubCollector(*studies),
        image_converter=RecordingImageConverter(identity_config),
        pet_converter=RecordingImageConverter(identity_config),
        rtstruct_converter=RecordingMaskConverter(),
        seg_converter=RecordingMaskConverter(),
        identity_config=identity_config,
        continue_on_error=continue_on_error,
    )


@pytest.fixture
def input_dir(tmp_path):
    path = tmp_path / "input"
    path.mkdir()
    return path


# ---------------------------------------------------------------------------
# Config parsing oddities
# ---------------------------------------------------------------------------


def test_non_string_tag_key_is_rejected_at_build_time():
    with pytest.raises(ValueError, match="ADC"):
        build_dicom_conversion_step(
            {
                "general": {
                    "submodalities": True,
                    "submodality_rules": {"ADC": {1: "(?i)adc"}},
                }
            }
        )


def test_rules_list_with_submodalities_true_is_rejected():
    with pytest.raises(ValueError, match="submodality_rules"):
        build_dicom_conversion_step(
            {"general": {"submodalities": True, "submodality_rules": []}}
        )


# ---------------------------------------------------------------------------
# Matching edge cases
# ---------------------------------------------------------------------------


def test_empty_match_regex_matches_an_empty_but_present_description():
    # "" is a present value (not None), so a regex matching the empty string
    # matches it.
    config = _rules_config({"ANY": {"SeriesDescription": "^$"}})

    identity = build_series_identity(make_series("1.2.3", "MR", ""), config=config)

    assert identity.modality_key == "MR_ANY"


def test_modality_tag_regex_is_case_sensitive_without_inline_flag():
    config = _rules_config({"X": {"Modality": "^mr$"}})

    assert match_submodality_rules(make_series("1.2.3", "MR", "x"), config=config) == ()


def test_rule_wins_over_empty_separator_suffix():
    config = _rules_config(PANCREAS_RULES)

    identity = build_series_identity(
        make_series("1.2.3", "MR", "Pancreas ADC --- "), config=config
    )

    assert identity.modality_key == "MR_ADC"


def test_multi_valued_numeric_extra_tag_is_joined_with_backslash():
    config = _rules_config(
        {"FINE": {"PixelSpacing": r"^0\.5\\0\.75$"}},
        readable=RULE_TAGS_ALWAYS_AVAILABLE | {"PixelSpacing"},
    )
    series = make_series(
        "1.2.3", "MR", "x", extra_dicom_tags={"PixelSpacing": [0.5, 0.75]}
    )

    assert match_submodality_rules(series, config=config) == ("FINE",)


# ---------------------------------------------------------------------------
# Duplicate modality_key
# ---------------------------------------------------------------------------


def test_rule_and_separator_giving_the_same_key_are_duplicates():
    config = _rules_config(PANCREAS_RULES)
    series = [
        make_series("1.2.3", "MR", "Pancreas ADC"),
        make_series("1.2.4", "MR", "Diffusion --- ADC"),
    ]

    with pytest.raises(ValueError, match="modality_key 'MR_ADC'") as info:
        validate_study_series(series, config=config)

    assert "1.2.3" in str(info.value) and "1.2.4" in str(info.value)


def test_several_duplicate_keys_in_one_study_raise():
    series = [
        make_series("1.2.3", "CT", "a"),
        make_series("1.2.4", "CT", "b"),
        make_series("1.2.5", "PT", "c"),
        make_series("1.2.6", "PT", "d"),
    ]

    with pytest.raises(ValueError, match="modality_key"):
        validate_study_series(series, config=SeriesIdentityConfig())


def test_two_seg_masks_plus_one_ct_convert(tmp_path, input_dir):
    study = make_study(
        make_series("1.2.3", "CT", "CT"),
        make_series("1.2.8", "SEG", "seg A", referenced_series_uids=("1.2.3",)),
        make_series("1.2.9", "SEG", "seg B", referenced_series_uids=("1.2.3",)),
    )
    step = _step(study, identity_config=SeriesIdentityConfig())

    result = step.run(input_dir, output_dir=tmp_path / "out")

    assert step.image_converter.calls == ["1.2.3"]
    assert len(result.studies) == 1


def test_same_key_in_two_studies_is_not_a_duplicate(tmp_path, input_dir):
    a = make_study(
        make_series("1.2.3", "CT", "CT", study_uid=STUDY_A), study_uid=STUDY_A
    )
    b = make_study(
        make_series("2.2.3", "CT", "CT", study_uid=STUDY_B), study_uid=STUDY_B
    )
    step = _step(a, b, identity_config=SeriesIdentityConfig())

    result = step.run(input_dir, output_dir=tmp_path / "out")

    assert sorted(s.study_instance_uid for s in result.studies) == [STUDY_A, STUDY_B]


# ---------------------------------------------------------------------------
# Step: warning count, continue_on_error with other per-study errors
# ---------------------------------------------------------------------------


def test_unmatched_warning_is_logged_once_per_series_in_a_run(
    tmp_path, input_dir, caplog
):
    study = make_study(
        make_series("1.2.3", "MR", "Pancreas ADC"),
        make_series("1.2.4", "MR", "Pancreas T1 pre"),
    )
    step = _step(study, identity_config=_rules_config(PANCREAS_RULES))

    with caplog.at_level(logging.WARNING):
        step.run(input_dir, output_dir=tmp_path / "out")

    warnings = [
        r
        for r in caplog.records
        if r.levelno == logging.WARNING and "1.2.4" in r.getMessage()
    ]
    assert len(warnings) == 1
    assert not any(
        "1.2.3" in r.getMessage()
        for r in caplog.records
        if r.levelno == logging.WARNING
    )


@pytest.mark.parametrize(
    "bad_series, unmatched",
    [
        (lambda: make_series("1.2.3", "MR", "ADC T2MAP", study_uid=STUDY_A), "warn"),
        (lambda: make_series("1.2.3", "MR", "T1 pre", study_uid=STUDY_A), "error"),
    ],
    ids=["multi-match", "unmatched-error"],
)
def test_continue_on_error_skips_failing_study_and_converts_others(
    tmp_path, input_dir, caplog, bad_series, unmatched
):
    bad = make_study(bad_series(), study_uid=STUDY_A)
    good = make_study(
        make_series("2.2.3", "MR", "Pancreas ADC", study_uid=STUDY_B),
        study_uid=STUDY_B,
    )
    step = _step(
        bad,
        good,
        identity_config=_rules_config(PANCREAS_RULES, unmatched=unmatched),
        continue_on_error=True,
    )

    with caplog.at_level(logging.ERROR):
        result = step.run(input_dir, output_dir=tmp_path / "out")

    assert [s.study_instance_uid for s in result.studies] == [STUDY_B]
    assert step.image_converter.calls == ["2.2.3"]
    assert not (tmp_path / "out" / STUDY_A).exists()
    assert STUDY_A in caplog.text


# ---------------------------------------------------------------------------
# Preview edge cases
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "config", [{}, {"general": None}], ids=["no-general", "null-general"]
)
def test_preview_without_general_uses_defaults(tmp_path, config):
    root = tmp_path / "dicom"
    write_header_dicom(
        root / "mr.dcm",
        modality="MR",
        patient_id="P",
        study_uid="1.2",
        series_uid="1.2.1",
        series_description="T2 --- ADC",
    )

    row = _rows(_preview(root, config))["1.2.1"]

    # Submodalities default to off: the separator is ignored.
    assert row["modality_key"] == "MR"
    assert pd.isna(row["matched_by"])
    assert _issue_parts(row["issue"]) == []


def test_preview_handles_missing_patient_id(tmp_path):
    root = tmp_path / "dicom"
    write_header_dicom(
        root / "a.dcm",
        modality="CT",
        patient_id="",
        study_uid="1.2",
        series_uid="1.2.1",
        series_description="CT",
    )
    write_header_dicom(
        root / "b.dcm",
        modality="CT",
        patient_id="P2",
        study_uid="1.3",
        series_uid="1.3.1",
        series_description="CT",
    )

    df = _preview(root, {"general": {}})

    assert sorted(df["series_instance_uid"]) == ["1.2.1", "1.3.1"]


def test_preview_never_raises_with_unmatched_error_policy(tmp_path):
    root = tmp_path / "dicom"
    write_header_dicom(
        root / "a.dcm",
        modality="MR",
        patient_id="P",
        study_uid="1.2",
        series_uid="1.2.1",
        series_description="T1 pre",
    )

    config = {
        "general": {
            "submodalities": True,
            "submodality_rules": PANCREAS_RULES,
            "submodality_unmatched": "error",
        }
    }
    row = _rows(_preview(root, config))["1.2.1"]

    assert _issue_parts(row["issue"]) == ["unmatched"]


def test_preview_multi_match_fallback_key_can_be_a_duplicate(tmp_path):
    root = tmp_path / "dicom"
    write_header_dicom(
        root / "a.dcm",
        modality="MR",
        patient_id="P",
        study_uid="1.2",
        series_uid="1.2.1",
        series_description="ADC T2MAP",
    )
    write_header_dicom(
        root / "b.dcm",
        modality="MR",
        patient_id="P",
        study_uid="1.2",
        series_uid="1.2.2",
        series_description="T1 pre",
    )

    config = {"general": {"submodalities": True, "submodality_rules": PANCREAS_RULES}}
    rows = _rows(_preview(root, config))

    multi = _issue_parts(rows["1.2.1"]["issue"])
    plain = _issue_parts(rows["1.2.2"]["issue"])
    assert rows["1.2.1"]["modality_key"] == rows["1.2.2"]["modality_key"] == "MR"
    assert "multiple rules: ADC, T2MAP" in multi
    assert "duplicate modality_key" in multi
    assert "unmatched" not in multi
    assert sorted(plain) == ["duplicate modality_key", "unmatched"]


def test_preview_rule_on_walker_read_numeric_multi_value_tag(tmp_path):
    root = tmp_path / "dicom"
    write_header_dicom(
        root / "a.dcm",
        modality="MR",
        patient_id="P",
        study_uid="1.2",
        series_uid="1.2.1",
        series_description="x",
        extra={"PixelSpacing": [0.5, 0.75]},
    )
    write_header_dicom(
        root / "b.dcm",
        modality="MR",
        patient_id="P",
        study_uid="1.2",
        series_uid="1.2.2",
        series_description="x",
        extra={"PixelSpacing": [1.0, 1.0]},
    )

    config = {
        "general": {
            "submodalities": True,
            "additional_dicom_tags": ["PixelSpacing"],
            "submodality_rules": {
                "FINE": {"PixelSpacing": r"^0\.5\\0\.75$"},
                "COARSE": {"PixelSpacing": r"^1(\.0)?\\1(\.0)?$"},
            },
        }
    }
    rows = _rows(_preview(root, config))

    assert rows["1.2.1"]["modality_key"] == "MR_FINE"
    assert rows["1.2.2"]["modality_key"] == "MR_COARSE"


def test_preview_and_pipeline_agree_on_modality_key(tmp_path):
    root = tmp_path / "dicom"
    descriptions = {
        "1.2.1": ("CT", "CT abdomen"),
        "1.2.2": ("MR", "Pancreas ADC --- B1000"),
        "1.2.3": ("MR", "pancreas t2map"),
        "1.2.4": ("MR", "Pancreas --- T1 post"),
        "1.2.5": ("MR", "T1 pre"),
        "1.2.6": ("PT", "PET"),
    }
    for uid, (modality, description) in descriptions.items():
        write_header_dicom(
            root / f"{uid}.dcm",
            modality=modality,
            patient_id="P",
            study_uid="1.2",
            series_uid=uid,
            series_description=description,
        )

    config = {"general": {"submodalities": True, "submodality_rules": PANCREAS_RULES}}
    step = build_dicom_conversion_step(config)
    collection = step.collector.collect(root)

    pipeline_keys = {
        series.series_instance_uid: build_series_identity(
            series,
            config=(
                step.pet_converter.identity_config
                if series.modality == "PT"
                else step.image_converter.identity_config
            ),
        ).modality_key
        for series in collection.image_series
    }
    df = _preview(root, config)
    preview_keys = dict(zip(df["series_instance_uid"], df["modality_key"]))

    assert preview_keys == pipeline_keys


def test_duplicate_error_lists_every_duplicate_key_in_one_message():
    from okapy.dicom.identity import SeriesIdentityConfig, validate_study_series
    from tests.helpers.dicom_factories import make_series

    series_list = [
        make_series("1.2.1", "CT", "CT a"),
        make_series("1.2.2", "CT", "CT b"),
        make_series("1.2.3", "PT", "PET a"),
        make_series("1.2.4", "PT", "PET b"),
    ]

    with pytest.raises(ValueError) as excinfo:
        validate_study_series(series_list, config=SeriesIdentityConfig())

    message = str(excinfo.value)
    assert (
        "2 image series have modality_key 'CT': 1.2.1 ('CT a'), 1.2.2 ('CT b')"
        in message
    )
    assert (
        "2 image series have modality_key 'PT': 1.2.3 ('PET a'), 1.2.4 ('PET b')"
        in message
    )
    assert message.count("Remove the wrong series") == 1


def test_rule_names_colliding_after_str_conversion_are_rejected():
    from okapy.dicom.conversion.builder import build_dicom_conversion_step

    with pytest.raises(ValueError, match="'1' is used more than once"):
        build_dicom_conversion_step(
            {
                "general": {
                    "submodalities": True,
                    "submodality_rules": {
                        1: {"SeriesDescription": "a"},
                        "1": {"SeriesDescription": "b"},
                    },
                }
            }
        )
