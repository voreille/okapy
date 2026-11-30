"""Unit tests for the per-study identity checks in ``DicomConversionStep``.

``convert_study`` must validate the study's image series (unmatched policy,
several matching rules, duplicate ``modality_key``) *before* creating any
output directory or calling any converter. Covered here with stub converters
that record calls and a stub collector returning in-memory studies:

- a study with a duplicate ``modality_key`` is never converted (in every
  configuration, including submodalities off and the default identity config);
- with ``continue_on_error: true`` that study is logged and skipped while the
  other studies still convert;
- ``submodality_unmatched: error`` and multi-rule matches also stop the study
  before conversion; ``warn`` still converts;
- regressions: one CT + RTSTRUCT, ``MR`` + ``MR_ADC`` in one study convert.
"""

from __future__ import annotations

import logging
from pathlib import Path

import pytest
import SimpleITK as sitk

from okapy.core.models import ImageGeometry, ImageVolume
from okapy.dicom.conversion.step import DicomConversionStep
from okapy.dicom.identity import SeriesIdentityConfig, build_series_identity
from okapy.dicom.models import DicomCollection
from tests.helpers.dicom_factories import make_series, make_study


STUDY_A = "1.2.840.99.1"
STUDY_B = "1.2.840.99.2"


class RecordingImageConverter:
    def __init__(self, identity_config=None):
        self.identity_config = identity_config
        self.calls: list[tuple[str, Path]] = []

    def convert(self, series, output_dir):
        self.calls.append((series.series_instance_uid, Path(output_dir)))
        image = sitk.Image(2, 2, 2, sitk.sitkFloat32)
        return ImageVolume(
            path=Path(output_dir) / f"{series.series_instance_uid}.nii.gz",
            image=image,
            identity=build_series_identity(series, config=self.identity_config),
            geometry=ImageGeometry.from_sitk(image),
        )


class RecordingMaskConverter:
    def __init__(self):
        self.calls: list[tuple[str, str]] = []

    def convert(self, series, reference_image, output_dir, labels=None):
        self.calls.append(
            (series.series_instance_uid, reference_image.series_instance_uid)
        )
        return []


class StubCollector:
    def __init__(self, *studies):
        self.collection = DicomCollection(studies=tuple(studies))

    def collect(self, root):
        return self.collection


def _step(*studies, identity_config=None, continue_on_error=False, pass_config=True):
    image = RecordingImageConverter(identity_config)
    pet = RecordingImageConverter(identity_config)
    kwargs = dict(
        collector=StubCollector(*studies),
        image_converter=image,
        pet_converter=pet,
        rtstruct_converter=RecordingMaskConverter(),
        seg_converter=RecordingMaskConverter(),
        continue_on_error=continue_on_error,
    )
    if pass_config:
        kwargs["identity_config"] = identity_config
    return DicomConversionStep(**kwargs)


def _rules_config(raw, *, unmatched="warn"):
    from okapy.dicom.identity import (
        RULE_TAGS_ALWAYS_AVAILABLE,
        parse_submodality_rules,
    )

    return SeriesIdentityConfig(
        use_submodalities=True,
        submodality_rules=parse_submodality_rules(
            raw, readable_tags=RULE_TAGS_ALWAYS_AVAILABLE
        ),
        submodality_unmatched=unmatched,
    )


PANCREAS_RULES = {
    "ADC": {"SeriesDescription": "(?i)adc"},
    "T2MAP": {"SeriesDescription": "(?i)t2.?map"},
}


def _duplicate_ct_study(study_uid=STUDY_A):
    return make_study(
        make_series("1.2.3", "CT", "CT abdomen", study_uid=study_uid),
        make_series("1.2.4", "CT", "CT thorax", study_uid=study_uid),
        study_uid=study_uid,
    )


def _all_calls(step):
    return (
        step.image_converter.calls
        + step.pet_converter.calls
        + step.rtstruct_converter.calls
        + step.seg_converter.calls
    )


# ---------------------------------------------------------------------------
# Constructor
# ---------------------------------------------------------------------------


def test_identity_config_defaults_to_series_identity_config():
    step = _step(pass_config=False)

    assert step.identity_config == SeriesIdentityConfig()


def test_identity_config_is_stored():
    config = _rules_config(PANCREAS_RULES)

    assert _step(identity_config=config).identity_config is config


# ---------------------------------------------------------------------------
# Duplicate modality_key
# ---------------------------------------------------------------------------


@pytest.fixture
def input_dir(tmp_path):
    path = tmp_path / "input"
    path.mkdir()
    return path


def test_duplicate_ct_study_is_rejected_before_any_conversion(tmp_path, input_dir):
    step = _step(_duplicate_ct_study(), identity_config=SeriesIdentityConfig())

    with pytest.raises(ValueError) as excinfo:
        step.run(input_dir, output_dir=tmp_path / "out")

    message = str(excinfo.value)
    assert "modality_key 'CT'" in message
    assert "1.2.3 ('CT abdomen')" in message
    assert "1.2.4 ('CT thorax')" in message
    assert "Remove the wrong series" in message
    assert "general.submodalities: true" in message
    assert _all_calls(step) == []
    assert not (tmp_path / "out" / STUDY_A).exists()


def test_convert_study_validates_before_creating_dirs(tmp_path):
    step = _step(identity_config=SeriesIdentityConfig())
    out = tmp_path / "study"

    with pytest.raises(ValueError, match="modality_key 'CT'"):
        step.convert_study(_duplicate_ct_study(), output_dir=out)

    assert not out.exists()
    assert not (out / "images").exists()
    assert not (out / "masks").exists()
    assert step.image_converter.calls == []


def test_duplicate_check_runs_with_default_identity_config(tmp_path, input_dir):
    step = _step(_duplicate_ct_study(), pass_config=False)

    with pytest.raises(ValueError, match="modality_key 'CT'"):
        step.run(input_dir, output_dir=tmp_path / "out")

    assert step.image_converter.calls == []


def test_duplicate_pt_series_never_reach_pet_converter(tmp_path, input_dir):
    study = make_study(
        make_series("1.2.3", "PT", "PET WB"),
        make_series("1.2.4", "PT", "PET WB late"),
    )
    step = _step(study, identity_config=SeriesIdentityConfig())

    with pytest.raises(ValueError, match="modality_key 'PT'"):
        step.run(input_dir, output_dir=tmp_path / "out")

    assert step.pet_converter.calls == []


def test_duplicate_mr_adc_with_rules_is_rejected(tmp_path, input_dir):
    study = make_study(
        make_series("1.2.3", "MR", "Pancreas ADC"),
        make_series("1.2.4", "MR", "Pancreas ADC b1000"),
    )
    step = _step(study, identity_config=_rules_config(PANCREAS_RULES))

    with pytest.raises(ValueError, match="modality_key 'MR_ADC'"):
        step.run(input_dir, output_dir=tmp_path / "out")

    assert step.image_converter.calls == []


def test_duplicate_study_rejected_even_with_continue_on_error_inside_study(
    tmp_path,
):
    # continue_on_error must not downgrade the duplicate check to a per-series
    # failure: the whole study is skipped, none of its series is converted.
    step = _step(
        _duplicate_ct_study(),
        identity_config=SeriesIdentityConfig(),
        continue_on_error=True,
    )

    with pytest.raises(ValueError, match="modality_key 'CT'"):
        step.convert_study(_duplicate_ct_study(), output_dir=tmp_path / "s")

    assert step.image_converter.calls == []


def test_continue_on_error_skips_duplicate_study_and_converts_others(
    tmp_path, input_dir, caplog
):
    good = make_study(
        make_series("2.2.3", "CT", "CT abdomen", study_uid=STUDY_B),
        make_series("2.2.4", "MR", "MR T2", study_uid=STUDY_B),
        study_uid=STUDY_B,
    )
    step = _step(
        _duplicate_ct_study(STUDY_A),
        good,
        identity_config=SeriesIdentityConfig(),
        continue_on_error=True,
    )

    with caplog.at_level(logging.ERROR):
        result = step.run(input_dir, output_dir=tmp_path / "out")

    assert [s.study_instance_uid for s in result.studies] == [STUDY_B]
    assert sorted(uid for uid, _ in step.image_converter.calls) == ["2.2.3", "2.2.4"]
    assert not (tmp_path / "out" / STUDY_A).exists()
    assert (tmp_path / "out" / STUDY_B / "images").is_dir()
    assert STUDY_A in caplog.text
    assert "modality_key 'CT'" in caplog.text


# ---------------------------------------------------------------------------
# Unmatched policy / multi-match at the step level
# ---------------------------------------------------------------------------


def test_unmatched_error_policy_stops_study_before_conversion(tmp_path, input_dir):
    study = make_study(
        make_series("1.2.3", "MR", "Pancreas ADC"),
        make_series("1.2.4", "MR", "Pancreas T1 pre"),
    )
    step = _step(study, identity_config=_rules_config(PANCREAS_RULES, unmatched="error"))

    with pytest.raises(ValueError, match=r"1\.2\.4"):
        step.run(input_dir, output_dir=tmp_path / "out")

    assert step.image_converter.calls == []
    assert not (tmp_path / "out" / STUDY_A).exists()


def test_unmatched_warn_policy_still_converts_and_warns(tmp_path, input_dir, caplog):
    study = make_study(
        make_series("1.2.3", "MR", "Pancreas ADC"),
        make_series("1.2.4", "MR", "Pancreas T1 pre"),
    )
    step = _step(study, identity_config=_rules_config(PANCREAS_RULES))

    with caplog.at_level(logging.WARNING):
        result = step.run(input_dir, output_dir=tmp_path / "out")

    assert sorted(uid for uid, _ in step.image_converter.calls) == ["1.2.3", "1.2.4"]
    assert sorted(img.modality_key for img in result.studies[0].images) == [
        "MR",
        "MR_ADC",
    ]
    warnings = [r for r in caplog.records if r.levelno == logging.WARNING]
    assert any("1.2.4" in r.getMessage() for r in warnings)


def test_multi_rule_match_stops_study_before_conversion(tmp_path, input_dir):
    study = make_study(
        make_series("1.2.2", "CT", "CT abdomen"),
        make_series("1.2.3", "MR", "Pancreas ADC T2MAP"),
    )
    step = _step(study, identity_config=_rules_config(PANCREAS_RULES))

    with pytest.raises(ValueError, match="several submodality rules: ADC, T2MAP"):
        step.run(input_dir, output_dir=tmp_path / "out")

    assert step.image_converter.calls == []


# ---------------------------------------------------------------------------
# Regressions: valid studies still convert
# ---------------------------------------------------------------------------


def test_ct_plus_rtstruct_study_converts(tmp_path, input_dir):
    study = make_study(
        make_series("1.2.3", "CT", "CT"),
        make_series(
            "1.2.9", "RTSTRUCT", "RTSTRUCT", referenced_series_uids=("1.2.3",)
        ),
    )
    # Default identity config (not passed), as for existing callers.
    step = _step(study, pass_config=False)

    result = step.run(input_dir, output_dir=tmp_path / "out")

    assert [uid for uid, _ in step.image_converter.calls] == ["1.2.3"]
    assert step.rtstruct_converter.calls == [("1.2.9", "1.2.3")]
    assert [img.modality_key for img in result.studies[0].images] == ["CT"]


def test_ct_plus_two_rtstructs_is_not_a_duplicate(tmp_path, input_dir):
    study = make_study(
        make_series("1.2.3", "CT", "CT"),
        make_series("1.2.8", "RTSTRUCT", "A", referenced_series_uids=("1.2.3",)),
        make_series("1.2.9", "RTSTRUCT", "B", referenced_series_uids=("1.2.3",)),
    )
    # Default identity config (not passed), as for existing callers.
    step = _step(study, pass_config=False)

    step.run(input_dir, output_dir=tmp_path / "out")

    assert len(step.rtstruct_converter.calls) == 2


def test_mr_and_mr_adc_in_one_study_convert(tmp_path, input_dir):
    study = make_study(
        make_series("1.2.3", "MR", "Pancreas T1"),
        make_series("1.2.4", "MR", "Pancreas --- ADC"),
    )
    step = _step(study, identity_config=SeriesIdentityConfig(use_submodalities=True))

    result = step.run(input_dir, output_dir=tmp_path / "out")

    assert sorted(img.modality_key for img in result.studies[0].images) == [
        "MR",
        "MR_ADC",
    ]


def test_ct_pt_mr_study_without_submodalities_converts(tmp_path, input_dir):
    study = make_study(
        make_series("1.2.3", "CT", "CT"),
        make_series("1.2.4", "PT", "PET"),
        make_series("1.2.5", "MR", "MR"),
    )
    # Default identity config (not passed), as for existing callers.
    step = _step(study, pass_config=False)

    step.run(input_dir, output_dir=tmp_path / "out")

    assert sorted(uid for uid, _ in step.image_converter.calls) == ["1.2.3", "1.2.5"]
    assert [uid for uid, _ in step.pet_converter.calls] == ["1.2.4"]
