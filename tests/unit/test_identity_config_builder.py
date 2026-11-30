"""Unit tests for reading/validating submodality settings from the Okapy config.

Covers the ``general`` keys ``submodality_rules`` and ``submodality_unmatched``
as read by ``build_dicom_conversion_step`` and ``build_extraction_pipeline``:

- valid rules end up (compiled, YAML order kept) in the identity config, which
  is shared by the conversion step and the image/PET converters;
- every invalid configuration listed in the contract raises ``ValueError`` at
  build time (no DICOM is read): wrong types, empty rules, bad regex, unread
  tags, invalid rule names, rules without ``submodalities: true``, bad
  ``submodality_unmatched``;
- decisions from the start gate: an empty/null ``submodality_rules`` with
  ``submodalities: false`` is accepted; ``submodality_unmatched`` is validated
  even when submodalities are off.
"""

from __future__ import annotations

import pytest

from okapy.dicom.conversion.builder import build_dicom_conversion_step
from okapy.dicom.identity import SeriesIdentityConfig
from okapy.pipeline.builder import build_extraction_pipeline


PANCREAS_RULES = {
    "ADC": {"SeriesDescription": "(?i)adc"},
    "T2MAP": {"SeriesDescription": "(?i)t2.?map"},
}


def _general(**general):
    return {"general": general}


def _build(**general):
    return build_dicom_conversion_step(_general(**general))


# ---------------------------------------------------------------------------
# Valid configurations
# ---------------------------------------------------------------------------


def test_default_config_gives_default_identity_config():
    step = build_dicom_conversion_step({})

    assert step.identity_config == SeriesIdentityConfig()
    assert step.identity_config.submodality_rules == ()
    assert step.identity_config.submodality_unmatched == "warn"


def test_rules_are_parsed_in_yaml_order_with_compiled_patterns():
    step = _build(
        submodalities=True,
        submodality_rules={
            "T2MAP": {"SeriesDescription": "(?i)t2.?map"},
            "ADC": {"SeriesDescription": "(?i)adc", "Modality": "^MR$"},
        },
    )

    rules = step.identity_config.submodality_rules
    assert [rule.name for rule in rules] == ["T2MAP", "ADC"]
    assert [(tag, pattern.pattern) for tag, pattern in rules[1].patterns] == [
        ("SeriesDescription", "(?i)adc"),
        ("Modality", "^MR$"),
    ]
    assert step.identity_config.use_submodalities is True
    assert step.identity_config.submodality_unmatched == "warn"


def test_submodality_unmatched_error_is_read():
    step = _build(
        submodalities=True,
        submodality_rules=PANCREAS_RULES,
        submodality_unmatched="error",
    )

    assert step.identity_config.submodality_unmatched == "error"


def test_existing_identity_keys_still_read():
    step = _build(
        submodalities=True,
        submodality_separator=" | ",
        submodality_modalities=["MR", "CT"],
    )

    assert step.identity_config.use_submodalities is True
    assert step.identity_config.submodality_separator == " | "
    assert step.identity_config.submodality_modalities == ("MR", "CT")


def test_same_identity_config_is_shared_by_step_and_converters():
    step = _build(submodalities=True, submodality_rules=PANCREAS_RULES)

    assert step.image_converter.identity_config is step.identity_config
    assert step.pet_converter.identity_config is step.identity_config


def test_rule_tag_listed_in_additional_dicom_tags_is_accepted():
    step = _build(
        submodalities=True,
        additional_dicom_tags=["ProtocolName"],
        submodality_rules={"ADC": {"ProtocolName": "(?i)adc"}},
    )

    assert step.identity_config.submodality_rules[0].patterns[0][0] == "ProtocolName"


def test_modality_tag_is_always_readable():
    step = _build(submodalities=True, submodality_rules={"Any": {"Modality": "^MR$"}})

    assert [r.name for r in step.identity_config.submodality_rules] == ["Any"]


@pytest.mark.parametrize("name", ["ADC", "T2map", "T1_Venous", "b1000", "A_B_C", "7"])
def test_valid_rule_names_are_accepted(name):
    step = _build(
        submodalities=True, submodality_rules={name: {"SeriesDescription": "x"}}
    )

    assert step.identity_config.submodality_rules[0].name == name


def test_empty_rules_with_submodalities_true_is_same_as_no_rules():
    with_empty = _build(submodalities=True, submodality_rules={})
    without = _build(submodalities=True)

    assert with_empty.identity_config == without.identity_config
    assert with_empty.identity_config.submodality_rules == ()


@pytest.mark.parametrize("empty", [{}, None])
def test_empty_or_null_rules_with_submodalities_false_is_accepted(empty):
    step = _build(submodalities=False, submodality_rules=empty)

    assert step.identity_config.submodality_rules == ()
    assert step.identity_config.use_submodalities is False


def test_extraction_pipeline_carries_rules_into_conversion_step():
    pipeline = build_extraction_pipeline(
        _general(submodalities=True, submodality_rules=PANCREAS_RULES)
    )

    assert [r.name for r in pipeline.conversion.identity_config.submodality_rules] == [
        "ADC",
        "T2MAP",
    ]


# ---------------------------------------------------------------------------
# Invalid configurations
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "raw",
    [
        ["ADC", "T2MAP"],
        "ADC: (?i)adc",
        42,
    ],
)
def test_rules_not_a_mapping_raise(raw):
    with pytest.raises(ValueError, match="submodality_rules"):
        _build(submodalities=True, submodality_rules=raw)


@pytest.mark.parametrize(
    "rule",
    [
        "(?i)adc",
        ["(?i)adc"],
        {},
        None,
    ],
)
def test_rule_not_a_non_empty_mapping_raises_naming_rule(rule):
    with pytest.raises(ValueError) as excinfo:
        _build(submodalities=True, submodality_rules={"ADC": rule})

    assert "'ADC'" in str(excinfo.value)


@pytest.mark.parametrize("pattern", [5, None, ["(?i)adc"], {"x": "y"}])
def test_rule_pattern_not_a_string_raises_naming_rule(pattern):
    with pytest.raises(ValueError) as excinfo:
        _build(
            submodalities=True,
            submodality_rules={"ADC": {"SeriesDescription": pattern}},
        )

    assert "'ADC'" in str(excinfo.value)


def test_invalid_regex_raises_naming_rule_tag_and_pattern():
    with pytest.raises(ValueError) as excinfo:
        _build(
            submodalities=True,
            submodality_rules={"ADC": {"SeriesDescription": "(adc"}},
        )

    assert str(excinfo.value).startswith(
        "Submodality rule 'ADC': invalid regex for tag 'SeriesDescription' "
        "('(adc'): "
    )


def test_unread_tag_raises_pointing_to_additional_dicom_tags():
    with pytest.raises(ValueError) as excinfo:
        _build(
            submodalities=True,
            submodality_rules={"X": {"ProtocolName": "(?i)adc"}},
        )

    assert str(excinfo.value) == (
        "Submodality rule 'X' uses tag 'ProtocolName', which is not read; "
        "add it to general.additional_dicom_tags."
    )


def test_tag_in_additional_dicom_tags_does_not_make_other_tags_readable():
    with pytest.raises(ValueError, match="'ImageType'"):
        _build(
            submodalities=True,
            additional_dicom_tags=["ProtocolName"],
            submodality_rules={"X": {"ImageType": "ADC"}},
        )


@pytest.mark.parametrize(
    "name",
    [
        "T2‑MAP",  # non-breaking hyphen
        "T2 MAP",
        "T2-MAP",
        "T2/MAP",
        "",
        "_ADC",
        "ADC_",
        "A__B",
        "ADC.b",
        "Ädc",
    ],
)
def test_invalid_rule_name_raises(name):
    with pytest.raises(ValueError) as excinfo:
        _build(submodalities=True, submodality_rules={name: {"SeriesDescription": "x"}})

    assert repr(name) in str(excinfo.value)


def test_rules_set_while_submodalities_false_raise():
    with pytest.raises(ValueError) as excinfo:
        _build(submodalities=False, submodality_rules=PANCREAS_RULES)

    message = str(excinfo.value)
    assert "submodality_rules" in message
    assert "submodalities" in message


def test_rules_set_without_submodalities_key_raise():
    with pytest.raises(ValueError, match="submodality_rules"):
        _build(submodality_rules=PANCREAS_RULES)


@pytest.mark.parametrize("value", ["ignore", "raise", "", True])
def test_invalid_submodality_unmatched_raises(value):
    with pytest.raises(ValueError) as excinfo:
        _build(submodalities=True, submodality_unmatched=value)

    assert "submodality_unmatched" in str(excinfo.value)
    assert repr(value) in str(excinfo.value)


def test_invalid_submodality_unmatched_raises_even_when_submodalities_off():
    with pytest.raises(ValueError, match="submodality_unmatched"):
        _build(submodalities=False, submodality_unmatched="ignore")


def test_extraction_pipeline_rejects_invalid_rules_at_build_time():
    with pytest.raises(ValueError, match="invalid regex"):
        build_extraction_pipeline(
            _general(
                submodalities=True,
                submodality_rules={"ADC": {"SeriesDescription": "(adc"}},
            )
        )


def test_extraction_pipeline_rejects_rules_without_submodalities():
    with pytest.raises(ValueError, match="submodality_rules"):
        build_extraction_pipeline(_general(submodality_rules=PANCREAS_RULES))
