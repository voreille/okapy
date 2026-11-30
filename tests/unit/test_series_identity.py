"""Unit tests for series identity: submodality rules, separator, per-study checks.

Covers ``okapy.dicom.identity``:

- submodality rules (submodality name -> regex per DICOM tag) assign the
  submodality and therefore ``modality_key``; rules are tried before the
  ``" --- "`` SeriesDescription separator, which is tried before "none";
- several tags in one rule are AND-ed, regexes use ``re.search``;
- tag lookup (SeriesDescription, Modality, extra_dicom_tags; None/missing never
  match; multi-valued tags joined with a backslash; other values through str);
- several matching rules raise a ``ValueError`` naming the series UID, its
  description and the rule names;
- ``validate_study_series``: the unmatched policy (warn/error) and the
  duplicate ``modality_key`` check that runs in every configuration;
- ``normalize_submodality`` maps U+2011 (non-breaking hyphen) to ``_``;
- regressions: separator-only configs keep producing the same identities.
"""

from __future__ import annotations

import logging

import pytest

from okapy.dicom.identity import (
    SeriesIdentityConfig,
    build_series_identity,
    get_series_submodality,
    normalize_submodality,
)
from tests.helpers.dicom_factories import make_series, make_study


STUDY_UID = "1.2.840.99.1"
PANCREAS_RULES = {
    "ADC": {"SeriesDescription": "(?i)adc"},
    "T2MAP": {"SeriesDescription": "(?i)t2.?map"},
}


def _rules(raw, *, extra_tags=()):
    from okapy.dicom.identity import (
        RULE_TAGS_ALWAYS_AVAILABLE,
        parse_submodality_rules,
    )

    return parse_submodality_rules(
        raw,
        readable_tags=set(RULE_TAGS_ALWAYS_AVAILABLE) | set(extra_tags),
    )


def _config(
    raw_rules=None,
    *,
    extra_tags=(),
    modalities=("MR",),
    unmatched="warn",
    use_submodalities=True,
    separator=" --- ",
):
    return SeriesIdentityConfig(
        use_submodalities=use_submodalities,
        submodality_separator=separator,
        submodality_modalities=tuple(modalities),
        submodality_rules=_rules(raw_rules or {}, extra_tags=extra_tags),
        submodality_unmatched=unmatched,
    )


def _match(series, config):
    from okapy.dicom.identity import match_submodality_rules

    return match_submodality_rules(series, config=config)


def _validate(series_list, config):
    from okapy.dicom.identity import validate_study_series

    return validate_study_series(series_list, config=config)


# ---------------------------------------------------------------------------
# Rule parsing (public dataclass shape)
# ---------------------------------------------------------------------------


def test_parsed_rules_keep_yaml_order_and_compile_patterns():
    from okapy.dicom.identity import SubmodalityRule

    rules = _rules(
        {
            "T2MAP": {"SeriesDescription": "(?i)t2.?map", "Modality": "^MR$"},
            "ADC": {"SeriesDescription": "(?i)adc"},
        }
    )

    assert [rule.name for rule in rules] == ["T2MAP", "ADC"]
    assert all(isinstance(rule, SubmodalityRule) for rule in rules)
    assert [tag for tag, _ in rules[0].patterns] == ["SeriesDescription", "Modality"]
    assert rules[0].patterns[0][1].pattern == "(?i)t2.?map"
    assert rules[0].patterns[1][1].search("MR") is not None


def test_series_identity_config_defaults_have_no_rules_and_warn():
    config = SeriesIdentityConfig()

    assert config.submodality_rules == ()
    assert config.submodality_unmatched == "warn"
    assert config.use_submodalities is False


# ---------------------------------------------------------------------------
# Rules assign submodality / modality_key
# ---------------------------------------------------------------------------


def test_adc_rule_gives_mr_adc_modality_key():
    config = _config(PANCREAS_RULES)
    identity = build_series_identity(
        make_series("1.2.3", "MR", "Pancreas ADC"), config=config
    )

    assert identity.submodality == "ADC"
    assert identity.modality_key == "MR_ADC"
    assert identity.modality == "MR"


def test_t2map_rule_is_case_insensitive_with_inline_flag():
    config = _config(PANCREAS_RULES)
    identity = build_series_identity(
        make_series("1.2.4", "MR", "pancreas t2map"), config=config
    )

    assert identity.submodality == "T2MAP"
    assert identity.modality_key == "MR_T2MAP"


def test_rule_name_is_used_as_written_without_normalization():
    config = _config({"T2map": {"SeriesDescription": "(?i)t2.?map"}})
    identity = build_series_identity(
        make_series("1.2.4", "MR", "T2 MAP axial"), config=config
    )

    assert identity.submodality == "T2map"
    assert identity.modality_key == "MR_T2map"


def test_pancreatitis_worked_example_rules_assign_distinct_keys():
    config = _config(
        {
            "ADC": {"SeriesDescription": "(?i)adc"},
            "T1Pre": {"SeriesDescription": "(?i)t1.*pre"},
            "T1Venous": {"SeriesDescription": "(?i)t1.*ven"},
            "T2": {"SeriesDescription": "(?i)t2(?!.?map)"},
            "T2map": {"SeriesDescription": "(?i)t2.?map"},
        }
    )
    descriptions = {
        "Ax DWI ADC": "MR_ADC",
        "AX T1 VIBE PRE": "MR_T1Pre",
        "ax t1 vibe venous": "MR_T1Venous",
        "Ax T2 HASTE": "MR_T2",
        "Ax T2 map": "MR_T2map",
    }

    keys = {
        description: build_series_identity(
            make_series(f"1.2.{i}", "MR", description), config=config
        ).modality_key
        for i, description in enumerate(descriptions)
    }
    ct = build_series_identity(make_series("1.2.99", "CT", "CT abdomen"), config=config)

    assert keys == descriptions
    assert ct.modality_key == "CT"


def test_rule_regex_uses_search_not_fullmatch():
    config = _config({"ADC": {"SeriesDescription": "ADC"}})

    assert (
        get_series_submodality(
            make_series("1.2.3", "MR", "ep2d diff ADC b800 axial"), config=config
        )
        == "ADC"
    )


def test_anchored_regex_does_not_match_in_middle_of_description():
    config = _config({"ADC": {"SeriesDescription": "^ADC"}})

    assert (
        get_series_submodality(make_series("1.2.3", "MR", "Pancreas ADC"), config=config)
        is None
    )


def test_regex_is_case_sensitive_without_inline_flag():
    config = _config({"ADC": {"SeriesDescription": "adc"}})
    identity = build_series_identity(
        make_series("1.2.3", "MR", "Pancreas ADC"), config=config
    )

    assert identity.submodality is None
    assert identity.modality_key == "MR"


# ---------------------------------------------------------------------------
# Order: rules, then separator, then none
# ---------------------------------------------------------------------------


def test_rule_wins_over_separator_suffix():
    config = _config({"ADC": {"SeriesDescription": "(?i)adc"}})
    identity = build_series_identity(
        make_series("1.2.3", "MR", "Pancreas ADC --- DWI"), config=config
    )

    assert identity.submodality == "ADC"
    assert identity.modality_key == "MR_ADC"


def test_separator_used_when_no_rule_matches():
    config = _config({"ADC": {"SeriesDescription": "(?i)adc"}})
    identity = build_series_identity(
        make_series("1.2.3", "MR", "Pancreas --- T1 post"), config=config
    )

    assert identity.submodality == "T1_post"
    assert identity.modality_key == "MR_T1_post"


def test_no_rule_and_no_separator_gives_no_submodality():
    config = _config({"ADC": {"SeriesDescription": "(?i)adc"}})
    identity = build_series_identity(
        make_series("1.2.3", "MR", "Pancreas T1 post"), config=config
    )

    assert identity.submodality is None
    assert identity.modality_key == "MR"


# ---------------------------------------------------------------------------
# Multi-tag rules and tag lookup
# ---------------------------------------------------------------------------


def test_multi_tag_rule_matches_only_when_all_tags_match():
    config = _config(
        {"MAP": {"SeriesDescription": "(?i)map", "Modality": "^MR$"}},
        modalities=("MR", "CT"),
    )

    mr = make_series("1.2.3", "MR", "T2 map")
    ct = make_series("1.2.4", "CT", "perfusion map")
    mr_no_map = make_series("1.2.5", "MR", "T2 axial")

    assert get_series_submodality(mr, config=config) == "MAP"
    assert get_series_submodality(ct, config=config) is None
    assert get_series_submodality(mr_no_map, config=config) is None


def test_multi_tag_rule_with_extra_tag_requires_both():
    config = _config(
        {"ADC": {"SeriesDescription": "(?i)diff", "ProtocolName": "(?i)adc"}},
        extra_tags=("ProtocolName",),
    )

    both = make_series(
        "1.2.3", "MR", "diffusion", extra_dicom_tags={"ProtocolName": "ep2d_ADC"}
    )
    only_description = make_series(
        "1.2.4", "MR", "diffusion", extra_dicom_tags={"ProtocolName": "ep2d_trace"}
    )

    assert get_series_submodality(both, config=config) == "ADC"
    assert get_series_submodality(only_description, config=config) is None


def test_rule_on_extra_dicom_tag_differentiates_identical_descriptions():
    config = _config(
        {
            "ADC": {"ProtocolName": "(?i)adc"},
            "T2MAP": {"ProtocolName": "(?i)t2.?map"},
        },
        extra_tags=("ProtocolName",),
    )

    adc = make_series(
        "1.2.3", "MR", "Pancreas", extra_dicom_tags={"ProtocolName": "ep2d_ADC"}
    )
    t2map = make_series(
        "1.2.4", "MR", "Pancreas", extra_dicom_tags={"ProtocolName": "T2Map_axial"}
    )

    assert build_series_identity(adc, config=config).modality_key == "MR_ADC"
    assert build_series_identity(t2map, config=config).modality_key == "MR_T2MAP"


def test_rule_on_modality_tag_alone():
    config = _config({"Any": {"Modality": "^MR$"}})

    assert (
        get_series_submodality(make_series("1.2.3", "MR", "whatever"), config=config)
        == "Any"
    )


def test_none_series_description_never_matches_even_a_match_all_regex():
    config = _config({"ALL": {"SeriesDescription": ".*"}})
    series = make_series("1.2.3", "MR", None)

    assert get_series_submodality(series, config=config) is None
    assert _match(series, config) == ()


def test_rule_tag_missing_from_extra_dicom_tags_does_not_match():
    config = _config({"ADC": {"ProtocolName": ".*"}}, extra_tags=("ProtocolName",))
    series = make_series("1.2.3", "MR", "Pancreas ADC", extra_dicom_tags={})

    assert get_series_submodality(series, config=config) is None
    assert _match(series, config) == ()


def test_rule_tag_with_none_value_does_not_match():
    config = _config({"ADC": {"ProtocolName": ".*"}}, extra_tags=("ProtocolName",))
    series = make_series(
        "1.2.3", "MR", "Pancreas ADC", extra_dicom_tags={"ProtocolName": None}
    )

    assert get_series_submodality(series, config=config) is None


def test_multi_valued_tag_is_joined_with_backslash():
    config = _config(
        {"ADC": {"ImageType": r"^DERIVED\\PRIMARY\\ADC$"}},
        extra_tags=("ImageType",),
    )
    series = make_series(
        "1.2.3",
        "MR",
        "Pancreas",
        extra_dicom_tags={"ImageType": ["DERIVED", "PRIMARY", "ADC"]},
    )

    assert get_series_submodality(series, config=config) == "ADC"


def test_multi_valued_tag_is_not_matched_as_python_list_repr():
    config = _config({"ADC": {"ImageType": r"'ADC'\]"}}, extra_tags=("ImageType",))
    series = make_series(
        "1.2.3",
        "MR",
        "Pancreas",
        extra_dicom_tags={"ImageType": ["DERIVED", "PRIMARY", "ADC"]},
    )

    assert get_series_submodality(series, config=config) is None


def test_non_string_tag_value_is_converted_with_str():
    config = _config({"LongTE": {"EchoTime": "^90$"}}, extra_tags=("EchoTime",))
    series = make_series("1.2.3", "MR", "x", extra_dicom_tags={"EchoTime": 90})

    assert get_series_submodality(series, config=config) == "LongTE"


# ---------------------------------------------------------------------------
# Modality scope
# ---------------------------------------------------------------------------


def test_rule_ignored_for_modality_not_in_submodality_modalities():
    config = _config({"ADC": {"SeriesDescription": "(?i)adc"}}, modalities=("MR",))
    series = make_series("1.2.3", "CT", "CT ADC-like description")

    identity = build_series_identity(series, config=config)

    assert identity.submodality is None
    assert identity.modality_key == "CT"
    assert _match(series, config) == ()


def test_rules_apply_to_other_modalities_when_listed():
    config = _config(
        {"Venous": {"SeriesDescription": "(?i)ven"}}, modalities=("MR", "CT")
    )

    identity = build_series_identity(
        make_series("1.2.3", "CT", "CT abdomen venous"), config=config
    )

    assert identity.modality_key == "CT_Venous"


def test_rules_ignored_when_submodalities_disabled():
    config = SeriesIdentityConfig(
        use_submodalities=False,
        submodality_rules=_rules({"ADC": {"SeriesDescription": "(?i)adc"}}),
    )

    assert (
        get_series_submodality(make_series("1.2.3", "MR", "Pancreas ADC"), config=config)
        is None
    )


# ---------------------------------------------------------------------------
# Several matching rules
# ---------------------------------------------------------------------------


def test_series_matching_several_rules_raises_with_uid_description_and_rules():
    config = _config(PANCREAS_RULES)
    series = make_series("1.2.3", "MR", "Pancreas ADC T2MAP")

    with pytest.raises(ValueError) as excinfo:
        get_series_submodality(series, config=config)

    assert (
        "Series 1.2.3 ('Pancreas ADC T2MAP') matches several submodality rules: "
        "ADC, T2MAP." in str(excinfo.value)
    )


def test_build_series_identity_also_raises_on_several_matching_rules():
    config = _config(PANCREAS_RULES)

    with pytest.raises(ValueError, match="several submodality rules"):
        build_series_identity(
            make_series("1.2.3", "MR", "Pancreas ADC T2MAP"), config=config
        )


def test_several_matching_rules_are_listed_in_rule_order():
    config = _config(
        {
            "T2MAP": {"SeriesDescription": "(?i)t2.?map"},
            "ADC": {"SeriesDescription": "(?i)adc"},
        }
    )
    series = make_series("1.2.3", "MR", "Pancreas ADC T2MAP")

    with pytest.raises(ValueError) as excinfo:
        get_series_submodality(series, config=config)

    assert "rules: T2MAP, ADC." in str(excinfo.value)


def test_match_submodality_rules_returns_all_matches_without_raising():
    config = _config(PANCREAS_RULES)

    assert _match(make_series("1.2.3", "MR", "Pancreas ADC T2MAP"), config) == (
        "ADC",
        "T2MAP",
    )
    assert _match(make_series("1.2.4", "MR", "Pancreas ADC"), config) == ("ADC",)
    assert _match(make_series("1.2.5", "MR", "Pancreas T1"), config) == ()


def test_get_series_submodality_never_logs(caplog):
    config = _config(PANCREAS_RULES)

    with caplog.at_level(logging.DEBUG):
        assert (
            get_series_submodality(make_series("1.2.3", "MR", "Pancreas T1"), config=config)
            is None
        )

    assert caplog.records == []


# ---------------------------------------------------------------------------
# normalize_submodality / separator regressions
# ---------------------------------------------------------------------------


def test_normalize_submodality_maps_non_breaking_hyphen_to_underscore():
    assert normalize_submodality("T2‑MAP") == "T2_MAP"


def test_normalize_submodality_existing_replacements_unchanged():
    assert normalize_submodality("  T2 map-axial/fs  ") == "T2_map_axial_fs"


def test_separator_parsed_submodality_never_contains_non_breaking_hyphen():
    config = _config()
    identity = build_series_identity(
        make_series("1.2.3", "MR", "Brain --- T2‑map"), config=config
    )

    assert identity.submodality == "T2_map"
    assert "‑" not in identity.modality_key


@pytest.mark.parametrize(
    ("description", "expected"),
    [
        ("Brain --- T2 MAP", "T2_MAP"),
        ("Brain --- ADC/b1000", "ADC_b1000"),
        ("Brain --- dwi-trace", "dwi_trace"),
        ("Brain ---   ADC  ", "ADC"),
        ("Brain --- a --- b", "a_____b"),
        ("Brain T2", None),
        ("Brain --- ", None),
        (None, None),
    ],
)
def test_separator_only_config_identities_unchanged(description, expected):
    # No rules at all, as configured before this feature existed.
    config = SeriesIdentityConfig(use_submodalities=True)

    identity = build_series_identity(
        make_series("1.2.3", "MR", description), config=config
    )

    assert identity.submodality == expected
    assert identity.modality_key == ("MR" if expected is None else f"MR_{expected}")


def test_custom_separator_still_honored():
    config = SeriesIdentityConfig(use_submodalities=True, submodality_separator=" | ")

    assert (
        get_series_submodality(make_series("1.2.3", "MR", "Brain | ADC"), config=config)
        == "ADC"
    )
    assert (
        get_series_submodality(make_series("1.2.4", "MR", "Brain --- ADC"), config=config)
        is None
    )


def test_submodalities_disabled_ignores_separator_suffix():
    identity = build_series_identity(make_series("1.2.3", "MR", "Brain --- ADC"))

    assert identity.submodality is None
    assert identity.modality_key == "MR"


def test_separator_ignored_for_modality_not_in_submodality_modalities():
    config = SeriesIdentityConfig(use_submodalities=True)

    identity = build_series_identity(
        make_series("1.2.3", "CT", "Thorax --- venous"), config=config
    )

    assert identity.modality_key == "CT"


def test_empty_rules_behave_like_no_rules():
    with_empty = _config({})
    without = SeriesIdentityConfig(use_submodalities=True)

    for description in ("Brain --- T2 MAP", "Brain ADC", None):
        series = make_series("1.2.3", "MR", description)
        assert build_series_identity(series, config=with_empty) == build_series_identity(
            series, config=without
        )


# ---------------------------------------------------------------------------
# validate_study_series: unmatched policy
# ---------------------------------------------------------------------------


def test_unmatched_series_logs_warning_by_default(caplog):
    config = _config(PANCREAS_RULES)
    series_list = [
        make_series("1.2.3", "MR", "Pancreas ADC"),
        make_series("1.2.4", "MR", "Pancreas T1 pre"),
    ]

    with caplog.at_level(logging.WARNING):
        _validate(series_list, config)

    warnings = [r for r in caplog.records if r.levelno == logging.WARNING]
    assert len(warnings) == 1
    assert "1.2.4" in warnings[0].getMessage()
    assert "1.2.3" not in warnings[0].getMessage()


def test_unmatched_series_raises_with_error_policy():
    config = _config(PANCREAS_RULES, unmatched="error")
    series_list = [
        make_series("1.2.3", "MR", "Pancreas ADC"),
        make_series("1.2.4", "MR", "Pancreas T1 pre"),
    ]

    with pytest.raises(ValueError) as excinfo:
        _validate(series_list, config)

    assert "1.2.4" in str(excinfo.value)


def test_unmatched_error_policy_with_separator_only_config():
    config = _config(None, unmatched="error")

    _validate([make_series("1.2.3", "MR", "Brain --- T1")], config)

    with pytest.raises(ValueError, match=r"1\.2\.4"):
        _validate([make_series("1.2.4", "MR", "Brain T1")], config)


def test_unmatched_policy_ignores_modalities_not_in_submodality_modalities(caplog):
    config = _config(PANCREAS_RULES, unmatched="error")

    with caplog.at_level(logging.WARNING):
        _validate(
            [
                make_series("1.2.3", "CT", "CT abdomen"),
                make_series("1.2.4", "PT", "PET WB"),
                make_series("1.2.5", "MR", "Pancreas ADC"),
            ],
            config,
        )

    assert [r for r in caplog.records if r.levelno >= logging.WARNING] == []


def test_unmatched_policy_not_applied_when_submodalities_disabled(caplog):
    config = SeriesIdentityConfig(use_submodalities=False, submodality_unmatched="error")

    with caplog.at_level(logging.WARNING):
        _validate([make_series("1.2.3", "MR", "Pancreas T1")], config)

    assert [r for r in caplog.records if r.levelno >= logging.WARNING] == []


def test_fully_matched_study_logs_nothing(caplog):
    config = _config(PANCREAS_RULES)

    with caplog.at_level(logging.WARNING):
        _validate(
            [
                make_series("1.2.3", "MR", "Pancreas ADC"),
                make_series("1.2.4", "MR", "Pancreas T2map"),
                make_series("1.2.5", "MR", "Pancreas --- T1"),
            ],
            config,
        )

    assert [r for r in caplog.records if r.levelno >= logging.WARNING] == []


# ---------------------------------------------------------------------------
# validate_study_series: duplicate modality_key
# ---------------------------------------------------------------------------


def test_two_ct_series_raise_duplicate_modality_key_with_both_fixes():
    series_list = [
        make_series("1.2.3", "CT", "CT abdomen", study_uid=STUDY_UID),
        make_series("1.2.4", "CT", "CT thorax", study_uid=STUDY_UID),
    ]

    with pytest.raises(ValueError) as excinfo:
        _validate(series_list, SeriesIdentityConfig())

    message = str(excinfo.value)
    assert f"Study {STUDY_UID}" in message
    assert "2 image series have modality_key 'CT'" in message
    assert "1.2.3 ('CT abdomen')" in message
    assert "1.2.4 ('CT thorax')" in message
    assert "Remove the wrong series" in message
    assert "set general.submodalities: true" in message
    assert "distinct submodality" in message
    assert "general.submodality_rules" in message
    assert "' --- ' SeriesDescription suffix" in message


def test_duplicate_message_has_contract_wording():
    series_list = [
        make_series("1.2.3", "CT", "CT abdomen", study_uid=STUDY_UID),
        make_series("1.2.4", "CT", "CT thorax", study_uid=STUDY_UID),
    ]

    with pytest.raises(ValueError) as excinfo:
        _validate(series_list, SeriesIdentityConfig())

    assert str(excinfo.value) == (
        f"Study {STUDY_UID}: 2 image series have modality_key 'CT': "
        "1.2.3 ('CT abdomen'), 1.2.4 ('CT thorax'). Remove the wrong series, "
        "or set general.submodalities: true, add 'CT' to "
        "general.submodality_modalities and give each series a distinct "
        "submodality (general.submodality_rules or the ' --- ' "
        "SeriesDescription suffix)."
    )


def test_duplicate_message_for_listed_modality_keeps_original_wording():
    config = _config(None, unmatched="warn")  # submodality_modalities=("MR",)
    series_list = [
        make_series("1.2.3", "MR", "Pancreas T1", study_uid=STUDY_UID),
        make_series("1.2.4", "MR", "Pancreas T1 bis", study_uid=STUDY_UID),
    ]

    with pytest.raises(ValueError) as excinfo:
        _validate(series_list, config)

    message = str(excinfo.value)
    assert message == (
        f"Study {STUDY_UID}: 2 image series have modality_key 'MR': "
        "1.2.3 ('Pancreas T1'), 1.2.4 ('Pancreas T1 bis'). Remove the wrong "
        "series, or set general.submodalities: true and give each series a "
        "distinct submodality (general.submodality_rules or the ' --- ' "
        "SeriesDescription suffix)."
    )
    assert "submodality_modalities" not in message


def test_duplicate_message_lists_every_unlisted_modality_once_in_order():
    series_list = [
        make_series("1.2.3", "CT", "CT abdomen", study_uid=STUDY_UID),
        make_series("1.2.4", "CT", "CT thorax", study_uid=STUDY_UID),
        make_series("1.2.5", "PT", "PET WB", study_uid=STUDY_UID),
        make_series("1.2.6", "PT", "PET WB late", study_uid=STUDY_UID),
    ]

    with pytest.raises(ValueError) as excinfo:
        _validate(series_list, SeriesIdentityConfig())

    message = str(excinfo.value)
    assert "add 'CT', 'PT' to general.submodality_modalities" in message
    assert message.count("general.submodality_modalities") == 1


def test_two_pt_series_raise_duplicate_modality_key():
    with pytest.raises(ValueError, match="modality_key 'PT'"):
        _validate(
            [
                make_series("1.2.3", "PT", "PET WB"),
                make_series("1.2.4", "PT", "PET WB late"),
            ],
            SeriesIdentityConfig(),
        )


def test_three_series_sharing_a_key_are_all_listed():
    with pytest.raises(ValueError) as excinfo:
        _validate(
            [
                make_series("1.2.3", "CT", "a"),
                make_series("1.2.4", "CT", "b"),
                make_series("1.2.5", "CT", "c"),
            ],
            SeriesIdentityConfig(),
        )

    message = str(excinfo.value)
    assert "3 image series have modality_key 'CT'" in message
    for uid, description in (("1.2.3", "a"), ("1.2.4", "b"), ("1.2.5", "c")):
        assert f"{uid} ('{description}')" in message


def test_two_mr_adc_series_raise_duplicate_with_rules_enabled():
    config = _config(PANCREAS_RULES)

    with pytest.raises(ValueError) as excinfo:
        _validate(
            [
                make_series("1.2.3", "MR", "Pancreas ADC"),
                make_series("1.2.4", "MR", "Pancreas ADC repeat"),
            ],
            config,
        )

    message = str(excinfo.value)
    assert "modality_key 'MR_ADC'" in message
    assert "1.2.3 ('Pancreas ADC')" in message
    assert "1.2.4 ('Pancreas ADC repeat')" in message


def test_two_unmatched_mr_series_warn_and_then_raise_duplicate(caplog):
    config = _config(PANCREAS_RULES)

    with caplog.at_level(logging.WARNING):
        with pytest.raises(ValueError, match="modality_key 'MR'"):
            _validate(
                [
                    make_series("1.2.3", "MR", "Pancreas T1"),
                    make_series("1.2.4", "MR", "Pancreas T1 bis"),
                ],
                config,
            )

    warning_text = " ".join(
        r.getMessage() for r in caplog.records if r.levelno == logging.WARNING
    )
    assert "1.2.3" in warning_text
    assert "1.2.4" in warning_text


def test_mr_and_mr_adc_in_one_study_are_distinct_keys():
    config = _config(PANCREAS_RULES)

    _validate(
        [
            make_series("1.2.3", "MR", "Pancreas --- "),  # no submodality -> MR
            make_series("1.2.4", "MR", "Pancreas ADC"),
        ],
        config,
    )


def test_distinct_modalities_without_submodalities_pass():
    _validate(
        [
            make_series("1.2.3", "CT", "CT"),
            make_series("1.2.4", "PT", "PET"),
            make_series("1.2.5", "MR", "MR"),
        ],
        SeriesIdentityConfig(),
    )


def test_ct_plus_rtstruct_image_series_has_no_duplicate():
    study = make_study(
        make_series("1.2.3", "CT", "CT"),
        make_series("1.2.4", "RTSTRUCT", "RTSTRUCT", referenced_series_uids=("1.2.3",)),
        make_series("1.2.5", "RTSTRUCT", "RTSTRUCT 2", referenced_series_uids=("1.2.3",)),
    )

    _validate(study.image_series, SeriesIdentityConfig())


def test_empty_series_list_is_valid():
    _validate([], _config(PANCREAS_RULES, unmatched="error"))
