from __future__ import annotations

import logging
import re
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Literal, get_args

from okapy.core.models import SeriesIdentity
from okapy.dicom.models import DicomSeries

logger = logging.getLogger(__name__)

RULE_TAGS_ALWAYS_AVAILABLE: frozenset[str] = frozenset(
    {"SeriesDescription", "Modality"}
)

SubmodalityUnmatchedPolicy = Literal["warn", "error"]
SUBMODALITY_UNMATCHED_POLICIES: tuple[str, ...] = get_args(SubmodalityUnmatchedPolicy)

_RULE_NAME_PATTERN = re.compile(r"[A-Za-z0-9]+(?:_[A-Za-z0-9]+)*")

# Space, hyphen, slash and U+2011 (non-breaking hyphen) all become "_".
_SUBMODALITY_SEPARATORS = str.maketrans(dict.fromkeys(" -/\u2011", "_"))


@dataclass(frozen=True)
class SubmodalityRule:
    """A named submodality rule: every (tag, regex) pair must match (re.search)."""

    name: str
    patterns: tuple[tuple[str, re.Pattern[str]], ...]


@dataclass(frozen=True)
class SeriesIdentityConfig:
    use_submodalities: bool = False
    submodality_separator: str = " --- "
    submodality_modalities: tuple[str, ...] = ("MR",)
    submodality_rules: tuple[SubmodalityRule, ...] = ()
    submodality_unmatched: SubmodalityUnmatchedPolicy = "warn"


def parse_submodality_rules(
    raw: object,
    *,
    readable_tags: Iterable[str],
) -> tuple[SubmodalityRule, ...]:
    """Validate and compile general.submodality_rules (YAML order kept).

    Raises ValueError for a malformed mapping, an invalid rule name, a tag that
    is not read from the DICOM headers, or a regex that does not compile.
    """

    if raw is None:
        return ()

    # Config errors are ValueError by contract, including wrong types.
    if not isinstance(raw, Mapping):
        raise ValueError(  # noqa: TRY004
            "general.submodality_rules must be a mapping of rule name to "
            f"{{tag: regex}}, got {type(raw).__name__}: {raw!r}."
        )

    readable = frozenset(readable_tags)
    rules: list[SubmodalityRule] = []
    seen: set[str] = set()

    for name, tag_patterns in raw.items():
        name = str(name)

        if not _RULE_NAME_PATTERN.fullmatch(name):
            raise ValueError(
                f"Submodality rule name {name!r} is invalid: use letters and "
                "digits, optionally separated by single underscores "
                "(e.g. 'ADC', 'T2map', 'T1_Venous')."
            )

        if name in seen:
            raise ValueError(f"Submodality rule name {name!r} is used more than once.")
        seen.add(name)

        if not isinstance(tag_patterns, Mapping) or not tag_patterns:
            raise ValueError(
                f"Submodality rule {name!r} must be a non-empty mapping of "
                f"DICOM tag to regex, got {tag_patterns!r}."
            )

        patterns: list[tuple[str, re.Pattern[str]]] = []

        for tag, pattern in tag_patterns.items():
            tag = str(tag)

            if not isinstance(pattern, str):
                raise ValueError(  # noqa: TRY004
                    f"Submodality rule {name!r}: the regex for tag {tag!r} must "
                    f"be a string, got {pattern!r}."
                )

            if tag not in readable:
                raise ValueError(
                    f"Submodality rule {name!r} uses tag {tag!r}, which is not "
                    "read; add it to general.additional_dicom_tags."
                )

            try:
                compiled = re.compile(pattern)
            except re.error as error:
                raise ValueError(
                    f"Submodality rule {name!r}: invalid regex for tag {tag!r} "
                    f"({pattern!r}): {error}."
                ) from error

            patterns.append((tag, compiled))

        rules.append(SubmodalityRule(name=name, patterns=tuple(patterns)))

    return tuple(rules)


def build_series_identity(
    series: DicomSeries,
    *,
    config: SeriesIdentityConfig | None = None,
) -> SeriesIdentity:
    config = config or SeriesIdentityConfig()

    return _make_identity(series, get_series_submodality(series, config=config))


def _make_identity(series: DicomSeries, submodality: str | None) -> SeriesIdentity:
    return SeriesIdentity(
        modality=series.modality,
        patient_id=series.patient_id,
        study_instance_uid=series.study_instance_uid,
        series_instance_uid=series.series_instance_uid,
        series_description=series.series_description,
        submodality=submodality,
        extra_dicom_tags=series.extra_dicom_tags,
    )


def get_series_submodality(
    series: DicomSeries,
    *,
    config: SeriesIdentityConfig,
) -> str | None:
    """Rules first, then the separator split, else None.

    Raises ValueError if several rules match. Never logs.
    """

    submodality, _, matches = _resolve_submodality(series, config)

    if len(matches) > 1:
        raise ValueError(
            f"Series {series.series_instance_uid} "
            f"({series.series_description!r}) matches several submodality "
            f"rules: {', '.join(matches)}."
        )

    return submodality


def _resolve_submodality(
    series: DicomSeries,
    config: SeriesIdentityConfig,
) -> tuple[str | None, str | None, tuple[str, ...]]:
    """Return (submodality, matched_by, matching rule names); never raises.

    matched_by is "rule:<NAME>", "separator" or None. Several matching rules
    give no submodality; get_series_submodality turns that into an error.
    """

    matches = match_submodality_rules(series, config=config)

    if len(matches) > 1:
        return None, None, matches

    if matches:
        return matches[0], f"rule:{matches[0]}", matches

    if not _uses_submodality(series, config):
        return None, None, matches

    submodality = parse_submodality_from_series_description(
        series.series_description,
        separator=config.submodality_separator,
    )
    return submodality, "separator" if submodality else None, matches


def match_submodality_rules(
    series: DicomSeries,
    *,
    config: SeriesIdentityConfig,
) -> tuple[str, ...]:
    """Names of all rules matching the series, in rule order. Never raises."""

    if not _uses_submodality(series, config):
        return ()

    return tuple(
        rule.name
        for rule in config.submodality_rules
        if all(
            (value := _get_rule_tag_value(series, tag)) is not None
            and pattern.search(value) is not None
            for tag, pattern in rule.patterns
        )
    )


def validate_study_series(
    series_list: Sequence[DicomSeries],
    *,
    config: SeriesIdentityConfig,
) -> None:
    """Per-study checks, run before conversion.

    1. Unmatched policy (warn or raise) for series in submodality_modalities
       without submodality, only when use_submodalities. Several matching rules
       raise here too.
    2. Duplicate modality_key among the given image series -> ValueError.
    """

    identities = [
        build_series_identity(series, config=config) for series in series_list
    ]

    for series, identity in zip(series_list, identities):
        if not is_unmatched(series, identity.submodality, config=config):
            continue

        message = (
            f"Series {series.series_instance_uid} "
            f"({series.series_description!r}, modality "
            f"{series.modality}) got no submodality: no submodality rule "
            "matched and its SeriesDescription has no "
            f"{config.submodality_separator!r} suffix."
        )

        if config.submodality_unmatched == "error":
            raise ValueError(message)

        logger.warning(message)

    duplicates = find_duplicate_modality_keys(identities)

    if duplicates:
        raise ValueError(
            _duplicate_modality_key_message(
                identities[0].study_instance_uid, duplicates, config
            )
        )


def _duplicate_modality_key_message(
    study_uid: str | None,
    duplicates: dict[str, list[SeriesIdentity]],
    config: SeriesIdentityConfig,
) -> str:
    listed = "; ".join(
        f"{len(members)} image series have modality_key {modality_key!r}: "
        + ", ".join(
            f"{identity.series_instance_uid} ({identity.series_description!r})"
            for identity in members
        )
        for modality_key, members in duplicates.items()
    )

    unlisted = dict.fromkeys(
        members[0].modality
        for members in duplicates.values()
        if members[0].modality not in config.submodality_modalities
    )
    add_modalities = (
        f", add {', '.join(repr(m) for m in unlisted)} to "
        "general.submodality_modalities"
        if unlisted
        else ""
    )

    return (
        f"Study {study_uid}: {listed}. Remove the wrong series, or set "
        f"general.submodalities: true{add_modalities} and give each series "
        "a distinct submodality (general.submodality_rules or the "
        f"{config.submodality_separator!r} SeriesDescription suffix)."
    )


def is_unmatched(
    series: DicomSeries,
    submodality: str | None,
    *,
    config: SeriesIdentityConfig,
) -> bool:
    """Whether a series should have a submodality under config but has none."""

    return submodality is None and _uses_submodality(series, config)


def find_duplicate_modality_keys(
    identities: Iterable[SeriesIdentity],
) -> dict[str, list[SeriesIdentity]]:
    """Group identities of one study by modality_key; keep keys with 2+ series."""

    by_key: dict[str, list[SeriesIdentity]] = {}

    for identity in identities:
        by_key.setdefault(identity.modality_key, []).append(identity)

    return {key: members for key, members in by_key.items() if len(members) > 1}


def parse_submodality_from_series_description(
    series_description: str | None,
    *,
    separator: str = " --- ",
) -> str | None:
    if series_description is None:
        return None

    parts = series_description.split(separator, maxsplit=1)

    if len(parts) != 2:
        return None

    submodality = parts[1].strip()

    if not submodality:
        return None

    return normalize_submodality(submodality)


def normalize_submodality(value: str) -> str:
    return value.strip().translate(_SUBMODALITY_SEPARATORS)


def _uses_submodality(series: DicomSeries, config: SeriesIdentityConfig) -> bool:
    return config.use_submodalities and series.modality in config.submodality_modalities


def _get_rule_tag_value(series: DicomSeries, tag: str) -> str | None:
    value: object
    if tag == "SeriesDescription":
        value = series.series_description
    elif tag == "Modality":
        value = series.modality
    else:
        value = series.extra_dicom_tags.get(tag)

    if value is None:
        return None

    if isinstance(value, (list, tuple)):
        return "\\".join(str(item) for item in value)

    return str(value)
