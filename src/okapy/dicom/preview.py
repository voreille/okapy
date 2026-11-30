"""Dry-run of the series identities the conversion step would assign."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

import pandas as pd

from okapy.dicom.collector import DicomStudyCollector
from okapy.dicom.conversion.builder import _build_identity_config, _build_walker
from okapy.dicom.identity import (
    _make_identity,
    _resolve_submodality,
    find_duplicate_modality_keys,
    is_unmatched,
)

PREVIEW_COLUMNS = [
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


def preview_series_identities(
    input_dir: str | Path,
    config: Mapping[str, Any],
) -> pd.DataFrame:
    """Describe the identity each image series would get, reading headers only.

    Uses the same walker and identity config as the pipeline. Unmatched series,
    series matching several rules and duplicate modality_keys in a study are
    reported in the ``issue`` column instead of raising, so every problem is
    visible in one pass. Invalid config raises ValueError; a missing input_dir
    raises NotADirectoryError. Nothing is written.
    """

    input_dir = Path(input_dir)
    general = dict(config.get("general") or {})

    identity_config = _build_identity_config(general)
    walker = _build_walker(general)

    if not input_dir.is_dir():
        raise NotADirectoryError(f"DICOM input directory does not exist: {input_dir}")

    collection = DicomStudyCollector(walker=walker).collect(input_dir)

    rows: list[dict[str, Any]] = []

    for study in collection.studies:
        entries = []

        for series in study.image_series:
            submodality, matched_by, matches = _resolve_submodality(
                series, identity_config
            )
            issues: list[str] = []

            if len(matches) > 1:
                issues.append(f"multiple rules: {', '.join(matches)}")
            elif is_unmatched(series, submodality, config=identity_config):
                issues.append("unmatched")

            entries.append((_make_identity(series, submodality), matched_by, issues))

        duplicate_keys = find_duplicate_modality_keys(
            identity for identity, _, _ in entries
        )

        for identity, matched_by, issues in entries:
            if identity.modality_key in duplicate_keys:
                issues.append("duplicate modality_key")

            rows.append(
                {
                    "patient_id": identity.patient_id,
                    "study_instance_uid": identity.study_instance_uid,
                    "series_instance_uid": identity.series_instance_uid,
                    "modality": identity.modality,
                    "series_description": identity.series_description,
                    "submodality": identity.submodality,
                    "modality_key": identity.modality_key,
                    "matched_by": matched_by,
                    "issue": "; ".join(issues) or None,
                }
            )

    df = pd.DataFrame(rows, columns=PREVIEW_COLUMNS)

    return df.sort_values(
        ["patient_id", "study_instance_uid", "modality_key"],
        kind="stable",
        na_position="last",
    ).reset_index(drop=True)
