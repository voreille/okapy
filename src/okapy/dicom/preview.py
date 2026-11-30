"""Dry-run of the series identities the conversion step would assign."""

from __future__ import annotations

import dataclasses
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import pandas as pd

from okapy.dicom.collector import DicomStudyCollector
from okapy.dicom.conversion.builder import _build_identity_config, _build_walker
from okapy.dicom.identity import (
    build_series_identity,
    find_duplicate_modality_keys,
    is_unmatched,
    match_submodality_rules,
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
    no_submodality_config = dataclasses.replace(
        identity_config, use_submodalities=False
    )

    rows: list[dict[str, Any]] = []

    for study in collection.studies:
        study_rows: list[dict[str, Any]] = []
        identities = []

        for series in study.image_series:
            matches = match_submodality_rules(series, config=identity_config)
            issues: list[str] = []

            if len(matches) > 1:
                identity = build_series_identity(series, config=no_submodality_config)
                matched_by = None
                issues.append(f"multiple rules: {', '.join(matches)}")
            else:
                identity = build_series_identity(series, config=identity_config)
                if matches:
                    matched_by = f"rule:{matches[0]}"
                elif identity.submodality is not None:
                    matched_by = "separator"
                else:
                    matched_by = None

                if is_unmatched(series, identity.submodality, config=identity_config):
                    issues.append("unmatched")

            identities.append(identity)
            study_rows.append(
                {
                    "patient_id": identity.patient_id,
                    "study_instance_uid": identity.study_instance_uid,
                    "series_instance_uid": identity.series_instance_uid,
                    "modality": identity.modality,
                    "series_description": identity.series_description,
                    "submodality": identity.submodality,
                    "modality_key": identity.modality_key,
                    "matched_by": matched_by,
                    "issues": issues,
                }
            )

        duplicate_keys = find_duplicate_modality_keys(identities)

        for row in study_rows:
            issues = row.pop("issues")
            if row["modality_key"] in duplicate_keys:
                issues.append("duplicate modality_key")
            row["issue"] = "; ".join(issues) if issues else None
            rows.append(row)

    df = pd.DataFrame(rows, columns=PREVIEW_COLUMNS)

    return df.sort_values(
        ["patient_id", "study_instance_uid", "modality_key"],
        kind="stable",
        na_position="last",
    ).reset_index(drop=True)
