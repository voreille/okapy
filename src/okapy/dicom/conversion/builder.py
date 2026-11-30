from __future__ import annotations

from typing import Any

from okapy.dicom.collector import DicomStudyCollector
from okapy.dicom.conversion.image import SimpleITKImageSeriesConverter
from okapy.dicom.conversion.rtstruct import RTStructMaskConverter
from okapy.dicom.conversion.seg import SegMaskConverter
from okapy.dicom.conversion.step import DicomConversionStep
from okapy.dicom.conversion.suv import PETSUVConverter
from okapy.dicom.identity import (
    RULE_TAGS_ALWAYS_AVAILABLE,
    SUBMODALITY_UNMATCHED_POLICIES,
    SeriesIdentityConfig,
    parse_submodality_rules,
)
from okapy.dicom.walker import DicomWalker


def build_dicom_conversion_step(
    config: dict[str, Any],
) -> DicomConversionStep:
    """Build the DICOM-to-NIfTI conversion step from current Okapy config."""

    general = config.get("general") or {}
    conversion = config.get("conversion") or {}

    identity_config = _build_identity_config(general)
    walker = _build_walker(general)

    collector = DicomStudyCollector(
        walker=walker,
    )

    extension = str(conversion.get("extension", "nii.gz"))

    return DicomConversionStep(
        collector=collector,
        image_converter=SimpleITKImageSeriesConverter(
            extension=extension,
            identity_config=identity_config,
        ),
        pet_converter=PETSUVConverter(
            extension=extension,
            identity_config=identity_config,
        ),
        rtstruct_converter=RTStructMaskConverter(
            extension=extension,
            check_reference=bool(
                conversion.get("check_rtstruct_reference_uid", True)
            ),
        ),
        seg_converter=SegMaskConverter(
            extension=extension,
            check_reference_uid=bool(conversion.get("check_seg_reference_uid", True)),
        ),
        identity_config=identity_config,
        continue_on_error=bool(conversion.get("continue_on_error", False)),
    )


def _build_identity_config(
    general: dict[str, Any],
) -> SeriesIdentityConfig:
    use_submodalities = bool(general.get("submodalities", False))

    unmatched = general.get("submodality_unmatched", "warn")
    if unmatched not in SUBMODALITY_UNMATCHED_POLICIES:
        raise ValueError(
            "general.submodality_unmatched must be 'warn' or 'error', "
            f"got {unmatched!r}."
        )

    raw_rules = general.get("submodality_rules")
    if raw_rules and not use_submodalities:
        raise ValueError(
            "general.submodality_rules is set but general.submodalities is "
            "false; set general.submodalities: true to use submodality rules."
        )

    rules = parse_submodality_rules(
        raw_rules,
        readable_tags=RULE_TAGS_ALWAYS_AVAILABLE | set(_additional_dicom_tags(general)),
    )

    return SeriesIdentityConfig(
        use_submodalities=use_submodalities,
        submodality_separator=str(general.get("submodality_separator", " --- ")),
        submodality_modalities=tuple(
            str(modality)
            for modality in general.get(
                "submodality_modalities",
                ["MR"],
            )
        ),
        submodality_rules=rules,
        submodality_unmatched=unmatched,
    )


def _build_walker(
    general: dict[str, Any],
) -> DicomWalker:
    return DicomWalker(
        additional_dicom_tags=_additional_dicom_tags(general),
    )


def _additional_dicom_tags(
    general: dict[str, Any],
) -> list[str]:
    return [str(tag) for tag in general.get("additional_dicom_tags") or []]
