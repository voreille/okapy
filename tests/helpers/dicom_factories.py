"""Small builders for in-memory DICOM series/studies and header-only files.

Used by the series identity / submodality rule tests. The in-memory builders
produce the same ``DicomSeries``/``DicomStudy`` objects the collector would;
``write_header_dicom`` writes a minimal (pixel-less) DICOM Part 10 file that
``DicomWalker`` accepts.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pydicom
from pydicom.dataset import Dataset, FileMetaDataset
from pydicom.uid import ExplicitVRLittleEndian

from okapy.dicom.models import DicomFileRecord, DicomSeries, DicomStudy


SOP_CLASS_BY_MODALITY = {
    "CT": "1.2.840.10008.5.1.4.1.1.2",
    "MR": "1.2.840.10008.5.1.4.1.1.4",
    "PT": "1.2.840.10008.5.1.4.1.1.128",
    "RTSTRUCT": "1.2.840.10008.5.1.4.1.1.481.3",
    "SEG": "1.2.840.10008.5.1.4.1.1.66.4",
}


def make_series(
    series_uid: str,
    modality: str,
    description: str | None,
    *,
    study_uid: str = "1.2.840.99.1",
    patient_id: str = "P001",
    extra_dicom_tags: dict[str, object] | None = None,
    referenced_series_uids: tuple[str, ...] = (),
) -> DicomSeries:
    record = DicomFileRecord(
        path=Path(f"/nonexistent/{series_uid}.dcm"),
        sop_class_uid=SOP_CLASS_BY_MODALITY.get(modality),
        modality=modality,
        patient_id=patient_id,
        study_instance_uid=study_uid,
        series_instance_uid=series_uid,
        sop_instance_uid=f"{series_uid}.1",
        instance_number=1,
        series_description=description,
        image_position_patient=None,
        image_orientation_patient=None,
        referenced_series_uids=referenced_series_uids,
        extra_dicom_tags=dict(extra_dicom_tags or {}),
    )
    return DicomSeries(
        series_instance_uid=series_uid,
        modality=modality,
        records=(record,),
    )


def make_study(
    *series: DicomSeries,
    study_uid: str = "1.2.840.99.1",
    patient_id: str = "P001",
) -> DicomStudy:
    return DicomStudy(
        study_instance_uid=study_uid,
        patient_id=patient_id,
        series=tuple(series),
    )


def write_header_dicom(
    path: Path,
    *,
    modality: str,
    patient_id: str,
    study_uid: str,
    series_uid: str,
    sop_uid: str | None = None,
    series_description: str | None = None,
    extra: dict[str, Any] | None = None,
) -> Path:
    """Write a minimal header-only DICOM file (no PixelData)."""

    sop_class_uid = SOP_CLASS_BY_MODALITY[modality]
    sop_uid = sop_uid or f"{series_uid}.1"

    file_meta = FileMetaDataset()
    file_meta.MediaStorageSOPClassUID = sop_class_uid
    file_meta.MediaStorageSOPInstanceUID = sop_uid
    file_meta.TransferSyntaxUID = ExplicitVRLittleEndian

    ds = Dataset()
    ds.file_meta = file_meta
    ds.SOPClassUID = sop_class_uid
    ds.SOPInstanceUID = sop_uid
    ds.Modality = modality
    ds.PatientID = patient_id
    ds.StudyInstanceUID = study_uid
    ds.SeriesInstanceUID = series_uid
    ds.InstanceNumber = 1
    if series_description is not None:
        ds.SeriesDescription = series_description
    for keyword, value in (extra or {}).items():
        setattr(ds, keyword, value)

    path.parent.mkdir(parents=True, exist_ok=True)
    pydicom.dcmwrite(str(path), ds, enforce_file_format=True)
    return path
