"""Unit tests for how ``DicomWalker`` stores ``additional_dicom_tags`` values.

The walker's ``_get_dicom_value`` docstring promises that multi-valued tags
become lists. pydicom 3 returns ``MultiValue`` (not a ``list`` subclass), so a
multi-valued tag such as ImageType must still come back as a Python ``list`` of
scalars, which is what submodality rules join with a backslash. Single-valued
tags (strings, IS/DS numbers) keep their current behaviour.
"""

from __future__ import annotations

from tests.helpers.dicom_factories import write_header_dicom
from okapy.dicom.walker import DicomWalker


EXTRA = {
    "ImageType": ["DERIVED", "PRIMARY", "ADC"],
    "PixelSpacing": ["0.5", "0.75"],
    "ProtocolName": "ep2d_ADC",
    "EchoNumbers": 2,
    "SliceThickness": "2.5",
}


def _read_extra_tags(tmp_path):
    write_header_dicom(
        tmp_path / "mr.dcm",
        modality="MR",
        patient_id="P001",
        study_uid="1.2.3",
        series_uid="1.2.3.4",
        series_description="Pancreas",
        extra=EXTRA,
    )
    walker = DicomWalker(
        additional_dicom_tags=[*EXTRA, "InstanceNumber"],
    )
    (record,) = walker.collect_records(tmp_path)
    return record.extra_dicom_tags


def test_multi_valued_string_tag_is_a_python_list_of_str(tmp_path):
    value = _read_extra_tags(tmp_path)["ImageType"]

    assert type(value) is list
    assert value == ["DERIVED", "PRIMARY", "ADC"]
    assert all(isinstance(item, str) for item in value)


def test_multi_valued_numeric_tag_is_a_python_list(tmp_path):
    value = _read_extra_tags(tmp_path)["PixelSpacing"]

    assert type(value) is list
    assert value == [0.5, 0.75]


def test_single_valued_string_tag_stays_a_string(tmp_path):
    assert _read_extra_tags(tmp_path)["ProtocolName"] == "ep2d_ADC"


def test_single_valued_integer_tags_stay_integers(tmp_path):
    tags = _read_extra_tags(tmp_path)

    assert tags["EchoNumbers"] == 2
    assert isinstance(tags["EchoNumbers"], int)
    assert tags["InstanceNumber"] == 1
    assert isinstance(tags["InstanceNumber"], int)


def test_single_valued_decimal_tag_stays_a_float(tmp_path):
    value = _read_extra_tags(tmp_path)["SliceThickness"]

    assert value == 2.5
    assert isinstance(value, float)


def test_absent_tag_is_not_stored(tmp_path):
    write_header_dicom(
        tmp_path / "mr.dcm",
        modality="MR",
        patient_id="P001",
        study_uid="1.2.3",
        series_uid="1.2.3.4",
        series_description="Pancreas",
    )
    (record,) = DicomWalker(additional_dicom_tags=["ImageType"]).collect_records(
        tmp_path
    )

    assert "ImageType" not in record.extra_dicom_tags
