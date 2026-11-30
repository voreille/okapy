=======
History
=======

0.3.0 (unreleased)
------------------

* New: ``general.submodality_rules`` assigns submodalities with regex rules per DICOM tag, so ``SeriesDescription`` no longer has to be edited. The ``" --- "`` suffix stays as the fallback.
* New: ``general.submodality_unmatched`` (``warn``/``error``) for series that get no submodality.
* New: ``okapy.dicom.preview.preview_series_identities``, a header-only dry run of the ``modality_key`` each series would get.
* **Breaking:** two or more image series with the same ``modality_key`` in one study now raise ``ValueError`` before that study is converted. Before, both were converted, and their features collided downstream. Remove the extra series, use submodalities, or set ``conversion.continue_on_error`` to skip such studies.
* Changed: multi-valued tags in ``general.additional_dicom_tags`` (e.g. ``ImageType``) are now lists in the output tables instead of a ``"['A', 'B']"`` string.
* ``normalize_submodality`` also turns U+2011 (non-breaking hyphen) into ``_``.

0.1.0 (2019-05-24)
------------------

* First release on PyPI.
* First Commit
