## ️ Installation

For pyradiomics integration, only works with python 3.10, so pyradiomics will be an optional dep soon
```bash
conda create -n okapy-pyradiomics python=3.10
conda activate okapy-pyradiomics

python -m pip install --upgrade pip setuptools wheel
python -m pip install numpy scipy SimpleITK
python -m pip install pyradiomics==3.0.1 --no-build-isolation

python -m pip install -e .
```

## Configuration

### `general`: submodalities

By default a series is identified by its DICOM `Modality` (`CT`, `MR`, `PT`…). With submodalities, series of one modality get distinct keys such as `MR_ADC` or `MR_T2MAP`. This key (`modality_key`) is used to select preprocessing and feature settings, and appears in the output tables.

```yaml
general:
  submodalities: true                  # default false
  submodality_separator: " --- "       # default " --- "
  submodality_modalities: [MR]         # default [MR]; add CT, PT… to give them submodalities too
  submodality_rules:                   # optional; needs submodalities: true
    ADC:   {SeriesDescription: "(?i)adc"}
    T2MAP: {SeriesDescription: "(?i)t2.?map"}
  submodality_unmatched: warn          # "warn" (default) or "error"
```

A series gets its submodality like this. It only applies to series whose modality is in `submodality_modalities`:

1. **Rules.** Each rule maps a name to one regex per DICOM tag. A rule matches when **all** its regexes match (`re.search`, so anchor with `^…$` if needed, and add `(?i)` to ignore case). The rule name becomes the submodality as written, so `ADC` gives `MR_ADC`. A series that matches **several** rules is an error: make the rules mutually exclusive, e.g. `T2: {SeriesDescription: "(?i)t2(?!.?map)"}` next to `T2map: {SeriesDescription: "(?i)t2.?map"}`.
2. **Separator.** If no rule matches, a `SeriesDescription` ending in `" --- <NAME>"` gives `<NAME>` (spaces, `-`, `/` and non-breaking hyphens become `_`).
3. Otherwise the series has no submodality. It then logs a warning, or raises if `submodality_unmatched: error`.

Rule details:
- Rule names may only contain letters and digits, optionally separated by single `_` (e.g. `ADC`, `T2map`, `T1_Venous`).
- Rules can use `SeriesDescription`, `Modality`, or any tag listed in `general.additional_dicom_tags`. Multi-valued tags such as `ImageType` are joined with `\`, e.g. `{ImageType: "^DERIVED\\\\PRIMARY\\\\ADC$"}`. Tags are read from the first file of the series, so use series-level tags.
- A rule is ignored for series whose modality is not in `submodality_modalities`.
- An invalid configuration raises `ValueError` when the pipeline is built, before any DICOM is read.

### Duplicate `modality_key` check

Two or more image series in one study with the same `modality_key` (two `CT`, two `PT`, two `MR_ADC`…) raise a `ValueError` before that study is converted. Otherwise their features would overwrite each other downstream, e.g. in QuantImage. To fix it, either:
- remove the wrong series, or
- set `submodalities: true`, add the modality to `submodality_modalities`, and give each series a distinct submodality.

With `conversion.continue_on_error: true` the study is logged and skipped, and the other studies still run.

### Dry run: preview the identities

`preview_series_identities` reads only the DICOM headers, with the same config as the pipeline, and writes nothing. Use it to tune the rules before a full extraction:

```python
from okapy.dicom.preview import preview_series_identities

df = preview_series_identities("/data/pancreatitis", config)
print(df[["patient_id", "series_description", "modality_key", "matched_by", "issue"]])
```

- **One row per image series.** `matched_by` is `rule:<NAME>`, `separator` or empty.
- **The `issue` column** reports `unmatched`, `multiple rules: …` and `duplicate modality_key` instead of raising, so you can fix every problem in one pass.
- **Workflow:** write the rules, preview, fix until `issue` is empty everywhere, then extract.
