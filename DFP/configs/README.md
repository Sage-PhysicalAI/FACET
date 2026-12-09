[English](README.md) | [简体中文](README.zh.md)

# Configuration directory

`configs/` holds four kinds of YAML: dataset (where the data is and which signals to read), filter (the parameters of each filter), run (which dataset and filters one run uses) and statistics (the inputs and outputs of `dfp compute-quantiles` / `dfp compute-similarity`). `cameras/` holds the camera calibration used by the FK diagnostic videos and the video-state consistency filter.

## Examples that run as is

| Files | Purpose |
| --- | --- |
| `runs/20260721_so101.yaml` + `datasets/svla_so101_pickplace.yaml` | Matches the public sample dataset that `python scripts/download_sample_dataset.py` downloads by default. `root_uri` points at `datasets/svla_so101_pickplace` in the current directory, so nothing needs editing when commands run from the repository root |
| `runs/example_synth.yaml` + `datasets/example_synth.yaml` | A layout example for seven-dimensional synthetic data (dimensions 3–5 are RPY). That data is not shipped; the file only illustrates the configuration structure |

```bash
python scripts/download_sample_dataset.py
dfp inspect --config configs/runs/20260721_so101.yaml
dfp run --config configs/runs/20260721_so101.yaml --output outputs/so101
```

## Other examples

`abc_130k_*`, `hifi_umi_*` and `abc-sim/` are complete deployment examples for specific datasets; they show how the extreme-value, FK, video and deduplication filters are configured. Every path and URI in them is a placeholder that you must replace with your own location: `datasets/` and `outputs/` resolve against the current directory, and `s3://your-bucket/...` has to point at your bucket.

## Templates

`filters/*.yaml` are the parameter templates of the filters; see the [configuration field reference](../docs/reference/config.md) and each filter's documentation page for the meaning of the fields. `filters/fk_consistency.example.yaml` has to be filled in for your robot (model path, joint mapping, EE link), and placeholder values such as `models` or `statistics_uri` must be replaced before a run.

## Conventions

- A relative `root_uri` resolves against the current directory of the command; `~` and environment variables are not expanded.
- Fields that refer to other files resolve against the directory of the YAML they are written in: `dataset` and `config` in a run YAML, `statistics_uri` and `arm_bases_uri` in a filter YAML, `output_uri` and `cache_dir` in a statistics YAML. That is why the examples spell a statistics artifact as `../../outputs/...`, which lands under `outputs/` at the repository root.
- Object storage is written as `s3://bucket/prefix` or `<section>:s3://bucket/prefix`; credentials come from a local credentials file, see [Configure a dataset](../docs/configuration.md).
- S3 credentials and the VLM API key never go into YAML.
