[English](quantile-statistics.md) | [简体中文](quantile-statistics.zh.md)

# Global q1/q99 and extreme-value filtering

This page covers the `compute-quantiles` command and `ExtremeValueFilter`. Statistics and filtering share the signal mapping and conversion rules in the dataset YAML; the Filter does not maintain a second column mapping. For the complete commands, from computing the statistics to pinning them in the run configuration, see [End-to-end example](../tutorial.md).

## Configuration fields

`dfp compute-quantiles` accepts only one argument, `--config`, which points to the statistics YAML. Its top-level fields:

| Field | Type | Default | Description |
| --- | --- | --- | --- |
| `dataset_name` | string | `""` | Required; must not be blank. Recorded in the `dataset_name` and `provenance` of the artifact, and part of the fingerprint |
| `dataset` | string | `""` | Required in `single` mode: path of the dataset YAML. A relative path is resolved against the directory containing the statistics YAML |
| `columns` | mapping | `{}` | Required in `single` mode: mapping from signal names to lists of dimension indexes. The indexes are dimension indexes within the signal; each list must be non-empty and contain no duplicates, every index must be in range, and no index may point to a dimension whose role is `gripper` |
| `worklist` | string | `null` | Path of the collection worklist, relative to the directory containing the statistics YAML. When given, the root directories of all datasets in the worklist are processed; required in `path_component` mode |
| `output_uri` | string | `""` | Required: location of the artifact; must end with `.json`. A local path is relative to the directory containing the statistics YAML; it can also be `s3://your-bucket/prefix/q1_q99.json` or `mys3:s3://your-bucket/prefix/q1_q99.json`. The artifact must not lie inside any input root |
| `grouping.mode` | string | `"single"` | `single` (all inputs are combined into one group) or `path_component` (grouped by device) |
| `grouping.devices` | list[string] | `[]` | Required in `path_component` mode: the device names, non-empty and without duplicates. Each device name is a single path segment and must not contain `/`, `\`, `:` or whitespace |
| `device_configs` | mapping | `{}` | Required in `path_component` mode: the keys must be exactly the same as `grouping.devices`; each value is `{dataset, columns}`, with the same meaning as the top-level fields of the same names |
| `expected_rows` | int | `40000000` | Estimated total number of frames over the whole statistics scope; determines the candidate capacity of each column. Must be ≥ 1 |
| `tail_fraction` | float | `0.02` | Fraction of candidates kept at each end. Must satisfy `0.01 < tail_fraction <= 0.5` |
| `batch_size` | int | `65536` | Batch size for reading Parquet and for committing accumulators (rows). Must be ≥ 1 |
| `cache_dir` | string | `/tmp/dfp-object-cache` | Object cache directory, relative to the directory containing the statistics YAML |
| `cache_max_bytes` | int | `21474836480` | Object cache limit (bytes), i.e. 20 GiB. Must be ≥ 1 |

Unknown fields, fields with a wrong type, `${...}` interpolation and key names shaped like credentials all make validation fail. `single` mode must not declare `device_configs`; `path_component` mode must not declare the top-level `dataset` and `columns`, and must give `worklist`. All input roots must be non-empty and distinct from each other, and every configured device must have at least one root; otherwise the error `configured device has no input roots` is raised. When `expected_rows`, `batch_size`, `tail_fraction` or `cache_max_bytes` is invalid, the error `invalid expected_rows, batch_size, tail_fraction or cache_max_bytes` is raised.

### Multi-device grouping

In `path_component` mode, the statistics for the roots of different devices are computed separately. Each root is matched against a device name by **complete path segments**: for S3 roots, only the object prefix is matched, not the bucket and not the credentials section. Therefore `device_a_backup` is not the same as `device_a`, and a bucket named `device_a` does not make a root belong to `device_a` either. Zero matches or more than one match both raise the error `device path must match exactly one group`. The signal definitions of all roots of the same device must be identical; different devices can use different signals and numbers of dimensions.

```yaml title="configs/statistics/my_collection.yaml"
dataset_name: my_collection
worklist: /path/to/worklist.json
output_uri: /path/to/statistics/q1_q99.json
grouping:
  mode: path_component
  devices: [device_a, device_b]
device_configs:
  device_a:
    dataset: ../datasets/device_a.yaml
    columns:
      state: [0, 1, 2]
  device_b:
    dataset: ../datasets/device_b.yaml
    columns:
      state: [0, 1, 2, 3]
expected_rows: 3000000
```

When the configuration is resolved, `ExtremeValueFilter` selects the group from the dataset's `root_uri` with the same rule, so one grouped statistics artifact can be used with each device's own dataset YAML and one shared Filter YAML: `dfp collection process` injects `dataset.root_uri` for each dataset, and the Filter selects the corresponding group.

A worklist is the result of one discovery and usually mixes several devices. `scripts/split_worklist_by_device.py` splits it into one worklist per device with the same rule. Each split worklist is still a valid worklist and can be passed to `dfp collection process --worklist` on its own to run with the run configuration of that device:

```bash
python scripts/split_worklist_by_device.py \
  --worklist /path/to/worklist.json \
  --devices device_a device_b \
  --output-dir /path/to/worklists
```

It writes `/path/to/worklists/device_a.json` and `/path/to/worklists/device_b.json` and prints both paths. In each file, `datasets` contains only the entries of that device, `index` is renumbered consecutively from 0 and `discovery.discovered_v3` is rewritten accordingly; the skip counts describe the original discovery. When any device has no data in the worklist, or when a file with the same name already exists in the target directory, the script fails immediately and does not overwrite.

## Implementation workflow

1. The statistics YAML is validated strictly; for the fields, see "Configuration fields". `single` mode references one dataset YAML and a columns mapping; `path_component` mode declares the device list and specifies the dataset YAML and columns for each device.
2. The complete input scope is determined: without a worklist, only the one LeRobot V3 root of the dataset is processed; with a worklist, all roots in the worklist are processed. There is no automatic train/val selection; it must be decided by the input scope.
3. Devices are identified by complete path segments; for the rules, see "Multi-device grouping". Zero matches, more than one match, or a configured device without data all raise an error.
4. The metadata of each root is read, the selected columns are validated and the gripper is excluded. Within one device, the signal conversion definitions, final names, roles and dimension order must be identical; different devices may use different signals and different numbers of dimensions. The input snapshot goes into the fingerprint.
5. The capacity at each end of each column is `ceil(expected_rows * tail_fraction) + 2`, with the default `tail_fraction: 0.02`. `expected_rows` is one estimated frame count for the whole statistics scope; every group uses the same capacity, so there is no need to estimate per-group shares by hand. The capacity is filled on demand; the groups are scanned one after another, and the candidate arrays are released once the previous group is finished, so the candidates of all devices never stay in memory at the same time.
6. Data is read in the order of the physical Parquet files, and S3 objects are streamed into a size-limited disk cache; within a file, the necessary raw columns are read in batches of `batch_size` rows. Complete episodes are still assembled so that conversions such as rotation continuity can be reused. batch_size is therefore not a bound on total memory; room is also needed for the metadata, one episode and temporary arrays.
7. `build_signal` produces the normalized signals from the dataset YAML and selects the columns; raw invalid values take no part in the statistics. Short episodes are accumulated into batches before they are committed to the accumulators. Each column keeps the smallest and largest candidates, and linear quantiles are computed for the actual number of finite values: the candidates are the `capacity` finite values kept at each end, as determined by the candidate capacity; `count` records the number of all finite values; the quantile position is `(count - 1) * q`, and the value is interpolated linearly between the candidates of the corresponding end.
8. After all groups and all columns have succeeded, one complete JSON file is written, and its file name is given by `output_uri`. A local file is created with a temporary file plus a hard link and never overwrites an existing file; S3 uses a single-object PUT with `IfNoneMatch: "*"`, which refuses to overwrite when an object with different content already exists at the target location. A compatible object store must support conditional writes; when it does not, the command fails explicitly and does not fall back to an unconditional overwrite.
9. The command prints the `statistics_sha256` of the final file. Put the URI and this digest into the Filter YAML; see "Pinning the statistics artifact in the Filter".
10. When the configuration is resolved, the Filter loads the file and verifies its digest; after the collection's root_uri override, it selects the group by the same rule. It validates the signal specs, and validates the final dimension names and roles again when the run is initialized; any mismatch fails the run.
11. Each column gets the interval `[q1-alpha*(q99-q1), q99+alpha*(q99-q1)]`. The default is alpha=0.1, which the YAML can override. All columns use this one formula; when `q1 == q99`, the interval is `[q1, q1]`. Boundary values are kept; when any selected column goes out of bounds, the whole frame is flagged as bad. By default, NaN/Inf are flagged as bad.
12. The existing StageResult, keep_segments, events and failure semantics are reused; the original videos and Parquet files are not rewritten.

The statistics job never skips bad input and then publishes an incomplete result: read failures, the absence of a valid column, insufficient candidate capacity and authentication errors all exit with a failure. When a column has no finite values at all, the error `selected column has no finite samples` is raised; when the actual number of frames far exceeds `expected_rows` and a quantile position falls outside the kept candidates, the error `tail capacity insufficient for actual count; increase expected_rows and rerun` is raised. Episode-level and file-level problems in the Filter follow the runner's failure semantics: a local failure is recorded as failed and the other work items continue; mapping validation, authentication and input snapshot changes are raised directly. There is no such thing as "an anomaly still counts as PASS".

When the job is run again with an unchanged input snapshot and unchanged parameters, it verifies the finished file and reuses it instead of scanning the numerical data again; for the rules, see "Reuse rules". After you change the inputs, the configuration or the numerical conversion implementation, use a new `output_uri`; the code version itself does not go into the fingerprint.

## JSON format (format_version=2)

Only one group and one column are shown below; the actual `groups` contains all groups, and the `signals` of each group contain all the selected signals. `spec` is the complete conversion definition generated by the program; do not write it by hand or modify it. In it, `include_dims` is the raw column selection, `dims` is the column selection after normalization, and `names` and `roles` are the names and roles of all dimensions of that signal.

```json
{
  "format_version": 2,
  "dataset_name": "my_dataset",
  "method": "linear",
  "grouping": {"mode": "single", "devices": []},
  "total_frames": 101,
  "capacity_per_tail": 5,
  "groups": {
    "default": {
      "total_frames": 101,
      "signals": {
        "state": {
          "spec": {
            "source_key": "observation.state",
            "include_dims": null,
            "scale": null,
            "dim_names": null,
            "roles": null,
            "orientation": []
          },
          "names": ["joint_0.pos", "gripper.pos"],
          "roles": ["joint", "gripper"],
          "dims": [0],
          "quantiles": {"0": {"q1": 1.0, "q99": 99.0, "count": 101}}
        }
      }
    }
  },
  "fingerprint": "<digest of the input snapshot, the grouping and the statistics definition>",
  "payload_sha256": "<digest of the content with this field removed, used for the reuse check>",
  "provenance": {}
}
```

`provenance` is exactly the object used to compute the fingerprint. It contains `dataset_name`, `grouping`, `statistics` (the three parameters `expected_rows`, `tail_fraction` and `batch_size`), `signals` (the `spec`, `names`, `roles` and `dims` contract of every signal of every group), `inputs` (the `root_uri` of every root of every group and the snapshot of its input objects; the URI of an S3 root carries the section prefix) and `duplicate_episode_policies`. `fingerprint` is the SHA-256 of this object; `payload_sha256` is the digest of the whole file with itself removed. `cache_dir`, `cache_max_bytes` and the code version do not go into the fingerprint.

The Filter's `statistics_sha256` is the digest of **the bytes of the whole file**; take the value that the command prints, and do not mistakenly use the `fingerprint` or `payload_sha256` inside the file.

When each root has been scanned, one line `Quantile computation scanned <frame count> group frames: <root_uri>` is printed to stdout, where the frame count is the running total of that group up to that point. After everything has succeeded, `statistics_sha256: <64 hex digits>` is printed, followed by `quantiles complete: <output_uri>`. The local artifact file is created with `mkstemp` and has mode `0600`. During the computation the job holds a `.quantiles.lock` file lock in `cache_dir`, named after the digest of `output_uri`, so that only one process computes the same output at a time.

### Reuse rules

When a file already exists at the location that `output_uri` points to, the job does not scan the data and only verifies that file:

| Check | When it fails |
| --- | --- |
| `format_version` is 2 and `fingerprint` matches the current run | `statistics output differs; use a new output_uri` |
| The content digest after removing `payload_sha256` equals `payload_sha256` | `statistics artifact checksum mismatch` |
| The file bytes equal the result of re-serializing in the canonical format | `statistics artifact changed during reuse` |

When all checks pass, the file is reused and its `statistics_sha256` is printed. A file whose `format_version` is not 2 is rejected as well, and the statistics must be computed again with a new `output_uri`. The same applies when a new file is written: an existing file with different content at the target location is refused, and only byte-for-byte identical content counts as success. `compute-quantiles` has no separate publish subcommand; the `--output` of `run`, `aggregate` and `run-files` is always a local directory.

### Pinning the statistics artifact in the Filter

Configuration fields of `ExtremeValueFilter`:

| Field | Type | Default | Description |
| --- | --- | --- | --- |
| `statistics_uri` | string | `""` | Required: location of the statistics artifact. A local path is relative to the directory containing the filter YAML; it can also be `s3://your-bucket/prefix/q1_q99.json` or `mys3:s3://your-bucket/prefix/q1_q99.json` |
| `statistics_sha256` | string | `""` | Required: the SHA-256 of the bytes of the whole statistics artifact, as 64 lowercase hexadecimal characters; take the value printed by `compute-quantiles`. There is no implicit refresh |
| `alpha` | float | `0.1` | Fraction by which the interval is extended outwards; must be finite and ≥ 0 |
| `filter_nonfinite` | bool | `true` | When `true`, frames with NaN/Inf on a selected dimension are flagged as bad as well |
| `not_applicable_policy` | string | `"filter"` | The policy applied when there is no dimension that can be analyzed at all (`na_reason` is `no_valid_dimensions`) |

Every time the configuration is resolved (`dfp inspect`, `dfp run`, and so on), the Filter runs the checks below; any failure raises an error, and it never continues running with wrong thresholds:

1. `statistics_uri` is non-empty and `statistics_sha256` matches `[0-9a-f]{64}`; otherwise the error `statistics_uri and pinned statistics_sha256 are required` is raised.
2. The file is read and its whole-file digest is compared; otherwise the error `artifact SHA-256 mismatch` is raised. When the file is on S3, this step needs network access and credentials.
3. The file's `format_version` is 2 and its `method` is `linear`; otherwise the error `unsupported quantile artifact` is raised.
4. The group is selected by the `root_uri` of the dataset, and the groups in the file must match the `grouping` definition.
5. Every statistics signal exists in the dataset YAML, and its `spec` is identical to the signal definition in the dataset YAML; otherwise the error `statistics signal specification mismatch` is raised. The dimensions must be valid and must not include the gripper; `q1` and `q99` must be finite with `q1 <= q99`, and `count >= 1`.
6. When the run is initialized, the final dimension names and roles of the signals are validated again against the statistics artifact; otherwise the error `statistics layout mismatch` is raised.

At runtime, every selected dimension is judged against `[q1 - alpha*(q99 - q1), q99 + alpha*(q99 - q1)]`; see step 11 of "Implementation workflow". The metrics record `lower`, `upper` and `flagged` for each dimension; with `filter_nonfinite: false`, an invalid dimension is recorded as `skipped: invalid_dimension`. The top level records `flagged_frames`, `statistics_sha256`, `statistics_group` and `statistics_dataset`.

## Typical test case 1: single-device statistics and interval boundaries

Test: `tests/unit/test_grouped_quantiles.py::test_single_group_exact_quantiles_and_alpha_boundary`.

1. A real small LeRobot V3 dataset is generated, with two episodes (50 frames and 51 frames) in one Parquet file.
2. Column 0 of state is 0..100 and column 0 of action is 10..110; the gripper is not selected.
3. The expected total number of rows is 101, batch_size=17, and `ceil(101*0.02)+2=5` values are kept at each end.
4. The zero-based position of q1 is `(101-1)*0.01=1` and the position of q99 is 99. Therefore state gets q1=1 and q99=99, action gets q1=11 and q99=109, and count is 101 for both columns.
5. The JSON is saved and reloaded by SHA-256, and the same dataset spec/layout is validated.
6. With the default alpha=0.1, state allows [-8.8,108.8] and action allows [1.2,118.8].
7. Six frames are fed in; in the test, the boundaries are computed directly with the same formula to avoid the ambiguity of floating-point literals:

| Frame | state | action | Result |
|---|---:|---:|---:|
| 0 | lower bound | 50 | kept |
| 1 | upper bound | 50 | kept |
| 2 | lower bound minus 0.01 | 50 | state out of bounds |
| 3 | upper bound plus 0.01 | 50 | state out of bounds |
| 4 | NaN | 50 | invalid raw value |
| 5 | 50 | 200 | action out of bounds |

8. The final keep_segments is `[[0,2]]` and flagged_frames=4. The events are `[2,5)` for state and `[5,6)` for action. This shows that the statistics aggregate across episodes, that the filter compares state and action independently, that the boundaries are inclusive, and that an anomaly in any column flags the whole frame.

## Typical test case 2: cross-task statistics per device on synthetic data

Test: `tests/unit/test_grouped_quantiles.py::test_grouped_tasks_merge_and_filter_selects_root_after_override`.

1. Three real small LeRobot roots are built, each with 101 frames and two episodes: the state of `tasks/device_a/task_a` is 0..100, that of `tasks/device_a/task_b` is 100..200, and that of `tasks/device_b/task_c` is 1000..1100 with a different column width.
2. collection discovery generates a worklist that contains the three roots.
3. The statistics declare devices=[device_a,device_b], each referencing its own mapping. The total number of frames is 303, and the capacity of each column at each end is 9.
4. The two tasks of device_a go into the same group: 202 frames, including the duplicated value 100. The sorted positions are 2.01 and 198.99, so state has q1=2.01 and q99=197.99. device_b on its own gets q1=1001 and q99=1099; it is not polluted by the low values of device_a.
5. Both groups are written into one JSON. The filtering uses one shared Filter YAML.
6. The dataset.root_uri override of collection is simulated: the root of device_a automatically selects the device_a statistics; when it is switched to the dataset YAML of device_b and pointed at the root of device_b, device_b is selected automatically and a real run_shard is completed.
7. Finally, the state mapping of device_b is deliberately changed to the action field; initialization rejects the inconsistent spec, so the run cannot continue with wrong thresholds.

Also covered: zero and multiple path matches, empty device groups, corrupted Parquet without publishing partial statistics, all-NaN data and insufficient capacity, S3 output read back by digest, conditional-write races, authentication failures, result reuse and tampering, the child worklist format, and the existing serial/process-pool consistency.

## Complete run example

For the complete commands, from computing the statistics and reading the digest to passing the digest to `dfp run` with a dotlist, see [End-to-end example](../tutorial.md).

The regression tests for multi-device grouping are in `tests/unit/test_grouped_quantiles.py`.
