[English](README.md) | [简体中文](README.zh.md)

# Configuration templates

This directory holds a set of YAML templates that you can copy as they are. They show which fields each kind of configuration has and what each field controls; all paths are placeholder values that you replace with your own data, model and machine paths. For the full meaning of the fields, see [Configuration Reference](../docs/configuration.md).

| File | Question it answers |
| --- | --- |
| [dataset.example.yaml](dataset.example.yaml) | Where the data is, how numeric rows correspond to video frames, which nodes run |
| [nodes/](nodes/) | One per node type: model, parameters and the resources of each worker |
| [environment.example.yaml](environment.example.yaml) | The Python environment of each node, the Ray address, local staging and storage credentials |
| [run.example.yaml](run.example.yaml) | Where results are written, and how concurrency, retries and timeouts are set |

## How to use them

1. Copy the three template files and the `nodes/*.yaml` files you need into your own deployment directory, keeping the `nodes/` subdirectory at the same relative position.
2. In the dataset YAML, fill in the data location and the episode and camera selection, and list the nodes to run.
3. In the node files, fill in the model paths and parameters. Only `type`, `runtime` and the required `params` are mandatory; the other parameters take the defaults from `dap/registry.py`, and a misspelled field name is rejected at parse time.
4. In the environment YAML, fill in the interpreter, working directory and `identity` of each node type. Update `identity` when pinned dependencies or model assets change.
5. In the run YAML, fill in the output location. For the first run, use an isolated test output, `max_workers: 1` and `max_in_flight: 1`.

```bash
python -m dap.cli plan my-deploy/run.example.yaml --output my-deploy/plan.json
```

`plan` only reads the metadata and runs no model; the plan it generates lists the inputs processed in this run, the parameters used, and which tasks jointly produce one output file.

## Adapting them to your own dataset

The templates target LeRobot v3 datasets. When a dataset's column names, clock convention or episode-level auxiliary tables differ from the defaults, no code change is needed; declare them under `source` in the dataset YAML:

- `row_mapping`: the exact projection for cases where numeric rows and video frames do not correspond one to one; used by instance segmentation, DINOv2, CLIP and calibration.
- `time_policy`: the matching rule for cases where the clocks of numeric rows and video frames differ; used by keyframe to publish labels on numeric frame indices.
- `episode_tables`: auxiliary tables that provide episode-level fields for node path templates.

The comments in [dataset.example.yaml](dataset.example.yaml) contain complete examples of the fields and required files of all three.

## Conventions

- Credentials are never written into YAML. The dataset and run files only reference names in `storage_profiles` of the environment.
- The templates contain no specific cluster, bucket or personal path. When you add a field, update the templates and the [Configuration Reference](../docs/configuration.md) together.
- A node type can appear only once in a dataset configuration; when you need different parameters, use another run configuration and output location.
