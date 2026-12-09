[English](README.md) | [简体中文](README.zh.md)

# Instance Segmentation · instance segmentation and tracking

Qwen3-VL builds an object inventory from multiple frames, then SAM 3.1 performs segmentation and within-episode tracking. The optional ReID results are generated on the CPU by a separate model environment.

## Processing steps

Several frames are sampled from the episode and the VLM lists the visible object classes; each class is passed to SAM as a text prompt, which yields per-frame masks and tracks. With `reid: true`, the identity merge results within the episode are output separately.

## Environment and assets

Run from the repository root, with pyenv installed and the [node preparation steps](../../../docs/getting_started.md#1-prepare-the-controller-and-node-environments) done. Skip creating environments and source directories that already exist.

```bash
pyenv install -s 3.12.13
pyenv virtualenv 3.12.13 dap-sam-vlm
pyenv activate dap-sam-vlm
python -m pip install -r docs/deployment/sam_vlm.txt
python -m pip install --no-deps -e third_party/sam3
python -m pip install -e .
python -m pip check
pyenv which python
```

Enter the interpreter path printed last into `runtimes.instance_segmentation.python` in the environment YAML, and set `working_dir` to the repository path. SAM and the VLM each use a separate sub-environment: `SAM3_PY` and `VLM_PY` are their interpreters, `ANNO_RESOURCE_ROOT` is the source root that contains the fixed-version manifest and patches, and `SAM3_CKPT` and `VLM_MODEL_PATH` are the weight locations. Switch back to the controller environment before you run tasks.

See [assets.yaml](../../../assets/assets.yaml) for model assets and checksums, and [sam_vlm.txt](../../../docs/deployment/sam_vlm.txt) for the dependency snapshot.

## Inputs and scheduling

LeRobot v3 RGB videos. By default, scheduling is by **episode × camera**: each viewpoint of an episode is an independent task, and the tasks that together make up one output file are published together.
With `task_granularity: episode`, this changes to joint multi-view processing: one task first builds the inventory once for all viewpoints, then runs inference viewpoint by viewpoint.

For datasets whose numeric rows do not map one-to-one to video frames, declare `source.row_mapping` in the dataset YAML; the node runs inference on the physical frames and then projects the masks back onto the numeric rows.

## Output contract

```text
<root>/instance_segmentation/<dataset_key>/data/…parquet
<root>/instance_segmentation_reid/<dataset_key>/data/…parquet
```

Both result sets contain an `observation.instance_segmentation.<camera>` column: normalized bbox, COCO mask RLE, class and track ID; the necessary metadata, task prompts and ReID audit are published as well.

The five source index values and the row order are unchanged; after processing, `[]` means no detection and `null` means not processed. The native and ReID IDs must not be mixed; the scope of an ID is episode × camera.
ReID only adjusts identities and duplicate records; it does not automatically fill in missing mask frames. When a known conditioning frame is missing, the masks already returned can be kept; a structural success must not be taken as propagation coverage of the whole span.

## Execution and recovery

Run as described in [Quick Start](../../../docs/getting_started.md); the same plan can be resumed, and to deliver pending results only, use `dap publish --plan ...`. Use a new output location when you change the model, the prompts or the selection scope of existing files.

## Verification and related documentation

```bash
python -m pytest -q tests/instance_segmentation tests/dap/test_instance_cameras.py
```

See the [node YAML](../../../configs/nodes/instance_segmentation.yaml) for parameters, and its comments for what `inventory_prompt` does. For implementation details, see [inference](inference.py), [multiview](multiview.py) and [planning](planning.py).
