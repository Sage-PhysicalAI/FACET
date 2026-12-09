[English](README.md) | [简体中文](README.zh.md)

<div align="center">
  <h1>FACET</h1>
  <p><b>An Efficient Toolkit for Robotics Dataset Filtering and Multimodal Annotation</b></p>
  <p>
    <a href="https://arxiv.org/abs/2612.08839"><img alt="Paper" src="https://img.shields.io/badge/Paper-B31B1B"></a>
    <a href="https://sage-physicalai.github.io/FACET-HOMEPAGE/"><img alt="Homepage" src="https://img.shields.io/badge/Homepage-1F64C8"></a>
    <a href="https://huggingface.co/datasets/InternRobotics/FACET"><img alt="Dataset" src="https://img.shields.io/badge/Dataset-0E7490"></a>
  </p>
</div>

![FACET annotation modalities on real and simulated robot data](assets/figure1.png)

<p align="center"><i>Figure 1 from the paper: illustrative source observations and annotation modalities. Dashed outlines denote filtered samples.</i></p>

FACET is a composable toolkit for preparing **LeRobot v3** robot datasets. It splits data preparation into two independent pipelines that both run on unchanged source recordings: **DFP** (Data Filter Pipeline) decides which episodes and frames are worth training on, and **DAP** (Data Annotation Pipeline) generates multimodal annotations that stay frame-aligned with the source videos.

## Highlights

- **Declarative and extensible.** Datasets, method parameters and execution settings are declared in YAML, and every annotation node runs in its own model environment, so models with conflicting dependencies share one workflow.
- **From one machine to a cluster.** DFP runs in parallel on one machine or in shards that are merged across machines; DAP scales from a single-GPU trial to a multi-host Ray cluster and resumes from where it stopped.
- **Filter and annotate independently.** DFP and DAP have no code dependency on each other and can be installed and used separately: tighten the selection rules without regenerating annotations, or add a new supervision modality without rerunning the quality checks.
- **Anchored to the source.** Every output keeps a one-to-one correspondence with the source episodes and frames, so filtering results and annotations can be updated, reused and combined into training views without rebuilding the dataset.
- **Non-destructive.** Both pipelines only read the original Parquet files and videos, and write every result to a separate output directory. The source dataset is never modified or rebuilt.

## Two pipelines at a glance

Both pipelines read a LeRobot v3 dataset from a local disk or S3.

| &nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp; | **DFP** · [Data Filter Pipeline](DFP/README.md) | **DAP** · [Data Annotation Pipeline](DAP/README.md) |
| --- | --- | --- |
| What it does | Decides by rules whether each episode and each frame is kept | Computes 10 annotations for every episode |
| Built in | **10 filters**: sudden change, motionless trim, human-motion trim, state/action alignment, extreme value, FK consistency, instruction consistency, video quality, video-state consistency, episode deduplication | **10 annotation products**: depth, surface normals, optical flow, edges, DINOv2 and CLIP features and tokens, instance segmentation and tracking, subtask segmentation, camera pose, end-effector trace |
| What you get | One result directory per dataset: `episodes.jsonl` with the keep/drop decisions and kept frame ranges, `events.jsonl`, `summary.json`, `manifest.json` | One published directory per node and dataset: annotation videos or Parquet files that correspond one to one to the source episodes and frames |
| Runs on | One Python 3.10+ environment; the video filters need a GPU | A Python 3.12 controller environment plus one model environment per node; a GPU |
| Scales | Single machine in one step; shards aggregated across machines; a resumable GPU file queue | Single-machine Ray; a multi-host Ray cluster; resume from the plan |

## Quick start

DFP and DAP are installed separately, each from its own directory. That directory is what their documentation calls the repository root: `DFP/` or `DAP/`, never `FACET/`. The commands below are the shortest path to a first result; the complete flows are in the two pipeline READMEs.

### DFP

With Python 3.10 or newer. The example configuration runs three numeric filters on a small official dataset, so no GPU is needed:

```bash
cd DFP
python -m pip install -e '.[download]'
python scripts/download_sample_dataset.py          # downloads to DFP/datasets/ by default
dfp run --config configs/runs/20260721_so101.yaml --output outputs/so101
```

On success the command prints `run complete: outputs/so101/svla_so101_pickplace`, and that directory is the final result.

### DAP

In a dedicated Python 3.12 environment. The controller environment only schedules:

```bash
cd DAP
python -m pip install -e '.[controller]'
python -m dap.cli list                              # lists the 9 annotation nodes
```

Each node needs its own model environment and weights. The [DAP README](DAP/README.md) walks through the depth node from the configuration templates to `plan` and `run`.

## Using the two together

The two pipelines connect through the LeRobot v3 data format, so they can also run one after the other: filter first, then annotate only what was kept.

1. Run DFP. `episodes.jsonl` then holds the `status` of every episode (`kept`, `filtered` or `failed`) and its kept frame ranges `keep_segments`.
2. Write the indices of the episodes whose `status` is `kept` into the selection of the DAP dataset YAML, so that DAP annotates only those episodes:

   ```yaml
   selection:
     episodes: [0, 3, 7]   # episode_index values with status kept in DFP's episodes.jsonl
   ```

3. Run `dap plan` and `dap run` as usual.

## Documentation

Each pipeline has its own documentation, in English and Simplified Chinese; switch with the links at the top of each page.

| Documentation | Content |
| --- | --- |
| [DFP documentation](DFP/docs/index.md) | Installation and first run, configuration, running and sharding, understanding outputs, the 10 filters, CLI reference |
| [DAP documentation](DAP/docs/README.md) | Quick start, installation, end-to-end tutorial, configuration, CLI reference, output contracts, deployment and operations |

To add a filter or a node, or to run the tests, see [DFP development and tests](DFP/docs/extending/development.md) and the [DAP development guide](DAP/docs/development.md).

## License and Citation

FACET's own code is released under [CC BY-NC-SA 4.0](LICENSE). If you use FACET in your research, please cite the [technical report](https://arxiv.org/abs/2612.08839).

Commercial use requires a separate license from the maintainers. The third-party components and models that FACET builds on keep their own licenses, and several of them are non-commercial only; the full list, with the license of every component and its commercial-use status, is in [THIRD_PARTY_LICENSES.md](THIRD_PARTY_LICENSES.md).

```bibtex
@article{FACET,
    title={{FACET}: An Efficient Toolkit for Robotics Dataset Filtering and Multimodal Annotation},
    author={Yu Liu and Feng Jiang and Zhengbang Zhu and Yufei Xue and Yiming Sun and Yue Xin and Yang Tang and Zhe Cao and Zizun Li and Yingxian Xu and Tao Lu and Haoyu Guo and Weinan Zhang and Ming Zhou},
    journal={arXiv preprint arXiv:2612.08839},
    year={2026},
}
```
