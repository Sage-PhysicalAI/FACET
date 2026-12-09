[English](getting_started.md) | [简体中文](getting_started.zh.md)

# Quick start

This page uses the depth node as an example to go through environment preparation, configuration and one small sample run. For the complete installation instructions of each node environment, see [Installation](installation.md); for the complete flow from data to reading the results, see [End-to-End Tutorial](tutorial.md). Before running, you need Linux, the NVIDIA driver, ffmpeg / ffprobe, and an initialized pyenv and pyenv-virtualenv. Run all commands from the repository root and replace the example paths with your actual locations.

## 1. Prepare the controller and node environments

The controller environment uses Python 3.12 and is responsible for reading data, scheduling and publishing results:

```bash
pyenv install -s 3.12.13
pyenv virtualenv 3.12.13 dap-controller
pyenv activate dap-controller
python -m pip install -e '.[controller]'
python -m dap.cli list
```

If the environment already exists, simply activate it. `pyenv which python` gives the absolute path of the current interpreter.

**After the controller environment is installed, you still need to install the model environment that actually runs the node.** This example follows the [installation steps in the Depth README](../dap/annotations/depth/README.md#environment-and-assets) to prepare Python 3.11, the node dependencies and the Depth Anything 3 weights; record the interpreter path of that environment, which you write into the environment YAML later. For other nodes, start from [Pipelines](pipelines.md) to reach the respective README.

Some nodes depend on third-party sources in the repository. The first time you use one, run the following preparation commands in the controller environment, then continue with that node's installation steps:

```bash
python -m pip install -r requirements.txt
python scripts/setup_third_party.py
python scripts/setup_third_party.py --check
```

Configure the model paths as described in the node README. Tasks load the model in the node environment automatically, so there is no need to start a model service manually. Install only the nodes you need this time, and do not mix all dependencies into the controller environment.

## 2. Copy the configuration templates

`configs/` provides a set of commented templates. Copy them to your own deployment directory and keep the relative location of the `nodes/` subdirectory:

| Template | What to fill in for this example |
| --- | --- |
| `dataset.example.yaml` | Data location, episode and camera selection; references `nodes/depth.yaml` |
| `nodes/depth.yaml` | Resources; set `max_workers: 1` for the first run |
| `environment.example.yaml` | Ray address, interpreter and working directory for `depth`, `DA3_*` environment variables, storage profile |
| `run.example.yaml` | Isolated test output, persistent state; `max_in_flight: 1` for the first run |

When you use `ray.address: auto` on the local machine, remove `worker_capability` from the node runtime; when that setting is present, the Ray host must declare the corresponding resource. Set `working_dir` to the repository path and `python` to the interpreter path of the node environment.

The default S3 credentials file is `.aws/credentials` under the repository root; to use a different location, set `AWS_SHARED_CREDENTIALS_FILE` and do not put the keys into the YAML. For the meaning of each field, see [Configuration Reference](configuration.md).

## 3. Generate the execution plan

Switch back to the controller environment, check the environment first, then check the configuration and the data selection on the CPU:

```bash
pyenv activate dap-controller
python scripts/check_environment.py my-deploy/run.example.yaml
python -m dap.cli plan my-deploy/run.example.yaml --output my-deploy/plan.json
```

`plan.json` records which inputs this run processes, which parameters it uses, and which tasks jointly produce one output file. This step does not run any model. The subsequent run, progress queries and resume all use this plan; after you modify a YAML file, you need to regenerate the plan.

Depth is scheduled by complete video × camera. Selecting one episode includes the other episodes in the same complete MP4, so check the plan scope before the first run.

## 4. Start Ray and run

In the controller environment, start a local Ray service dedicated to this run, then run the plan:

```bash
ray start --head --num-cpus=16 --num-gpus=1 --include-dashboard=false
python -m dap.cli run --plan my-deploy/plan.json
```

If a usable Ray cluster already exists, connect directly to the configured address; there is no need to start a local service again. For the relationship between resources and concurrency, see [Architecture](architecture.md#scheduling-policies-and-concurrency-settings).

## 5. Check progress and results

Check from another terminal in the controller environment:

```bash
python -m dap.cli progress --plan my-deploy/plan.json
```

`accepted` counts computed results that have been accepted, and `published` counts results that have been delivered; the difference may be waiting for tasks in the same group to complete. The official files are written to `output.root_uri`; read them according to [Output Contracts](output_contracts.md) and the node README. No additional export is needed.

## 6. Stop and resume

Stop a foreground `run` with **Ctrl+C**. For finer-grained recovery scenarios, cleanup and upgrades, see [Operations Manual](operations.md#resume-and-result-delivery). When the dedicated local Ray service is no longer needed, run `ray stop`; do not run this command on a shared node that hosts other tasks.

Keep the plan and `output.state_uri`. After restarting or connecting to Ray, resume with the same plan:

```bash
python -m dap.cli run --plan my-deploy/plan.json
```

If the computation is already complete, you only need to continue with assembly and publication:

```bash
python -m dap.cli publish --plan my-deploy/plan.json
```

Delivering pending results alone requires neither Ray nor models. For failed tasks, a lost state directory and what to do when changing the model or parameters, see [Resume and result delivery](architecture.md#resume-and-result-delivery).
