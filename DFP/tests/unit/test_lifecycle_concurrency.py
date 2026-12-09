import json
import multiprocessing as mp
import threading
from pathlib import Path

from dfp.io.results import write_json_atomic
from tests.support.golden import prepare_env, run_sharded


def _atomic_write_worker(args):
    target, payload, barrier = args
    barrier.wait()
    write_json_atomic(
        Path(target), {"writer": payload, "body": [payload] * 100}, indent=False
    )
    return payload


def test_concurrent_atomic_writer_no_interleaving(tmp_path):
    target = tmp_path / "latest.json"
    ctx = mp.get_context("spawn")
    barrier = ctx.Barrier(8)
    processes = [
        ctx.Process(target=_atomic_write_worker, args=((str(target), i, barrier),))
        for i in range(8)
    ]
    for process in processes:
        process.start()
    for process in processes:
        process.join(timeout=30)
        assert process.exitcode == 0
    final = json.loads(target.read_text())
    assert final["writer"] in range(8)
    assert final["body"] == [final["writer"]] * 100


def test_atomic_writer_thread_concurrent_no_interleaving(tmp_path):
    target = tmp_path / "manifest.json"
    barrier = threading.Barrier(8)
    errors: list[Exception] = []

    def worker(payload):
        barrier.wait()
        try:
            write_json_atomic(
                target, {"writer": payload, "body": [payload] * 100}, indent=False
            )
        except Exception as err:
            errors.append(err)

    threads = [threading.Thread(target=worker, args=(i,)) for i in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert not errors
    final = json.loads(target.read_text())
    assert final["writer"] in range(8)
    assert final["body"] == [final["writer"]] * 100


def _run_same_shard_worker(run_yaml, work_root, barrier):
    from dfp.config import load_run_config
    from dfp.runner.pipeline import run_shard

    cfg = load_run_config(run_yaml, dotlist=["partition.num_shards=1"], shard_index=0)
    barrier.wait()  # Align workers at the publication race.
    run_shard(cfg, work_root=Path(work_root), shard_index=0)


def test_concurrent_same_shard_publication_is_one_valid_generation(tmp_path):
    env = prepare_env(tmp_path)
    work = tmp_path / "work"
    ctx = mp.get_context("spawn")
    barrier = ctx.Barrier(4)
    processes = [
        ctx.Process(
            target=_run_same_shard_worker,
            args=(str(env.run_yaml), str(work), barrier),
        )
        for _ in range(4)
    ]
    for process in processes:
        process.start()
    for process in processes:
        process.join(timeout=30)
        assert process.exitcode == 0
    complete_paths = list(work.rglob("shards/shard_0000/_COMPLETE.json"))
    assert len(complete_paths) == 1
    shard_dir = complete_paths[0].parent
    complete = json.loads((shard_dir / "_COMPLETE.json").read_text())
    episode_lines = (shard_dir / "episodes.jsonl").read_text().splitlines()
    # The publish lock (pipeline.py) serializes the four racing writers so the
    # marker always describes the episodes.jsonl that landed beside it -- no
    # writer's partial/interleaved output survives as the final generation.
    assert complete["episode_count"] == len(episode_lines)
    assert (shard_dir / "config.json").exists()


def test_lifecycle_resumes_after_mixing_executors(tmp_path):
    from dfp.runner.aggregate import run_aggregate

    env = prepare_env(tmp_path)
    work = tmp_path / "work"
    run_sharded(env, work, num_shards=2, shard_indices=(0,), executor="serial")
    run_sharded(env, work, num_shards=2, shard_indices=(1,), executor="pool")
    out = run_aggregate(work, env.out_root.parent)
    manifest = json.loads((out / "manifest.json").read_text())
    # Executor choice is not part of resolved_snapshot, so shards produced by
    # different executors are still recognized as the same run and merge into
    # one complete result.
    assert manifest["partition"] == {
        "num_shards": 2,
        "completed_shards": 2,
        "complete": True,
    }
