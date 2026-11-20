"""CPU distributed smoke test and optional two-GPU FSDP smoke test."""
import os
from pathlib import Path
import subprocess
import sys

import pytest
import torch


def _run(mode, tmp_path):
    root = Path(__file__).resolve().parents[1]
    env = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
    env["PYTHONPATH"] = str(root) + os.pathsep + env.get("PYTHONPATH", "")
    if mode == "cpu":
        env["CUDA_VISIBLE_DEVICES"] = ""
    result = subprocess.run([
        sys.executable, "-m", "torch.distributed.run", "--standalone",
        "--nproc-per-node=2", str(root / "tests" / "distributed_worker.py"),
        mode, str(tmp_path),
    ], cwd=root, env=env, check=False, capture_output=True, text=True, timeout=120)
    assert result.returncode == 0, result.stdout + result.stderr


@pytest.mark.distributed
def test_two_rank_cpu_reference_and_scoring(tmp_path):
    _run("cpu", tmp_path)


@pytest.mark.distributed
@pytest.mark.cuda
@pytest.mark.skipif(
    os.environ.get("RUN_FSDP_TESTS") != "1" or torch.cuda.device_count() < 2,
    reason="set RUN_FSDP_TESTS=1 with at least two CUDA devices",
)
def test_two_gpu_fsdp_reference_and_scoring(tmp_path):
    _run("fsdp", tmp_path)
