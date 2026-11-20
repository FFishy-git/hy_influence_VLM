"""Two-rank reference/scoring smoke test invoked by test_distributed.py."""
from datetime import timedelta
import json
import os
from pathlib import Path
import sys

import torch
import torch.distributed as dist
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.tensor import distribute_tensor, Shard

from contrastive_is.models.loader import model_fingerprint
from contrastive_is.workflow.reference import build_contrastive_reference
from contrastive_is.workflow.score import score_candidates
from contrastive_is.workflow.verify_reference import verify_reference_dir


class SmallLM(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.embed = torch.nn.Embedding(12, 8)
        self.proj = torch.nn.Linear(8, 12)

    def forward(self, input_ids, **kwargs):
        return self.proj(self.embed(input_ids))


def main():
    mode, directory = sys.argv[1:]
    root = Path(directory)
    cuda = mode == "fsdp"
    if cuda:
        torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    dist.init_process_group("nccl" if cuda else "gloo", timeout=timedelta(seconds=60))
    try:
        rank = dist.get_rank()
        torch.manual_seed(10)
        model = SmallLM()
        fingerprint = model_fingerprint(model)
        if cuda:
            from torch.distributed.fsdp import fully_shard
            fully_shard(model)
        else:
            mesh = init_device_mesh("cpu", (2,))
            sharded = SmallLM()
            for name in ("embed", "proj"):
                module = getattr(sharded, name)
                original = getattr(model, name)
                for pname, param in original.named_parameters():
                    setattr(module, pname, torch.nn.Parameter(distribute_tensor(param.detach(), mesh, [Shard(0)])))
            assert model_fingerprint(sharded) == fingerprint
        assert model_fingerprint(model) == fingerprint
        if rank == 0:
            root.mkdir(parents=True, exist_ok=True)
            pairs = [{
                "sample_id": f"r{i}",
                "positive": {"input_ids": [1, 2, 3], "labels": [-100, 2, 3]},
                "negative": {"input_ids": [1, 2, 4], "labels": [-100, 2, 4]},
            } for i in range(3)]
            candidates = [{
                "sample_id": f"c{i}", "input_ids": [1, 2, 3], "labels": [-100, 2, 3],
            } for i in range(3)]
            for name, rows in (("pairs.jsonl", pairs), ("candidates.jsonl", candidates)):
                (root / name).write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
        dist.barrier()
        build_contrastive_reference(model, root / "pairs.jsonl", root / "q", num_workers=0)
        if rank == 0:
            verify_reference_dir(root / "q")
        dist.barrier()
        result = score_candidates(
            model, root / "candidates.jsonl", q=root / "q",
            out_dir=root / "score", num_workers=0, oracle_check_packs=1,
        )
        assert result["audit"]["unique_candidates"] == 3
        assert result["audit"]["oracle_checked_packs"] >= 1
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
