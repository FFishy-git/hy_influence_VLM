# Publication Status

Technical release checks are automated; publication authorization is not.

## Required Owner Decision

Before making this repository public, the copyright owner must:

1. Approve publication of the source and identify the authorized copyright holder.
2. Choose a code license and add its complete text as `LICENSE`.
3. Set `project.license` in `pyproject.toml` to the corresponding SPDX expression.
4. Add accurate maintainer/contact information and audit any third-party code origins.

No license or ownership has been invented in this repository.
`python scripts/check_release.py --require-license` intentionally fails until
the license file and metadata exist. Adding them alone is not proof of approval.
The `publication` CI job will remain red until this owner decision is recorded.

## Dataset Boundary

The previously reviewed image/text bundle has unverified redistribution rights.
It must remain private and outside the repository. The examples now use an
original, locally generated synthetic fixture or user-provided authorized data.

## Release Checks

```bash
pip install -e ".[dev]"
pytest
python -m build
python -m twine check dist/*
python scripts/check_release.py --require-license --artifacts dist
```

The checker inspects Git's proposed file set (including untracked non-ignored
files) and built artifacts for dataset payloads, checkpoints, secrets, and missing
source-test resources. It is a targeted guard, not a comprehensive security audit.

CI runs CPU tests on Python 3.11 and 3.13 and repeats tests from the source archive.
CUDA, Triton, and two-GPU FSDP checks are opt-in:

```bash
RUN_CUDA_TESTS=1 pytest -m cuda
RUN_FSDP_TESTS=1 pytest tests/test_distributed.py -k fsdp
```

The distributed CPU smoke test runs by default. Full-size VLM/MoE-VLM studies
still require a representative checkpoint, optimizer state, and authorized data.
The supported dependency ranges are deliberately restricted to the validated
PyTorch 2.10 and Transformers 4.57 APIs.

## Artifact Migration

Version 0.2 uses reference schema `contrastive_is.reference_gradient/v2`.
Rebuild older references; local-shard fingerprints from v1 cannot establish
identity after resharding. File-backed scoring now requires matching full model
fingerprints, scope, dtype, and checkpoint identifiers.

Pipeline and scoring CLIs require AdamW state by default. Identity
preconditioning must be requested explicitly and is recorded in the score audit.
