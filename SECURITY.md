# Security Boundary

Only load checkpoints and dataset bundles from trusted sources.
PyTorch DCP metadata uses Python serialization; tensor `weights_only` reads and
storage-bound checks do not make arbitrary checkpoint metadata safe.

HuggingFace remote model code is not enabled by these loaders. Model and
processor files, media decoders, and their dependencies remain trusted inputs.
Keep those dependencies updated within a tested compatibility range.

Do not publish credentials, private training data, optimizer checkpoints, or
private reference gradients. A model fingerprint checks identity, not trust.

An owner-approved private security contact must be added before publication.
Do not disclose credentials or sensitive data through public issues.
