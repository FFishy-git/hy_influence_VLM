# Dataset Policy

No third-party dataset is included in the public source distribution.
Dataset directories are ignored by Git and excluded from release archives.

Generate original geometric images for a local pipeline smoke test:

```bash
python examples/image2000_correlation/generate_synthetic.py
```

These labels are deterministic synthetic ground truth, not human or model
judge ratings. Correlations on this fixture do not establish real-world quality.

For external datasets, retain the source identifiers, source versions, licenses,
required attribution, and redistribution approval for both media and text.
Path rewriting, anonymization, and compression do not establish redistribution rights.
Do not add the previously reviewed image bundle to Git or release archives.
