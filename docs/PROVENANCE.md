# Provenance and audit trail

## Frozen identities

- Model revision: `a09a35458c702b33eeacc393d103063234e8bc28`
- Lens revision: `a4114d7752d11eb546e6cf372213d7e75526d3a1`
- Lens SHA-256: `3b3ab44cd67c2ad1f26e9f66eb269db31289b6328585b0459a47e6d3814cba29`
- Dataset revision: `88308a0ae24f28100bf57b75022c6d471a39f6a8`
- Dataset SHA-256: `d13ee928637d0f9b6211641dce8acf6f3faf5950ccbbe970c9e54630089dc2b9`
- Original preregistration SHA-256: `3a8f48d54989844c5a4c2faaeda5ed11a7753ac3c7597752c0ad0c2cfa66a198`

## Corrective deviations

- A selected-row equivalence check was corrected before development collection.
- Numerically unstable batch sizes 4 and 8 were rejected; confirmatory inference used batch 1.
- PDF timestamps were fixed after statistics to make plots byte-stable.
- A NumPy scalar serialization issue was corrected without changing analysis.
- An overstrict float32 causal identity assertion was corrected before calibration or held-out intervention.

The technical report records timing, rationale, and scientific impact for every deviation. Public artifact hashes are in `artifacts/manifests/public_manifest.json`.
