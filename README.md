
# Evidence-gated qualification of quantum methods for safety-critical engineering

This repository contains the analysis code and reproducibility workflows associated with the manuscript “Evidence-gated qualification of quantum methods for safety-critical engineering”.

The study evaluates when safety-critical engineering tasks have sufficient scientific, computational and operational evidence to justify progression toward quantum experiments.

## Reproducibility resources

Code: https://github.com/Xzr-CUMTB/evidence-gated-quantum-readiness

Data: [NEW HARVARD DATAVERSE DOI AFTER CREATION]

## Scientific overview

The framework uses seven sequential evidence gates:

- G0 — Scientific identifiability
- G1 — Problem non-degeneracy
- G2 — Classical challenge
- G3 — Quantum representation compactness
- G4 — Resource feasibility
- G5 — Actionable utility
- G6 — Independent confirmation

Quantum Readiness Depth (QRD) records the deepest consecutively passed gate. The four gate states are `PASS`, `FAIL`, `NOT_REACHED` and `NOT_ESTIMABLE`.

The published evaluation covers six battery-development tasks and three frozen prospective applications: XJTU-SY bearing degradation, RTS-GMLC corrective-action readiness and a PGLib-OPF optimal-transmission-switching positive control.

## Fast verification

Download and extract the associated Dataverse archive, then run:

```bash
python scripts/reproduce_all.py --data-dir /path/to/evidence_gated_quantum_readiness_v1_0 --output-dir reproduced
```

This validates the frozen gate matrix, QRD values, external-domain summaries, PGLib audit claims, threshold stability and final figure exports. It does not retrain models.

## Full computational reproduction

The archive includes frozen protocol metadata and final analysis tables. Source-processing and simulator-based quantum methods can be rerun where their original public inputs and computational dependencies are available. Quantum optimization was not executed for tasks that did not pass the corresponding readiness gates.

## Repository layout

- `configs/` — frozen gate, external-validation and PGLib protocols
- `src/quantum_readiness/` — gate-state and QRD validation utilities
- `scripts/` — reviewer-facing reproduction entry points
- `tests/` — unit tests for gate semantics and archived outputs
- `docs/` — data access, provenance and task documentation
- `data/README.md` — link to the independent Dataverse archive

See `docs/REPRODUCIBILITY.md` for the recommended verification order.
