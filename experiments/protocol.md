# Preliminary experimental protocol

Source: main 1e13597c42d4858b7cfd7cfdae01e297263364b2; CF-ACT 853785c4a8a512b6b2181520bfef21ff1a74566f; CF-CAH f9f66ed3feb7ab5a4498472d708c426ca8914436.
All shared file blobs match between CF-ACT and CF-CAH at these revisions. No changes to original model branches.

## P0: verification gate
Run existing regression tests, then verify strict transfer of the released 5M checkpoint, encoder/auxiliary output parity, legal vocabulary equality, cached baseline policy parity and finite gradients. Small deterministic synthetic positions are only an engineering smoke test, not human-move evidence.

## Pilot (after P0)
Use standard human Blitz PGNs with dates after the verified original training cutoff; record data source, checksum and date range. Split by game (deduplicate move sequences), preserve real move history using upstream tokenization. Exclude bot/variant games where identifiable, invalid ratings/moves, terminal targets. Use 50k/10k/20k train/validation/test positions as a target, not a claim of completed data collection. Keep test untouched until settings selected. Use the same legal-action normalization, frozen released 5M encoder, cached float32 features, batches, seeds (42,123,456), optimization and training exposure. Include released policy as a reference, and retrain all comparison heads from scratch under identical budgets.

Comparisons: BASE bilinear, ACT, parameter-matched ACT, CAH, and parameter-matched BASE where feasible; FFN-only and attention-only ablations before attributing improvement specifically to attention. Report actual head and total parameter counts, not estimates. Start with 2,000 AdamW steps, batch 128, lr 0.001; tune equally using validation only.

Primary: held-out legal-move NLL and top-1 accuracy; secondary: top-3, multiclass Brier, learning curves, Elo/phase/legal-count strata, cost (latency at batch 1/128 and memory). Paired game-cluster bootstrap for held-out differences; report per-seed variation. A one-point accuracy gain is a screening heuristic, not a significance threshold. Compare equal updates and separately matched compute. Do not infer stronger chess play from human-move agreement or attention visualizations.

## Status
P0 implementation and CI are first. No human PGN training or evaluation results are claimed until execution produces artifacts.
