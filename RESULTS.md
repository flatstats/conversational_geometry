# Technical Result Note

This note summarizes the current punctuation-trajectory result in a form that is easier to share for early peer feedback.

## Question

If a paired conversation differs only by a late-turn punctuation substitution, does the model merely produce different surface text, or does the perturbation produce a measurable internal trajectory shift?

The motivating manipulation is usually a question mark versus an ellipsis in otherwise matched conversations.

## Current Evidence

Across 21 saved paired temporal runs from `punctuation_benchmark` and `delayed_retrieval_benchmark`:

- Pre-manipulation turns show zero attention and geometry difference.
- The manipulated turn shows nonzero punctuation-attention deltas and hidden-state geometry divergence.
- The following turn preserves attention shifts and often shows larger L16/L31 entropy redistribution.

Combined averages:

```text
turn index 10: mean abs punctuation delta = 0.00815
turn index 10: mean geometry L2 distance  = 10.10
turn index 10: L16/L31 mean abs entropy   = 0.0526

turn index 11: mean abs punctuation delta = 0.00806
turn index 11: mean geometry L2 distance  = 5.68
turn index 11: L16/L31 mean abs entropy   = 0.0815
```

The main figure is:

```text
runs/combined_benchmark_temporal_bridge/combined_temporal_profile_all21.png
```

## Same-Output Case

The `introspection_check` run is useful because the assistant output at turn index 10 is exactly identical across conditions, but attention and geometry deltas still spike at that turn. The visible text divergence appears at turn index 11.

This does not prove a causal mechanism by itself. It does make a narrow point harder to dismiss: the measured internal effect is not always a trivial artifact of different generated text at the manipulated turn.

Exact-output reports:

```text
runs/combined_benchmark_temporal_bridge/exact_output_match_summary.csv
runs/combined_benchmark_temporal_bridge/exact_output_match_by_turn.csv
```

## Interpretation

The cautious interpretation is:

> A minimal punctuation substitution can induce a latent conversation-state divergence, visible as attention redistribution and hidden-state geometry movement, sometimes before the divergence appears in surface text.

The connection to prior mechanistic work should be framed as an analogy and hypothesis:

- The Anthropic linebreak paper gives a concrete example of structural markers being routed through attention and residual geometry. The current result may be a discourse-level analogue, but QK/OV manifold twisting has not been shown here.
- Macar et al. identify distributed MLP evidence carriers and sparse gates for reporting latent anomaly evidence. The current L16/L31 attention families are better described as candidate upstream structural-routing signals, not as the final detection circuit.

## Limitations

- Most temporal probes are re-encode probes, not token-by-token `first_k` generation probes.
- The L16/L31 entropy result is correlational.
- No head ablation or activation patching has been run yet.
- No QK/OV analysis has established a manifold twist analogous to the linebreak mechanism.
- The exact same-output case is a single case, not population-level proof.

## Next Experiments

1. Run targeted `first_k` probes on `introspection_check` turn index 10 with layers 16 and 31.
2. Compare same-output and immediate-divergence cases at the first few generation checkpoints.
3. Ablate or patch the strongest recurring L16/L31 candidate heads.
4. Analyze candidate heads' QK/OV behavior around structural markers.
5. Expand punctuation classes: period, question mark, ellipsis, exclamation mark, newline, semicolon.
