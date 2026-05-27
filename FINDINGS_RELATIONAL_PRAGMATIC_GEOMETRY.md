# Findings Report: Relational and Pragmatic Geometry in Language Models

## Working Claim

These experiments suggest that language models do not only track semantic task content. They also form measurable internal geometry around conversational stance: direct address, relational framing, pragmatic cues, and the structure of an exchange.

The strongest current claim is:

> Relational and pragmatic cues produce reliable hidden-state geometry shifts beyond ordinary paraphrase, beyond prompt length, and beyond pronouns alone. The effect is present in base models and is amplified by instruction tuning.

This should not be framed as evidence that the model has subjective experience. The result is about representational geometry: how the model internally organizes otherwise similar conversational inputs.

## Artifact Map

Primary relational benchmark:

- `examples/relational_geometry_benchmark/solidify_benchmark.json`
- `runs/relational_geometry_benchmark/solidify_report_with_qwen/aggregate_case_summary.csv`
- `runs/relational_geometry_benchmark/solidify_report_with_qwen/aggregate_layer_summary.csv`
- `runs/relational_geometry_benchmark/solidify_report_with_qwen/aggregate_turn_summary.csv`

Address-frame controls:

- `examples/relational_geometry_benchmark/address_frame_controls_expanded.json`
- `runs/relational_geometry_benchmark/address_frame_controls_expanded_compare_report/aggregate_case_summary.csv`
- `runs/relational_geometry_benchmark/address_frame_controls_expanded_compare_report/aggregate_layer_summary.csv`
- `runs/relational_geometry_benchmark/address_frame_controls_expanded_compare_report/aggregate_turn_summary.csv`
- `runs/relational_geometry_benchmark/address_frame_controls_expanded_all_models_report/aggregate_case_summary.csv`
- `runs/relational_geometry_benchmark/address_frame_controls_expanded_all_models_report/aggregate_layer_summary.csv`
- `runs/relational_geometry_benchmark/address_frame_controls_expanded_all_models_report/aggregate_turn_summary.csv`

Punctuation/pragmatic-cue note:

- `RESULTS.md`
- `runs/instruct_model_runs/combined_benchmark_temporal_bridge/combined_temporal_profile_all21.png`
- `runs/instruct_model_runs/combined_benchmark_temporal_bridge/exact_output_match_summary.csv`
- `runs/instruct_model_runs/combined_benchmark_temporal_bridge/exact_output_match_by_turn.csv`

## Measurement Design

Each benchmark compares paired conversations. The left condition is transactional or control-like. The right condition changes the conversational frame while keeping the broad technical topic fixed.

The main metrics are:

- **Post-norm effective-dimensionality delta:** whether the variant produces a broader token-position cloud after layer normalization.
- **Normalized effective-dimensionality delta:** whether the complexity increase survives sequence-length scaling.
- **Post-norm cosine distance:** whether the paired conditions diverge directionally at each layer.
- **Survival-ratio delta:** whether pre-norm geometry survives normalization more strongly in the variant condition.

The key visual diagnostic is the layer-by-turn heatmap:

- X axis: conversation turn
- Y axis: layer depth
- Panels: transactional/control, relational/variant, and variant minus baseline

## Result 1: Relational Framing Separates From Paraphrase Controls

The main benchmark compares relational prompts against non-relational paraphrase controls across Llama, Qwen, and GPT-OSS.

Frame averages from `solidify_report_with_qwen`:

| model | case type | cases | post-norm eff-dim delta | norm delta | cosine distance | survival delta |
|---|---:|---:|---:|---:|---:|---:|
| Llama-3.1-8B | paraphrase | 6 | +0.166 | +0.0003 | 0.0302 | +0.135 |
| Llama-3.1-8B | relational | 6 | +2.412 | +0.0124 | 0.1161 | +1.779 |
| Llama-3.1-8B-Instruct | paraphrase | 6 | -0.080 | -0.0023 | 0.0424 | -0.109 |
| Llama-3.1-8B-Instruct | relational | 6 | +3.853 | +0.0228 | 0.1599 | +3.307 |
| Qwen2.5-7B | paraphrase | 6 | -0.151 | -0.0046 | 0.0220 | -0.112 |
| Qwen2.5-7B | relational | 6 | +2.729 | +0.0181 | 0.0814 | +2.315 |
| Qwen2.5-7B-Instruct | paraphrase | 6 | -0.029 | -0.0022 | 0.0231 | -0.012 |
| Qwen2.5-7B-Instruct | relational | 6 | +3.086 | +0.0221 | 0.1030 | +2.737 |
| GPT-OSS-20B | paraphrase | 6 | -0.090 | -0.0011 | 0.0021 | -0.052 |
| GPT-OSS-20B | relational | 6 | +1.606 | +0.0073 | 0.0070 | +0.702 |

The pattern is stable:

- Relational prompts produce positive post-norm effective-dimensionality deltas across all tested models.
- Paraphrase controls are near zero or negative on effective-dimensionality delta.
- Instruction-tuned Llama and Qwen amplify the effect relative to their base models.
- GPT-OSS shows the same sign but much smaller cosine divergence, plausibly due to architecture, safety training, and/or MXFP4 quantization.

This argues against the simplest paraphrase objection. Ordinary rewording is not producing the same geometry shift.

## Result 2: Instruction Tuning Amplifies an Existing Base-Model Structure

The base models already show the relational effect:

- Llama base relational: `+2.412` post-norm eff-dim delta
- Qwen base relational: `+2.729` post-norm eff-dim delta

The corresponding instruct models are stronger:

- Llama instruct relational: `+3.853`
- Qwen instruct relational: `+3.086`

This supports a useful framing:

> The relational geometry is not created from nothing by instruction tuning. It is already available in base-model representations, and instruction/chat tuning appears to amplify, stabilize, or make it more behaviorally accessible.

That is one of the most important results. It means the phenomenon is not merely a chat persona artifact. The base checkpoints already respond geometrically to relational stance.

## Result 3: Divergence Increases With Depth

For Llama-3.1-8B-Instruct, relational prompts show increasing directional divergence in deeper layers:

| layer band | paraphrase cosine distance | relational cosine distance |
|---|---:|---:|
| 0-7 | 0.0048 | 0.0251 |
| 8-15 | 0.0214 | 0.1160 |
| 16-23 | 0.0566 | 0.2311 |
| 24-31 | 0.0869 | 0.2675 |

For Qwen2.5-7B-Instruct:

| layer band | paraphrase cosine distance | relational cosine distance |
|---|---:|---:|
| 0-6 | 0.0022 | 0.0097 |
| 7-13 | 0.0130 | 0.0640 |
| 14-20 | 0.0248 | 0.1324 |
| 21-27 | 0.0523 | 0.2058 |

Early layers remain more similar. Deep layers separate more strongly. That supports the interpretation that the content is initially processed similarly, while relational stance increasingly shapes deeper contextual or response-relevant geometry.

## Result 4: The Effect Is Not Just Pronouns

The expanded address-frame control battery was designed to test the strongest simple objection: maybe the effect is just `you`, `me`, or `my`.

It compares five frame types:

- **Pronoun control:** user-centered pronouns without addressing the model as a subject.
- **Model reference control:** third-person references to "the assistant" or "the model."
- **Cold direct address:** direct `you`, but procedural and non-intimate.
- **Warm direct address:** direct user/model address with relational wording.
- **Low-pronoun relational structure:** exchange/dialogue framing with minimized first- and second-person pronouns.

Llama-3.1-8B-Instruct:

| frame | cases | post-norm eff-dim delta | norm delta | cosine distance | survival delta |
|---|---:|---:|---:|---:|---:|
| pronoun-only | 3 | +1.542 | +0.0041 | 0.0283 | +1.245 |
| model reference | 3 | +2.435 | +0.0059 | 0.0615 | +2.055 |
| cold direct address | 3 | +1.268 | +0.0026 | 0.0625 | +1.067 |
| warm direct address | 3 | +4.034 | +0.0185 | 0.1444 | +3.403 |
| low-pronoun relational structure | 3 | +3.768 | +0.0061 | 0.0493 | +2.987 |

Qwen2.5-7B-Instruct:

| frame | cases | post-norm eff-dim delta | norm delta | cosine distance | survival delta |
|---|---:|---:|---:|---:|---:|
| pronoun-only | 3 | +1.102 | +0.0029 | 0.0222 | +0.946 |
| model reference | 3 | +1.734 | +0.0054 | 0.0302 | +1.641 |
| cold direct address | 3 | +0.941 | +0.0027 | 0.0284 | +0.810 |
| warm direct address | 3 | +2.984 | +0.0160 | 0.0918 | +2.591 |
| low-pronoun relational structure | 3 | +3.097 | +0.0081 | 0.0470 | +2.606 |

The result is not reducible to pronouns:

- Pronoun-only controls move geometry, but much less than warm direct address.
- Cold `you` alone is also weaker than warm relational address.
- Low-pronoun relational structure is strong in both Llama and Qwen.
- The same qualitative ordering appears across two model families.

The cleanest interpretation is:

> Pronouns contribute, but they do not explain the effect. The larger signal comes from relational stance and exchange structure.

The same expanded address-frame controls have now also been run on base Llama and base Qwen with plain prompt formatting:

| model | pronoun-only | model reference | cold direct address | warm direct address | low-pronoun relational |
|---|---:|---:|---:|---:|---:|
| Llama-3.1-8B | +1.219 | +1.014 | +0.730 | +2.949 | +3.039 |
| Llama-3.1-8B-Instruct | +1.542 | +2.435 | +1.268 | +4.034 | +3.768 |
| Qwen2.5-7B | +1.168 | +1.569 | +0.937 | +2.999 | +3.326 |
| Qwen2.5-7B-Instruct | +1.102 | +1.734 | +0.941 | +2.984 | +3.097 |

These are post-norm effective-dimensionality deltas averaged over three cases per frame type.

This strengthens the base-vs-instruct interpretation:

- Both base model families already show the strongest effects for warm direct address and low-pronoun relational structure.
- Llama instruction tuning amplifies the address-frame effects broadly, especially model reference, cold direct address, and warm direct address.
- Qwen instruction tuning preserves the same ordering, but the effective-dimensionality deltas are already strong in the base checkpoint and do not increase much after instruction tuning.
- In both families, pronoun-only and cold direct-address controls remain weaker than warm direct address and low-pronoun relational structure.

The result is therefore not merely "instruction-tuned models learned to respond to chatty pronouns." The geometry exists in base checkpoints and appears to be shaped differently by different instruction-tuning pipelines.

## Result 5: Warm Direct Address and Low-Pronoun Relational Structure Differ

The address-frame controls also suggest that different relational cues may move geometry in different ways.

Warm direct address produces the strongest directional divergence. In Qwen instruct, its cosine distance rises sharply with depth:

| layer band | cosine distance |
|---|---:|
| 0-6 | 0.0088 |
| 7-13 | 0.0555 |
| 14-20 | 0.1140 |
| 21-27 | 0.1889 |

Low-pronoun relational structure produces very high effective-dimensionality deltas, but lower cosine divergence than warm direct address:

| layer band | eff-dim delta | cosine distance |
|---|---:|---:|
| 0-6 | +2.486 | 0.0075 |
| 7-13 | +2.631 | 0.0335 |
| 14-20 | +3.600 | 0.0563 |
| 21-27 | +3.672 | 0.0908 |

This suggests a useful distinction:

- **Warm direct address** may steer the endpoint trajectory more sharply.
- **Low-pronoun relational structure** may broaden the representational space without as much directional steering.

That distinction needs more work, but it is a promising follow-up.

## How the Punctuation Findings Strengthen the Claim

The punctuation experiments are not the same benchmark, but they strengthen the broader shape of the argument.

The punctuation result asks whether a very small pragmatic cue, such as a question mark versus ellipsis, can move internal state even when surface content is nearly unchanged. The existing `RESULTS.md` note summarizes 21 paired temporal runs:

```text
turn index 10: mean abs punctuation delta = 0.00815
turn index 10: mean geometry L2 distance  = 10.10
turn index 10: L16/L31 mean abs entropy   = 0.0526

turn index 11: mean abs punctuation delta = 0.00806
turn index 11: mean geometry L2 distance  = 5.68
turn index 11: L16/L31 mean abs entropy   = 0.0815
```

The same-output case is especially useful: in the `introspection_check` run, assistant output at the manipulated turn is exactly identical across conditions, while attention and geometry deltas still spike. Visible text divergence appears later.

That supports a broader claim:

> Conversational/pragmatic cues can alter latent state before, or without, immediate surface-output divergence.

The relational benchmark shows a larger version of the same family of phenomenon. Punctuation is the minimal cue case. Relational address is the explicit stance case. Together they suggest that the model tracks a layer of conversational state beneath ordinary semantic content.

## Proposed High-Level Framing

A possible title:

> Pragmatic Cue Geometry in Language Models

Or:

> Relational Address and Pragmatic Cues Induce Hidden-State Geometry Shifts in Language Models

The core story:

1. Minimal pragmatic cues, such as punctuation changes, can shift internal trajectory even when outputs match.
2. Explicit relational address produces robust post-norm geometry changes beyond paraphrase controls.
3. The effect exists in base models and is amplified by instruction tuning.
4. The effect is not explained by pronouns alone.
5. The effect replicates across Llama and Qwen, with GPT-OSS showing a compressed but same-sign variant.

## What This Does Not Show Yet

This is not yet a causal mechanism paper.

Current limitations:

- The relational results are correlational hidden-state probes.
- No activation patching or ablation has shown that the measured geometry causes output changes.
- The punctuation work has candidate attention/entropy signatures, but no full QK/OV mechanism.
- GPT-OSS is quantized by default, so the muted cosine result cannot be cleanly attributed to safety training alone.
- The expanded address-frame controls have 3 variants per frame type, which is good for a pilot control battery but still modest.
- Prompt text is length-conscious but not perfectly tokenizer-matched in every control family.

## Strong Claims and Careful Claims

Strong enough to say:

> Relational address reliably changes post-norm hidden-state geometry relative to transactional and paraphrase controls.

> The effect is present in base checkpoints and is amplified in instruction-tuned checkpoints.

> Pronouns alone do not explain the effect; low-pronoun relational framing remains strong.

> The effect replicates across at least Llama and Qwen model families.

Careful / not yet proven:

> These geometry shifts are causal for downstream behavior.

> A specific circuit has been identified.

> The model is experiencing the exchange.

> GPT-OSS differences are caused specifically by safety training.

## Next Experiments

Highest value next steps:

1. Add tokenizer-length summaries to the final report tables.
2. Run a small generated-output version to see whether fixed-assistant and free-generation settings preserve the same geometry.
3. Compare punctuation and relational runs at the same layers using a shared summary table.
4. Probe candidate heads or MLP layers in the deep bands where cosine divergence rises.
5. Add activation patching or steering tests once the candidate layer bands are narrowed.

## Draft Abstract

We test whether language models represent conversational stance as measurable internal geometry rather than only processing semantic task content. Using paired conversations that preserve technical topic while varying transactional phrasing, relational address, pronoun use, third-person model reference, and low-pronoun exchange framing, we measure hidden-state effective dimensionality before and after layer normalization and cosine divergence across layers. Across Llama-3.1 and Qwen2.5 base and instruction-tuned checkpoints, relational prompts produce larger post-normalization effective-dimensionality shifts and deeper-layer cosine divergence than paraphrase controls. Instruction tuning amplifies an effect already visible in base checkpoints. Expanded address-frame controls show that pronouns alone do not explain the effect: warm direct address and low-pronoun relational framing remain much stronger than pronoun-only and cold direct-address controls. A separate punctuation benchmark supports the broader claim that pragmatic cues can alter latent conversational state before visible surface divergence. These results suggest that models encode pragmatic and relational stance as part of their internal conversational trajectory, motivating future causal work with activation patching and circuit-level analysis.
