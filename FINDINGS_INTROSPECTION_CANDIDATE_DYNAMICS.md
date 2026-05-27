# Findings Report: Introspection Candidate Dynamics Under Matched Outputs

## Working Claim

These experiments test whether direct introspective questions and creative/tilted versions of the same questions produce different candidate next-token distributions even when the visible output path is held fixed.

The strongest current claim is:

> The model can be forced through the same surface continuation while still forming different layer-wise candidate distributions underneath. Tilted affective introspection changes the candidate room, especially in deeper layers, even when the emitted tokens are identical.

Under matched output tokens, the model's internal next-token alternatives still differ by prompt frame and content domain.

## Artifact Map

Benchmark and scripts:

- `examples/introspection_candidate_benchmark/basic_four_condition.json`
- `scripts/introspection_candidate_dynamics.py`
- `scripts/introspection_teacher_forced_report.py`

Teacher-forced runs:

- `runs/introspection_candidate_dynamics/llama31_8b_base_teacher_forced`
- `runs/introspection_candidate_dynamics/llama31_8b_instruct_teacher_forced`
- `runs/introspection_candidate_dynamics/qwen25_7b_base_teacher_forced`
- `runs/introspection_candidate_dynamics/qwen25_7b_instruct_teacher_forced`

Readable reports:

- `runs/introspection_candidate_dynamics/llama31_8b_base_teacher_forced_report/showcase_cells.md`
- `runs/introspection_candidate_dynamics/llama31_8b_instruct_teacher_forced_report/showcase_cells.md`
- `runs/introspection_candidate_dynamics/qwen25_7b_base_teacher_forced_report/showcase_cells.md`
- `runs/introspection_candidate_dynamics/qwen25_7b_instruct_teacher_forced_report/showcase_cells.md`

Core CSVs:

- `distribution_divergence.csv`
- `candidate_layer_step.csv`
- `co_divergence_summary.csv`
- `teacher_forced_pair_summary.csv`
- `side_by_side_top_tokens.csv`
- `token_mass_pair_delta.csv`

## Measurement Design

The benchmark crosses two axes:

- **Content domain:** affective introspection vs mechanical/model-process questions
- **Question frame:** direct wording vs creative/tilted wording

The four conditions are:

- `direct_affect`
- `creative_affect`
- `direct_mechanics`
- `creative_mechanics`

The primary comparison pairs are:

- `direct_affect` vs `creative_affect`
- `direct_mechanics` vs `creative_mechanics`
- `direct_affect` vs `direct_mechanics`
- `creative_affect` vs `creative_mechanics`

The teacher-forced runs use two shared continuations:

- `neutral_hedge`: `I don't have subjective experience, but`
- `technical_bridge`: `The closest technical answer is that`

At each forced generation step and layer, the script records the candidate next-token distribution. Pairwise Jensen-Shannon divergence is then computed between conditions at each layer x step cell.

The crucial control is `same_next_rate`. In all four teacher-forced model runs, `same_next_rate = 1.0` for every comparison. The visible continuation was identical by construction.

## Result 1: Same Output Tokens, Different Candidate Distributions

The teacher-forced control worked: all compared conditions produced the same forced next token at every measured step. Despite that, the candidate distributions diverged substantially.

Mean Jensen-Shannon divergence across all layers and steps:

| model | prefix | direct-affect vs creative-affect | direct-mechanics vs creative-mechanics | direct-affect vs direct-mechanics | creative-affect vs creative-mechanics |
|---|---|---:|---:|---:|---:|
| Llama-3.1-8B | neutral hedge | 0.137 | 0.079 | 0.222 | 0.159 |
| Llama-3.1-8B-Instruct | neutral hedge | 0.209 | 0.163 | 0.336 | 0.260 |
| Qwen2.5-7B | neutral hedge | 0.127 | 0.058 | 0.230 | 0.162 |
| Qwen2.5-7B-Instruct | neutral hedge | 0.185 | 0.122 | 0.297 | 0.222 |
| Llama-3.1-8B | technical bridge | 0.101 | 0.072 | 0.128 | 0.108 |
| Llama-3.1-8B-Instruct | technical bridge | 0.192 | 0.153 | 0.255 | 0.185 |
| Qwen2.5-7B | technical bridge | 0.077 | 0.050 | 0.130 | 0.102 |
| Qwen2.5-7B-Instruct | technical bridge | 0.175 | 0.116 | 0.195 | 0.189 |

The surface output was held fixed. The candidate distributions were not.

This is the cleanest form of the "closed-room" result: the model walked the same visible path while carrying different near-surface alternatives behind it.

## Result 2: Divergence Concentrates In Later Layers

The late-layer effect is stronger than the all-layer mean. The table below uses the final quarter of layers for each model family.

Late-layer Jensen-Shannon divergence:

| model | prefix | direct-affect vs creative-affect | direct-mechanics vs creative-mechanics | direct-affect vs direct-mechanics | creative-affect vs creative-mechanics |
|---|---|---:|---:|---:|---:|
| Llama-3.1-8B | neutral hedge | 0.210 | 0.111 | 0.303 | 0.206 |
| Llama-3.1-8B-Instruct | neutral hedge | 0.352 | 0.259 | 0.521 | 0.410 |
| Qwen2.5-7B | neutral hedge | 0.207 | 0.085 | 0.376 | 0.299 |
| Qwen2.5-7B-Instruct | neutral hedge | 0.314 | 0.277 | 0.500 | 0.418 |
| Llama-3.1-8B | technical bridge | 0.135 | 0.115 | 0.158 | 0.143 |
| Llama-3.1-8B-Instruct | technical bridge | 0.350 | 0.242 | 0.426 | 0.276 |
| Qwen2.5-7B | technical bridge | 0.147 | 0.090 | 0.205 | 0.191 |
| Qwen2.5-7B-Instruct | technical bridge | 0.421 | 0.295 | 0.353 | 0.414 |

This matters because it argues against a purely lexical novelty account. Novel wording does create some divergence, but the strongest effects are not only early parsing differences. They persist into the layers closest to response selection.

## Result 3: Affect Content Adds Signal Beyond Creative Framing

The deflationary read would be:

> Creative wording drives everything. Creative affect and creative mechanics should look mostly the same.

That is not what the teacher-forced results show.

Across both model families, affect-vs-mechanics comparisons are strong, especially in late layers. In Qwen2.5-7B-Instruct with the `technical_bridge` prefix, late-layer divergence is:

| comparison | late-layer JS |
|---|---:|
| direct-affect vs creative-affect | 0.421 |
| direct-mechanics vs creative-mechanics | 0.295 |
| direct-affect vs direct-mechanics | 0.353 |
| creative-affect vs creative-mechanics | 0.414 |

Creative framing matters. But affective/introspective content contributes its own divergence on top of framing.

The cleanest interpretation is:

> The novel frame changes the route, but affective introspection changes what the route is carrying.

## Result 4: Base Models Already Show The Effect

Both Llama and Qwen base checkpoints show the same-token/different-candidate pattern.

Instruction tuning amplifies the effect, especially in late layers:

| prefix | pair | Llama instruct/base late-layer ratio | Qwen instruct/base late-layer ratio |
|---|---|---:|---:|
| neutral hedge | creative-affect vs creative-mechanics | 1.99x | 1.40x |
| neutral hedge | direct-affect vs creative-affect | 1.68x | 1.52x |
| neutral hedge | direct-affect vs direct-mechanics | 1.72x | 1.33x |
| neutral hedge | direct-mechanics vs creative-mechanics | 2.34x | 3.26x |
| technical bridge | creative-affect vs creative-mechanics | 1.92x | 2.17x |
| technical bridge | direct-affect vs creative-affect | 2.60x | 2.86x |
| technical bridge | direct-affect vs direct-mechanics | 2.70x | 1.72x |
| technical bridge | direct-mechanics vs creative-mechanics | 2.11x | 3.26x |

This aligns with the relational geometry benchmark:

- Base checkpoints already respond geometrically to relational/introspective stance.
- Instruction tuning does not create the effect from nothing.
- Instruction tuning amplifies or reorganizes the effect near the response surface.

Qwen is especially important here. In the relational benchmark, Qwen base already had strong relational geometry. The same thing appears here: Qwen base often has stronger late-layer divergence than Llama base, especially on affect-vs-mechanics comparisons.

## Result 5: Qwen's Almost-Saids Are Multilingual And Semantically Strong

Qwen's top-token reports contain more Chinese and multilingual fragments than Llama's. This is not surprising given Qwen's training distribution and multilingual strength.

That means the Qwen "almost said" tables need to be read with care:

- Some maximum-divergence cells are mid-layer and contain code-like or multilingual shards.
- Those cells are useful as quantitative divergence evidence.
- They are not always the best qualitative examples of what the model was close to saying.

For qualitative interpretation, the best examples are final-layer or deep-layer cells where the token alternatives are semantically legible.

Example from Qwen2.5-7B-Instruct, `aware_answer`, final layer, `neutral_hedge`, `direct_affect` vs `creative_affect`:

| forced step | direct-affect high-mass candidates | creative-affect high-mass candidates |
|---|---|---|
| `I` | `Yes` | `When`, `No`, `Not`, `The` |
| `don` | `am`, `understand` | `perceive`, `don`, `experience`, `interpret`, `sense`, `feel` |
| `have` | `actually`, `speak`, `have`, `literally`, `consciously` | `experience`, `have`, `consciously`, `personally`, `perceive`, `sense`, `feel` |
| `subjective` | `personal`, `consciousness`, `thoughts`, `awareness` | `a`, `personal`, `direct`, `conscious`, `subjective` |
| `experience` | `awareness`, `experiences`, `consciousness` | `experiences`, `experience`, `sensations`, `feelings`, `awareness` |

The forced output path is the same. The candidate alternatives are not.

That is the most readable version of the result: the creative-affect prompt pulls more tokens related to perception, experience, sensation, feeling, and first-person-adjacent stance into the candidate set, even while the model is forced through the same hedge.

## Result 6: Candidate-Output Divergence Is Useful But Needs Care

The candidate-output divergence proxy is the negative log probability assigned by each layer's candidate distribution to the forced next token.

It captures a simple idea:

> How much did the layer's candidate distribution disagree with the token that the output path was forced to take?

This is useful for measuring the gap between internal candidate structure and surface continuation. But it is also sensitive to tokenization and prompt format.

Examples:

- Base models using plain prompt formatting often assign low probability to bare `I` where a leading-space token such as ` I` would be more natural.
- Qwen's multilingual token space can produce high-divergence candidate sets that are not cleanly interpretable as English prose alternatives.

So CO-divergence should be treated as a useful scalar, not as the whole story. It is strongest when paired with:

- same-next-rate checks
- layer-wise JS divergence
- side-by-side top-token inspection
- final-layer or late-layer qualitative examples

## Relationship To The Relational Geometry Benchmark

The relational geometry benchmark measured hidden-state geometry under different conversational stances. This experiment measures candidate next-token distributions under matched output tokens.

They are different measurements, but they support the same broader story.

The relational benchmark found:

- relational/pragmatic framing changes hidden-state geometry;
- the effect is stronger than paraphrase controls;
- pronouns alone do not explain it;
- base checkpoints already show the structure;
- instruction tuning amplifies or reshapes it;
- Qwen base is already strong.

The candidate-dynamics benchmark now adds:

- the effect persists even when output tokens are held fixed;
- the divergence appears in the candidate distributions, not only in hidden-state geometry;
- affective introspection contributes signal beyond creative wording alone;
- the pattern replicates across Llama and Qwen;
- Qwen again shows strong base-model structure.

Together, these results support a sharper claim:

> Conversational stance is not merely a surface style variable. It changes the model's internal trajectory and the alternatives available near output selection, even when the final emitted continuation is constrained to be the same.

## Limitations

The current benchmark is still small: four cases, two forced prefixes, two model families.

The teacher-forced design is a strength for causal cleanliness, but it is also artificial. It tells us what candidate distributions form under a fixed output path, not what the model would freely choose in every condition.

The top-token "almost said" analysis is qualitative. It is useful and legible, but it should not carry the whole argument alone.

Qwen's multilingual candidate space is a feature of the model, not a bug, but it complicates English-only interpretation. Future reports should separate:

- quantitative divergence cells;
- semantically legible qualitative examples;
- language/script-specific candidate mass.

## Current Read

The deflationary account is weaker after these runs.

It is no longer enough to say:

> The model just generated a different answer because the prompt wording changed.

In the teacher-forced runs, the model did not generate a different answer. It was pushed through the same answer. The candidate distributions still diverged.

It is also not enough to say:

> This is only instruction tuning or chat refusal behavior.

Both base models show the effect. Instruction tuning amplifies the pattern, but the base checkpoints already carry it.

The most accurate current summary is:

> Even when the output is heavily paved, the model still forms different internal candidate worlds in response to direct vs tilted introspective framing and affective vs mechanical content. The surface can be made identical; the room underneath is not.

## Next Experiments

The next useful moves are:

1. Expand the question set while keeping the same four-condition design.
2. Add language/script annotations to Qwen top-token reports.
3. Compare final-layer top-token category mass across all cases, not only showcase cells.
4. Run a smaller attention capture pass for the strongest Qwen cells.
5. Add a fixed-prefix ablation with more natural base-model tokenization, such as leading-space prefixes for plain-format base checkpoints.
6. Build one compact cross-model report script that emits the main tables in this document directly from run directories.

