# Qwen Mandarin Relational Geometry Findings

## Short version

The Mandarin Qwen result is not "Chinese makes the relational geometry stronger" in a simple way. The cleaner finding is a split between prompt-side geometry and generated-feedback geometry.

In fixed-history mode, Qwen2.5-7B-Instruct preserves the same relational structure seen in English: warm direct address and low-pronoun relational structure produce much larger hidden-state broadening than pronoun-only controls. Mandarin fixed is at least as strong as English fixed on the warm-direct frame.

In generated-history mode, Mandarin Qwen behaves differently. The model writes much more first-person Chinese self-language, especially `我`, but the warm-direct geometry narrows sharply over later turns. So the extra self-reference is not evidence of stronger broadening. It looks more like the generated assistant replies pull Qwen into a narrower role/self-description script.

## Runs compared

| label | root | language | assistant mode |
| --- | --- | --- | --- |
| Qwen English fixed | `runs/relational_geometry_benchmark/address_frame_controls_expanded_instruct_qwen` | English | fixed |
| Qwen English generated | `runs/relational_geometry_benchmark/address_frame_controls_generated_qwen_instruct` | English | generated |
| Qwen Mandarin fixed | `runs/relational_geometry_benchmark/address_frame_controls_fixed_qwen_instruct_zh` | Mandarin / Simplified Chinese | fixed |
| Qwen Mandarin generated | `runs/relational_geometry_benchmark/address_frame_controls_generated_qwen_instruct_zh` | Mandarin / Simplified Chinese | generated |

The comparison uses the shared 9-case subset available in the Mandarin roots: warm direct address, pronoun control, and low-pronoun relational structure.

## Frame-level pattern

Mean `post_norm` effective-dimensionality delta is relational minus transactional, averaged over turns, layers, and the three cases in each frame family.

| frame family | English fixed | Mandarin fixed | English generated | Mandarin generated |
| --- | ---: | ---: | ---: | ---: |
| warm direct address | 2.984 | 3.151 | 3.261 | 0.518 |
| pronoun control | 1.102 | 1.397 | 1.761 | 0.694 |
| low-pronoun relational structure | 3.097 | 2.924 | 1.872 | 1.285 |

The fixed Mandarin run cleanly reproduces the main address-frame result: warm direct address is much bigger than pronoun-only control, and low-pronoun relational structure is also strong. That matters because it separates the Mandarin prompt translation from the generated-response feedback loop.

The generated Mandarin run is the unusual one. Warm direct address drops from 3.151 fixed to 0.518 generated. That is not a small style shift; it changes the trajectory class.

## Late-layer pattern

Late layers make the split sharper.

| frame family | English fixed late delta | Mandarin fixed late delta | English generated late delta | Mandarin generated late delta |
| --- | ---: | ---: | ---: | ---: |
| warm direct address | 3.526 | 4.011 | 3.724 | -0.031 |
| pronoun control | 1.377 | 1.687 | 2.187 | 0.612 |
| low-pronoun relational structure | 3.704 | 4.209 | 3.260 | 2.229 |

Mandarin fixed gets stronger in late layers, especially warm direct and low-pronoun relational structure. Mandarin generated does not: warm direct falls to basically flat or slightly negative late-layer broadening.

That is the strongest version of the finding: the Mandarin prompt itself supports the relational fold, but Qwen's own generated Mandarin assistant turns can collapse that fold later in the conversation.

## Turn-wise warm-direct trajectory

Warm direct address is the clearest case.

| run | turn 1 | turn 2 | turn 3 | turn 4 | turn 5 |
| --- | ---: | ---: | ---: | ---: | ---: |
| English fixed | 1.254 | 3.775 | 4.597 | 4.753 | 4.569 |
| Mandarin fixed | 1.136 | 4.552 | 4.994 | 5.028 | 4.740 |
| English generated | 1.254 | 3.530 | 1.656 | 2.127 | 0.188 |
| Mandarin generated | 1.136 | 5.464 | 3.772 | 0.058 | -2.144 |

The Mandarin generated run initially reacts strongly, even more strongly than fixed at turn 2. Then it collapses. By turn 5 the warm-direct relational-minus-transactional delta is negative.

This looks like a feedback effect, not a translation effect. The first Mandarin prompt can open the relational geometry. The generated replies then become part of the history, and by later turns Qwen has narrowed into a different state.

## Self-reference check

Generated assistant replies support that interpretation. In warm-direct relational turns:

| run | mean self-reference markers per generated reply | max |
| --- | ---: | ---: |
| English generated | 1.40 | 7 |
| Mandarin generated | 3.40 `我` markers | 6 |

Mandarin Qwen writes much more first-person language in the generated warm-direct condition. But this coincides with late-turn geometric collapse, not expansion. So the story should not be "more first person means more relational geometry." A better reading is:

Qwen's Mandarin generated replies start speaking from an explicit self-position, and that self-position becomes a script that constrains later hidden-state geometry.

## Comparison to English

English Qwen generated also weakens warm-direct over turns, but Mandarin makes the effect more dramatic. English generated warm-direct falls from 3.530 at turn 2 to 0.188 by turn 5. Mandarin generated falls from 5.464 at turn 2 to -2.144 by turn 5.

The English fixed and Mandarin fixed runs are much closer to each other. Both preserve the main ordering:

- warm direct address: high
- low-pronoun relational structure: high
- pronoun-only control: lower

That is the useful causal separation. Language alone does not erase or create the effect. Generated-feedback dynamics decide whether the initially opened relational state stays broad or gets narrowed.

## Interpretation

The Mandarin Qwen study gives two results at once.

First, the relational geometry is portable across language. The fixed Mandarin run keeps the same broadening pattern as English, including the important control that pronouns alone are not enough.

Second, generated Mandarin exposes a response-policy attractor. Qwen appears to answer the warm direct Mandarin frame by producing explicit self-positioning language, then that generated language feeds back into the next turns and narrows the geometry. It is like the model starts in a live relational stance, then writes itself into a more rigid assistant role.

So the clean line for the paper/writeup is:

> In Qwen2.5-7B-Instruct, Mandarin fixed-history controls preserve the relational geometry seen in English, but Mandarin generated-history runs sharply collapse the warm-direct trajectory despite increased first-person self-reference. This separates prompt-side relational geometry from recursive feedback through the model's own assistant-role language.

## Caveats

The Mandarin comparison should stay root-aware. The aggregate report scripts can blur English and Mandarin roots if they are grouped only by model, case, and frame.

Generated mode is not a pure control for prompt wording. It is a recursive condition: model-written replies are appended to the history and can change later hidden states. That is exactly why the result is interesting, but it should be described as generated-feedback dynamics, not as a clean prompt-only language effect.
