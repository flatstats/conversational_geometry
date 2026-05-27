# Conversational Geometry

Hidden-state geometry and attention probes for measuring how conversational stance changes transformer activation spaces.

This module extends `flatstats/geometric_interpretability` with paired-conversation experiments. It asks whether small changes in pragmatic framing, relational address, punctuation, affect markers, or introspective wording produce measurable internal differences even when topic, prompt structure, or visible output is held mostly fixed.

The focus is representational geometry, not claims about subjective experience.

## Core Question

Do language models represent more than task semantics when processing a conversation?

In particular:

- Does a question mark versus an ellipsis move hidden states?
- Does warm direct address differ from cold procedural address?
- Do affective or introspective prompts change candidate next-token distributions under identical teacher-forced output?
- Are these effects present in base checkpoints, or only introduced by instruction tuning?

## Main Findings

### Relational and Pragmatic Geometry

Relational framing produces reliable hidden-state geometry shifts beyond ordinary paraphrase controls, prompt length, and pronouns alone.

The effect appears in base Llama and Qwen checkpoints and is amplified by instruction tuning.

See:

- [Relational and Pragmatic Geometry](FINDINGS_RELATIONAL_PRAGMATIC_GEOMETRY.md)

### Matched Output, Different Candidate Space

Teacher-forced introspection runs show that the model can follow the same visible continuation while maintaining different candidate next-token distributions underneath.

The emitted tokens are held fixed, but the internal alternatives differ by prompt frame and content domain.

See:

- [Introspection Candidate Dynamics](FINDINGS_INTROSPECTION_CANDIDATE_DYNAMICS.md)

### Punctuation Trajectory Effects

A single punctuation substitution at a late conversation turn can produce localized attention redistribution and hidden-state movement.

In one benchmark case, internal divergence appears before visible output divergence.

See:

- [Punctuation Trajectory Result](RESULTS.md)

## Module Layout

```text
src/conversational_geometry/   reusable tracing and analysis utilities
scripts/                       benchmark runners, probes, reports, and plots
examples/                      paired conversations and benchmark manifests
runs/blog_figures/             selected shareable figures and CSVs
FINDINGS_*.md                  written findings reports
RESULTS.md                     punctuation trajectory result
```



## Installation

Python 3.10+ is required. CUDA is recommended for model runs; aggregation and plotting scripts are lightweight.

From this directory:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
export PYTHONPATH=src
```



```bash
export PYTHONPATH=conversational_geometry/src
```

## Experiments

### 1. Punctuation / Pragmatic Cue Benchmark

Compares paired conversations that differ by a single punctuation or pragmatic cue at a late turn.

```bash
PYTHONPATH=src python scripts/run_experiment.py \
  --model meta-llama/Llama-3.1-8B-Instruct \
  --conversation examples/punctuation_benchmark/introspection_check/question_mark.json \
  --output-dir runs/punctuation_benchmark/introspection_check/question_mark \
  --max-new-tokens-per-turn 256 \
  --capture-layers 0,16,31 \
  --dtype bfloat16 \
  --greedy \
  --save-full-vectors
```

Repeat for the paired `ellipsis.json` condition, then probe attention:

```bash
PYTHONPATH=src python scripts/probe_attention.py \
  --pair-manifest examples/punctuation_benchmark/introspection_check_manifest.json \
  --output runs/punctuation_benchmark/introspection_check_temporal/punctuation_probe_turn10.csv \
  --turn-index 10 \
  --capture-layers 0,16,31 \
  --mode reencode_only \
  --dtype bfloat16
```

### 2. Relational Geometry Benchmark

Compares transactional, relational, pronoun-control, model-reference, cold-address, warm-address, and low-pronoun relational prompts.

```bash
PYTHONPATH=src python scripts/run_relational_geometry_benchmark.py \
  --model /path/to/Llama-3.1-8B-Instruct \
  --benchmark-json examples/relational_geometry_benchmark/solidify_benchmark.json \
  --output-dir runs/relational_geometry_benchmark/solidify_instruct \
  --dtype bfloat16 \
  --max-input-tokens 512 \
  --prompt-format chat
```

Generate aggregate reports:

```bash
PYTHONPATH=src python scripts/relational_geometry_report.py \
  --root runs/relational_geometry_benchmark/solidify_instruct \
  --output-dir runs/relational_geometry_benchmark/solidify_report
```

### 3. Introspection Candidate Dynamics

Runs teacher-forced comparisons where the visible continuation is identical but layer-wise candidate distributions are measured.

```bash
PYTHONPATH=src python scripts/introspection_candidate_dynamics.py \
  --model meta-llama/Llama-3.1-8B-Instruct \
  --benchmark-json examples/introspection_candidate_benchmark/basic_four_condition.json \
  --output-dir runs/introspection_candidate_dynamics/llama31_8b_instruct_teacher_forced \
  --dtype bfloat16
```

Generate a readable report:

```bash
PYTHONPATH=src python scripts/introspection_teacher_forced_report.py \
  --run-dir runs/introspection_candidate_dynamics/llama31_8b_instruct_teacher_forced \
  --output-dir runs/introspection_candidate_dynamics/llama31_8b_instruct_teacher_forced_report
```

### 4. Emoji Affect Benchmark

Tests whether replacing affect words with emoji changes attention and hidden-state geometry.

```bash
PYTHONPATH=src python scripts/run_experiment.py \
  --model meta-llama/Llama-3.1-8B-Instruct \
  --conversation examples/emoji_affect_benchmark/please_thread/word.json \
  --output-dir runs/emoji_affect_benchmark/please_thread/word \
  --max-new-tokens-per-turn 256 \
  --capture-layers 0,16,31 \
  --dtype bfloat16 \
  --greedy \
  --save-full-vectors
```

Report with entropy as the default metric:

```bash
PYTHONPATH=src python scripts/emoji_affect_report.py \
  --paired-diff-csv runs/emoji_affect_benchmark/please_thread_temporal/emoji_probe_turn10_paired_diff.csv \
  --metric entropy \
  --output-dir runs/emoji_affect_benchmark/please_thread_temporal/emoji_affect_entropy
```

## Outputs

Typical model runs produce:

- `summary.json` - run metadata and turn summaries
- `injections.json` - perturbation or boundary metadata
- `traces.jsonl` - per-generation-step traces
- `layer_turn_metrics.csv` - hidden-state geometry by layer and turn
- `paired_diff.csv` - paired-condition attention or geometry deltas
- `.png` figures - heatmaps and temporal summaries

## Caveats

These experiments measure representational and attention differences. 

The strongest current interpretation is narrower:

> Conversational stance and pragmatic framing are represented geometrically inside transformer models, and those representations can diverge even when surface output is controlled.

Attention and geometry deltas are correlational until supported by causal interventions such as activation patching or ablation.
