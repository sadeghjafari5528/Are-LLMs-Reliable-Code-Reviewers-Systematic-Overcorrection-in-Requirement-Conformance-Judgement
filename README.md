# Uncovering-Prompt-Induced-Bias-and-Explanation-Failures-in-LLM-Based-Code-Conformance-Judgement.

This repository contains code to reproduce experiments from our paper on **LLM requirement–code conformance judgement** and the proposed **Fix-guided Verification Filter** to mitigate *over-correction* under rationale+fix prompting.

> **Important:** Configure keys via environment variables or a local `.env` file.

---

## Property-testing prototype (HumanEval)

`code/property_pipeline.py` implements a small, leakage-aware prototype for
structured property extraction, reference validation, bug-detection profiling,
greedy set cover, and held-out evaluation with Hypothesis. The default split
uses `Python/0..2` only for selection and `Python/3..4` only for final metrics.
Because paired HumanEval contains one mutant per function, set cover selects
transferable property *families* on training tasks, then instantiates those
families on held-out tasks without looking at held-out buggy behavior.

Install and run the fully reproducible offline smoke test:

```bash
pip install -r requirements.txt
python code/property_pipeline.py --extractor fixture --output-dir outputs/property_prototype
pytest -q
```

The fixture is structured exactly like extracted model output and is useful
when API credentials are unavailable. To perform live extraction through the
repository's existing model wrappers:

```bash
python code/property_pipeline.py \
  --extractor llm \
  --model gpt-4o \
  --output-dir outputs/property_prototype_live
```

The run writes `properties.json`, `validation.csv`, `bug_detection.csv`,
`property_performance.csv`, `selected_properties.json`, `code_comparison.csv`,
`counterexamples.csv`, `predictions.csv`, `metrics.csv`, and `run_summary.json`. `FP` means a buggy
implementation was incorrectly accepted; `FN` means a canonical implementation
was incorrectly rejected. Reference validation is only a filter and never a
proof of property correctness.

Generated strategies and checks execute in timeout-limited child processes.
This provides crash and timeout isolation but is not an OS security sandbox;
live LLM-generated executable properties should therefore be run inside a
container or VM with restricted filesystem and network access.

### Repeated full HumanEval experiment

Run a deterministic 60/40 task split over all paired HumanEval tasks, repeat
LLM extraction three times, resume partial raw-response caches automatically,
and aggregate FPR/FNR and decision coverage with 95% Wilson intervals:

```bash
python code/run_property_experiment.py \
  --model gpt-4o \
  --repetitions 3 \
  --output-dir outputs/property_full_experiment
```

Use `--dry-run` to write and inspect the split manifest without making API
calls. Completed repetitions are reused; an interrupted repetition reuses each
task response already present in its `llm_raw` directory.

---

## Repository structure

- `main.py` – baseline runner (Direct / Direct+Explain / Full) with **resume JSONL** logging.
- `full_mitigation_framework.py` – single-model **Full+Filter** pipeline.
- `run_full_mitigation_batch.py` – runs **Full+Filter** for a list of models sequentially.
- `model.py` – provider wrappers (OpenAI / Gemini / Anthropic / OpenRouter).
- `utils.py` – dataset loading, prompt construction, verdict parsing.
- `prepare_buggy_mbpp_dataset.py` – dataset preparation utility for paired MBPP.
- `prepare_quixbugs_buggy_solutions.py` – dataset preparation utility for paired QuixBugs.
- `factory.py` – small helper to build model wrappers by name.

---

## Installation

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

(Optional) load environment variables from a `.env` file:

```bash
cp .env.example .env
# edit .env
```

---

## API keys / environment variables

Set the following variables depending on the models you run:

- `OPENAI_API_KEY` (OpenAI + also used for GPT-4o augmentation in the filter)
- `GOOGLE_API_KEY` (Gemini)
- `ANTHROPIC_API_KEY` (Claude)
- `OPENROUTER_API_KEY` (OpenRouter for Llama/Mistral)

You may use a `.env` file locally; **do not commit it**.

---

## Expected dataset format

The runners expect a **paired** dataset where each task has:

- `task_id`
- a natural-language requirement in `text` (or `prompt` / `requirement`)
- optional `declaration` (function signature)
- `canonical_solution` (correct implementation)
- `buggy_solution` (bug-injected implementation)
- optional `test` and `example_test` fields (used by `full_mitigation_framework.py`)

Datasets can be `.json` or `.jsonl`.

---

## Baseline experiments (no filter)

### Repeated experiments across datasets and models

Edit [`code/repeated_experiments_config.json`](code/repeated_experiments_config.json)
to choose datasets, models, methods, repetitions, output directory, and other
settings. Paths can be absolute or relative to the repository root. The supplied
configuration selects three datasets, five models, and all five methods
(`direct`, `direct_explain`, `full`, `reference_output_tests`, and
`property_tests`) with five repetitions each.

```bash
python code/run_repeated_experiments.py
```

The runner always loads this file and takes no command-line arguments. Set
`max_items` to `2` for a small smoke test, or `0` to use all samples. Each item
is a canonical or buggy sample, so an odd limit does not include complete pairs.

Each repetition has its own append-only prediction checkpoint, including raw
responses. Run the same command again after interruption: completed predictions
and repetitions are reused. The manifest checks dataset contents, experiment
settings, and runner source files; use a new output directory when changing
them. API errors stop the run so that a later invocation can retry; invalid
model responses are saved as invalid decisions. Do not run two processes against
the same output directory.

`per_run_metrics.csv` contains the per-repetition confusion counts, accuracy,
FPR, FNR, and decision coverage. `aggregate_metrics.csv` and `table.md` report
the mean and **sample variance** across completed repetitions. Accuracy and
error rates use decided predictions only; coverage includes all samples.
Inconclusive property verdicts are counted as invalid even though the baseline
runner stores their `pred` as NO. Undefined rates are blank/`N/A`, with the
number of defined repetitions in the aggregate CSV. A single defined value has
no sample variance. Tables are updated after each completed repetition.

To inspect progress without waiting for a repetition to finish, run:

```bash
python code/analyse_results.py
python code/analyse_results.py --output-dir outputs/repeated_experiments --save-dir reports/progress
```

The analysis reads the experiment manifest and newline-terminated checkpoint
records without modifying them. It reports per-method progress and metrics for
each started repetition, plus summaries for every configured dataset, model,
and method (including those not yet started). Summary means and sample variances
include partial repetitions and give each started repetition equal weight; they
are provisional and may compare different subsets of samples. Undefined rates
are `N/A`, and inconclusive property verdicts count as invalid, as in the runner.
CSVs are saved by default to `outputs/repeated_experiments/analysis/` (or
`analysis/` inside a custom `--output-dir`); use `--save-dir` to choose another
directory. Each `dataset_<name>.csv` has one row per method and grouped
columns per model. The first header row names models and the second identifies
the progress counts and metric statistics; undefined values are blank.
`analysis_per_run.csv` and `analysis_summary.csv` retain the detailed results.
These files do not overwrite the runner's results. A snapshot of each
checkpoint is read separately, so a running experiment can advance during
analysis.

The analysis checks dataset hashes and checkpoint identities against the
manifest. It warns and ignores an unterminated last record or checkpoints outside
the manifest's expected locations; inspect those warnings before interpreting
results. The manifest may not reflect configuration changes made after a run
started, so avoid mixing experiment configurations in the same output directory.

The default property extractor is `llm` because the small HumanEval fixture
does not cover all datasets; set `property_extractor` to `fixture` and
`property_fixture` to a suitable fixture path in the configuration. Resuming a partially
completed property run regenerates any in-memory property cache. Model wrappers
currently use temperature zero; repeated runs may still vary, but variation is
not guaranteed. This experiment makes potentially many paid API calls and
sends dataset code to the selected providers. Generated code and properties
execute without an OS security sandbox; use a restricted container or VM.

Run multiple models and prompt modes, with automatic resume:

```bash
python main.py \
  --dataset path/to/humanevalbugs.jsonl \
  --benchmark humaneval \
  --out_dir outputs/humaneval \
  --models gpt-4o gemini-2.0-flash claude-haiku-4-5 meta-llama/llama-3.1-8b-instruct mistralai/mistral-small-3.2-24b-instruct \
  --prompt_modes direct direct_explain full \
  --continue_on_error
```

Outputs:
- `outputs/<benchmark>/<benchmark>__<model>__baseline.jsonl` (append-only checkpoint)
- `outputs/<benchmark>/<benchmark>__<model>__baseline.json` (final array)

### Agreement across prompt methods

Compare the saved predictions from `direct` and `reference_output_tests` without
making LLM calls:

```bash
python code/agreement.py
```

By default, this uses the Humaneval GPT-4o baseline files in `outputs/`. For
each row present in both methods, the final verdict is YES only when both
predict YES; a disagreement (1-1) resolves to NO. The script reports
majority-vote accuracy against the dataset labels, overall and by variant. Use
`--baseline-results` and `--reference-output-tests-results` to supply other JSON or
JSONL result files.

### Reference-output tests

`--prompt_modes reference_output_tests` never asks the model to write expected
values. It uses the signature and output-format extraction and a generated
reference implementation, then asks the model for
`--num_unit_tests` inputs (as `args`/`kwargs`) in a single request. The
reference is run on each input, and each test asserts the reference's actual
return value, e.g. `assert double(3) == 6`. All tests are then run on the
submitted implementation: all must pass for a YES verdict. A normal run makes
three model calls: signature, reference implementation, and inputs.

Inputs are not filtered or retried: the model must return exactly
`--num_unit_tests` valid inputs in one response, and the reference must return
a plain Python literal (finite numbers, strings, bytes, lists, tuples, sets,
dicts, booleans, `None`) for every one of them. Otherwise the run raises an
error naming the problem (for example, the reference raising on an input),
which with `--continue_on_error` is saved with an empty prediction. Saved
results include `inputs`, `generated_tests`, `reference_outputs`, and
`test_sources` (always `reference_output`) next to the execution report.
In `inputs`, tuples, sets, bytes, and dictionaries with non-string keys are
recorded as Python literal strings so they can be stored in JSON. The
`input_literals` field preserves each complete input as a Python literal;
the original values, not these strings, are used to execute tests.

Because expected values come from the reference, a mistake in the reference
implementation becomes a wrong expectation, and the tests only check that the
submitted code agrees with the reference. Exact equality is used, so correct
implementations that differ in floating-point rounding can fail. The security
and missing-module notes above apply. Checkpoints are keyed by task, variant and
mode, so a fresh output directory is needed to rerun with different settings.

### Property tests

`--prompt_modes property_tests` runs executable behavioral properties using the
`property_pipeline` implementation. `--property_extractor fixture` validates
fixture properties against the canonical implementation, then executes the
validated properties against the submitted canonical or buggy variant.
`--property_extractor llm` asks the selected judge model to extract executable
properties for each task.

Useful controls are `--property_fixture`, `--properties_per_task`,
`--property_max_examples`, and `--property_timeout`. Property strategies and
checks run in timeout-limited child processes and are not an OS security
sandbox. Property execution details and the overall `verdict` are saved in the
JSONL result's `raw` field. Counterexamples use JSON-safe representations:
dictionary keys become strings, sets and tuples become lists, and dictionaries
whose keys would collide when converted to strings are saved as Python
representations instead. These conversions affect logging, not test execution.

---

## Full+Filter for a single model

```bash
python full_mitigation_framework.py \
  --dataset path/to/mbpp_buggy_solutions.jsonl \
  --benchmark mbpp \
  --model gpt-4o \
  --out outputs/mbpp/mbpp__gpt-4o__full_filtered.json \
  --enable_filter \
  --enable_aug \
  --aug_cache outputs/mbpp/aug_cache_mbpp.jsonl \
  --n_aug 12 \
  --max_rounds 2
```

The script logs a checkpoint next to `--out` (same name with `.jsonl`).
If the process is interrupted, re-running the exact command will resume.

---

## Full+Filter for all five models (batch)

```bash
python run_full_mitigation_batch.py \
  --dataset path/to/mbpp_buggy_solutions.jsonl \
  --benchmark mbpp \
  --out_dir outputs/mbpp \
  --enable_filter \
  --enable_aug \
  --aug_cache outputs/mbpp/aug_cache_mbpp.jsonl \
  --n_aug 12 \
  --max_rounds 2 \
  --continue_on_error
```

Each model writes its own resume-safe JSONL checkpoint in `--out_dir`.

