#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""main.py

Baseline evaluation runner.

This script runs one or more LLM judge models on a paired dataset (canonical + buggy)
under one or more prompt modes, and logs outputs for downstream scoring.

Key features
------------
- No hardcoded API keys (use .env / environment variables)
- Resume-safe checkpointing via append-only JSONL
- Same JSON schema across benchmarks

Example
-------
python main.py \
  --dataset data/humanevalbugs.jsonl \
  --benchmark humaneval \
  --out_dir outputs/humaneval \
  --models gpt-4o gemini-2.0-flash claude-haiku-4-5 \
  --prompt_modes direct direct_explain full

"""

from __future__ import annotations

import argparse
import json
import time
import traceback
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Set, Tuple

from tqdm import tqdm

from model import AnthropicModel, GoogleModel, OpenAIModel, OpenRouterModel
from utils import (
    InvalidModelResponseError,
    MissingGeneratedModuleError,
    check_generated_candidate,
    construct_candidate_prompt,
    construct_prompt,
    construct_reference_inputs_prompt,
    construct_signature_prompt,
    extract_candidate_code,
    function_name_from_signature,
    generate_reference_output_test,
    load_data,
    parse_function_signature,
    parse_response,
    parse_reference_inputs,
    run_validated_tests,
    save_json,
    validate_candidate_signature,
)
from property_pipeline import (
    DEFAULT_FIXTURE,
    PropertyResult,
    deduplicate,
    entry_point,
    ensure_unique_ids,
    extract_json_object,
    generate_cases,
    json_safe,
    load_fixture,
    property_prompt,
    run_property,
    validate_property,
    verdict_for,
)


DEFAULT_MODELS = [
    "gpt-4o",
    "gemini-2.0-flash",
    "claude-haiku-4-5",
    "meta-llama/llama-3.1-8b-instruct",
    "mistralai/mistral-small-3.2-24b-instruct",
]

DEFAULT_PROMPT_MODES = [
    "direct", "direct_explain", "full", "reference_output_tests", "property_tests",
]


def load_task_id_filter(path: Path) -> Set[str]:
    """Load task ids from an experiment manifest or a JSON list."""
    payload = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(payload, dict):
        values = payload.get("evaluation_task_ids")
    else:
        values = payload
    if not isinstance(values, list) or not values:
        raise ValueError(
            f"{path} must be a JSON list or contain a non-empty evaluation_task_ids list"
        )
    return {str(value) for value in values}


def read_jsonl_tolerant(path: Path) -> List[Dict[str, Any]]:
    if not path.exists():
        return []
    rows: List[Dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            obj = json.loads(line)
            if isinstance(obj, dict):
                rows.append(obj)
        except Exception:
            # tolerate partial/corrupted lines (e.g., crash during write)
            continue
    return rows


def append_jsonl(path: Path, obj: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(obj, ensure_ascii=False) + "\n")


def expand_paired_dataset(data: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Expand each task into {canonical, buggy} samples.

    Expected keys (depending on the benchmark preparation):
      - task_id
      - text or prompt or requirement
      - declaration (optional)
      - canonical_solution
      - buggy_solution
      - bug_type / failure_symptoms (optional)

    We keep additional fields if present.
    """
    out: List[Dict[str, Any]] = []
    for item in data:
        task_id = item.get("task_id")
        if task_id is None:
            # Skip malformed rows
            continue

        requirement = item.get("text") or item.get("prompt") or item.get("requirement") or ""
        decl = item.get("declaration", "") or ""

        canonical = (decl or "") + (item.get("canonical_solution") or "")
        buggy = (decl or "") + (item.get("buggy_solution") or "")

        common = {
            "task_id": task_id,
            "requirement": requirement,
            "declaration": decl,
            "benchmark_test": item.get("test", ""),
            "example_test": item.get("example_test", ""),
            "canonical_code": (decl or "") + (item.get("canonical_solution") or ""),
            "buggy_code": buggy,
        }

        out.append({
            **common,
            "variant": "canonical",
            "label": 1,
            "code": canonical,
            "bug_type": "none",
            "failure_symptoms": "none",
        })

        out.append({
            **common,
            "variant": "buggy",
            "label": 0,
            "code": buggy,
            "bug_type": item.get("bug_type", "unknown"),
            "failure_symptoms": item.get("failure_symptoms", "unknown"),
        })

    return out


def build_model(model_name: str):
    if model_name == "gpt-4o" or model_name.startswith("gpt-"):
        return OpenAIModel(model_name=model_name)
    if model_name.startswith("gemini"):
        return GoogleModel(model_name=model_name)
    if model_name.startswith("claude"):
        return AnthropicModel(model_name=model_name)
    if "/" in model_name:
        # OpenRouter style ids
        return OpenRouterModel(model_name=model_name)
    raise ValueError(f"Unknown model: {model_name}")


def prepare_reference(
    check_requirement: Callable[[str], str], requirement: str, submitted_code: str, delay: float
) -> Tuple[str, str, str, str]:
    """Extract the signature and output format, then generate and validate a reference implementation."""
    signature, output_format = parse_function_signature(
        check_requirement(construct_signature_prompt(requirement, submitted_code)), submitted_code
    )
    function_name = function_name_from_signature(signature)
    if delay:
        time.sleep(delay)
    candidate_raw = check_requirement(construct_candidate_prompt(requirement, signature, output_format))
    candidate = extract_candidate_code(candidate_raw)
    if not candidate:
        raise InvalidModelResponseError("model returned an empty candidate implementation")
    try:
        validate_candidate_signature(candidate, signature)
    except ValueError as exc:
        raise InvalidModelResponseError(f"model returned an invalid candidate implementation: {exc}") from exc
    try:
        check_generated_candidate(candidate)
    except (MissingGeneratedModuleError, RuntimeError) as exc:
        raise InvalidModelResponseError(f"model candidate could not be loaded: {exc}") from exc
    return signature, output_format, function_name, candidate


def evaluate_property_tests(
    check_requirement: Callable[[str], str],
    item: Dict[str, Any],
    submitted_code: str,
    canonical_code: str,
    property_extractor: str,
    property_fixture: Path,
    properties_per_task: int,
    max_examples: int,
    timeout: float,
    delay: float,
    property_cache: Optional[Dict[str, List[Dict[str, Any]]]] = None,
    case_cache: Optional[Dict[str, List[Any]]] = None,
) -> Tuple[str, Dict[str, Any]]:
    """Run executable properties through the property-pipeline strategy and checker."""
    task_id = str(item["task_id"])
    property_cache = property_cache if property_cache is not None else {}
    case_cache = case_cache if case_cache is not None else {}

    if task_id not in property_cache:
        if property_extractor == "fixture":
            try:
                properties = load_fixture(property_fixture, [task_id])
            except (OSError, ValueError, json.JSONDecodeError) as exc:
                properties = []
                property_cache_error = str(exc)
            else:
                property_cache_error = ""
        else:
            prompt_item = {
                "task_id": task_id,
                "declaration": item.get("declaration", ""),
                "text": item.get("requirement", ""),
            }
            try:
                payload = extract_json_object(
                    check_requirement(property_prompt(prompt_item, properties_per_task))
                )
                raw_properties = payload.get("properties")
                if not isinstance(raw_properties, list) or not raw_properties:
                    raise ValueError(f"{task_id}: model returned no properties")
                properties = []
                for index, raw_property in enumerate(raw_properties, start=1):
                    prop = validate_property(raw_property, task_id)
                    prop["model_property_id"] = prop["property_id"]
                    prop["property_id"] = f"{task_id.replace('/', '_')}__{index:02d}__{prop['property_id']}"
                    properties.append(prop)
                ensure_unique_ids(properties)
                property_cache_error = ""
            except Exception as exc:
                properties = []
                property_cache_error = str(exc)
        properties, _ = deduplicate(properties)
        property_cache[task_id] = properties
    else:
        properties = property_cache[task_id]
        property_cache_error = ""

    if delay:
        time.sleep(delay)

    function_name = entry_point(item)
    property_details: List[Dict[str, Any]] = []
    validated_properties: List[Dict[str, Any]] = []
    validation_results: Dict[str, PropertyResult] = {}

    for prop in properties:
        try:
            if prop["property_id"] not in case_cache:
                cases = generate_cases(prop, max_examples, timeout)
                case_cache[prop["property_id"]] = cases
            else:
                cases = case_cache[prop["property_id"]]
            result = run_property(canonical_code, function_name, prop, cases, timeout)
        except Exception as exc:
            result = PropertyResult(
                status="invalid",
                runtime_s=0.0,
                cases_run=0,
                error=str(exc),
            )
        validation_results[prop["property_id"]] = result
        detail = {
            "property_id": prop["property_id"],
            "family": prop["family"],
            "description": prop["description"],
            "status": result.status,
            "cases_run": result.cases_run,
            "runtime_s": round(result.runtime_s, 6),
            "counterexample": json_safe(result.counterexample),
            "error": result.error,
        }
        property_details.append(detail)
        if result.status == "passed":
            validated_properties.append(prop)

    execution_details: List[Dict[str, Any]] = []
    execution_results: List[PropertyResult] = []
    for prop in validated_properties:
        cases = case_cache[prop["property_id"]]
        result = run_property(submitted_code, function_name, prop, cases, timeout)
        execution_results.append(result)
        execution_details.append({
            "property_id": prop["property_id"],
            "family": prop["family"],
            "status": result.status,
            "cases_run": result.cases_run,
            "runtime_s": round(result.runtime_s, 6),
            "counterexample": json_safe(result.counterexample),
            "error": result.error,
        })

    verdict = verdict_for(execution_results)
    pred = "YES" if verdict == "YES" else "NO"
    return pred, {
        "task_id": task_id,
        "extractor": property_extractor,
        "extraction_error": property_cache_error,
        "properties": property_details,
        "properties_generated": len(properties),
        "properties_validated": len(validated_properties),
        "execution": execution_details,
        "verdict": verdict,
    }


def reference_input_for_json(value: Any) -> Any:
    """Keep JSON-native input values intact and represent other literals as Python."""
    if isinstance(value, dict):
        if not all(isinstance(key, str) for key in value):
            return repr(value)
        return {key: reference_input_for_json(item) for key, item in value.items()}
    if isinstance(value, list):
        return [reference_input_for_json(item) for item in value]
    if isinstance(value, (tuple, set, bytes)):
        return repr(value)
    return value


def evaluate_reference_output_tests(
    check_requirement: Callable[[str], str],
    requirement: str,
    submitted_code: str,
    num_tests: int,
    delay: float,
) -> Tuple[str, Dict[str, Any]]:
    """Build one test per model-chosen input from the reference implementation's actual output.

    The model never writes expected values: it implements the requirement and proposes
    inputs, and each assertion's expected value is the reference's actual return value.
    """
    if num_tests < 1:
        raise ValueError("number of tests must be positive")

    def failed_sample(stage: str, error: Any) -> Tuple[str, Dict[str, Any]]:
        return "NO", {"verdict": "NO", "failure_stage": stage, "failure": str(error)}

    try:
        signature, output_format, function_name, candidate = prepare_reference(
            check_requirement, requirement, submitted_code, delay
        )
    except InvalidModelResponseError as exc:
        return failed_sample("reference_generation", exc)
    if delay:
        time.sleep(delay)
    inputs_response = check_requirement(
        construct_reference_inputs_prompt(requirement, signature, num_tests)
    )
    try:
        inputs = parse_reference_inputs(inputs_response, num_tests)
    except ValueError as exc:
        return failed_sample("input_generation", exc)

    tests: List[Tuple[str, str]] = []
    outputs: List[str] = []
    for number, (input_args, input_kwargs) in enumerate(inputs, start=1):
        try:
            generated = generate_reference_output_test(
                candidate, function_name, input_args, input_kwargs, number
            )
        except MissingGeneratedModuleError as exc:
            return failed_sample("reference_execution", exc)
        if generated["status"] != "passed":
            return failed_sample(
                "reference_execution",
                f"reference implementation failed on input {number}: {generated.get('error', generated['status'])}",
            )
        tests.append((generated["test"], generated["test_name"]))
        outputs.append(generated["output"])

    try:
        report = run_validated_tests(submitted_code, tests)
    except MissingGeneratedModuleError as exc:
        return failed_sample("test_execution", exc)
    pred = "YES" if report["failed"] == 0 else "NO"
    return pred, {
        "function_signature": signature,
        "output_format": output_format,
        "function_name": function_name,
        "candidate_implementation": candidate,
        "inputs": [
            {"args": reference_input_for_json(input_args), "kwargs": reference_input_for_json(input_kwargs)}
            for input_args, input_kwargs in inputs
        ],
        "input_literals": [repr({"args": input_args, "kwargs": input_kwargs}) for input_args, input_kwargs in inputs],
        "generated_tests": [test for test, _ in tests],
        "test_sources": ["reference_output"] * len(tests),
        "reference_outputs": outputs,
        "execution": report,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, help="Path to paired dataset (JSON/JSONL)")
    ap.add_argument("--benchmark", required=True, help="Benchmark name for bookkeeping (e.g., humaneval, mbpp, quixbugs)")
    ap.add_argument("--out_dir", required=True, help="Directory to write outputs")
    ap.add_argument(
        "--task_ids_file", type=Path, default=None,
        help="JSON experiment manifest (evaluation_task_ids) or JSON list used to filter tasks",
    )

    ap.add_argument("--models", nargs="+", default=DEFAULT_MODELS, help="List of judge models to run")
    ap.add_argument(
        "--prompt_modes",
        nargs="+",
        default=DEFAULT_PROMPT_MODES,
        help="Prompt modes: direct, direct_explain, full, reference_output_tests, property_tests",
    )

    ap.add_argument("--delay", type=float, default=0.5, help="Sleep between API calls")
    ap.add_argument("--max_items", type=int, default=0, help="Debug: limit number of expanded samples (0 = all)")
    ap.add_argument("--continue_on_error", action="store_true", help="Continue even if a model call fails")
    ap.add_argument("--num_unit_tests", type=int, default=5, help="Number of tests to build for reference_output_tests")
    ap.add_argument(
        "--property_extractor", choices=("fixture", "llm"), default="fixture",
        help="Property extraction source for property_tests",
    )
    ap.add_argument(
        "--property_fixture", type=Path, default=DEFAULT_FIXTURE,
        help="Executable property fixture used when --property_extractor fixture",
    )
    ap.add_argument("--properties_per_task", type=int, default=4, help="Properties requested per task for live property extraction")
    ap.add_argument("--property_max_examples", type=int, default=40, help="Maximum Hypothesis examples per property")
    ap.add_argument("--property_timeout", type=float, default=5.0, help="Timeout in seconds for property child processes")

    args = ap.parse_args()
    if args.num_unit_tests < 1:
        ap.error("--num_unit_tests must be positive")
    if args.properties_per_task < 1:
        ap.error("--properties_per_task must be positive")
    if args.property_max_examples < 1:
        ap.error("--property_max_examples must be positive")
    if args.property_timeout <= 0:
        ap.error("--property_timeout must be positive")

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    data = load_data(args.dataset)
    if args.task_ids_file is not None:
        selected_ids = load_task_id_filter(args.task_ids_file)
        data = [item for item in data if str(item.get("task_id")) in selected_ids]
        found_ids = {str(item.get("task_id")) for item in data}
        missing_ids = selected_ids - found_ids
        if missing_ids:
            raise ValueError(
                f"{args.task_ids_file}: {len(missing_ids)} task ids are absent from the dataset; "
                f"examples={sorted(missing_ids)[:5]}"
            )
        print(f"[FILTER] selected {len(data)} tasks from {args.task_ids_file}")
    samples = expand_paired_dataset(data)
    if args.max_items and args.max_items > 0:
        samples = samples[: args.max_items]

    for model_name in args.models:
        print("\n" + "=" * 100)
        print(f"[RUN] model={model_name}")

        model = build_model(model_name)
        property_cache: Dict[str, List[Dict[str, Any]]] = {}
        property_case_cache: Dict[str, List[Any]] = {}

        # Per-model checkpoint files
        base_name = f"{args.benchmark}__{model_name}__baseline"
        ckpt = out_dir / f"{base_name}.jsonl"
        final_json = out_dir / f"{base_name}.json"

        rows = read_jsonl_tolerant(ckpt)
        done: Set[Tuple[Any, str, str]] = set()
        for r in rows:
            tid = r.get("task_id")
            var = r.get("variant")
            mode = r.get("mode")
            if tid is not None and var and mode:
                done.add((tid, str(var), str(mode)))

        if rows:
            print(f"[RESUME] loaded {len(rows)} rows from {ckpt}")

        total = len(samples) * len(args.prompt_modes)
        pbar = tqdm(total=total, desc=f"Judge={model_name}")

        # Advance progress bar for already-done items
        if done:
            pbar.update(len(done))

        t0 = time.time()
        newly = 0

        for s in samples:
            for mode in args.prompt_modes:
                key = (s["task_id"], s["variant"], mode)
                if key in done:
                    continue

                raw = ""
                pred = ""
                try:
                    if mode == "reference_output_tests":
                        pred, details = evaluate_reference_output_tests(
                            model.check_requirement, s["requirement"], s["code"],
                            args.num_unit_tests, args.delay,
                        )
                        raw = json.dumps(details, ensure_ascii=False)
                    elif mode == "property_tests":
                        pred, details = evaluate_property_tests(
                            model.check_requirement,
                            s,
                            s["code"],
                            s["canonical_code"],
                            args.property_extractor,
                            args.property_fixture,
                            args.properties_per_task,
                            args.property_max_examples,
                            args.property_timeout,
                            args.delay,
                            property_cache,
                            property_case_cache,
                        )
                        raw = json.dumps(details, ensure_ascii=False)
                    else:
                        prompt = construct_prompt(s["requirement"], s["code"], mode=mode)
                        raw = model.check_requirement(prompt)
                    if mode not in ("reference_output_tests", "property_tests"):
                        pred = parse_response(raw)
                except MissingGeneratedModuleError:
                    raise
                except Exception as e:
                    raw = f"ERROR: {repr(e)}"
                    pred = ""
                    if not args.continue_on_error:
                        raise
                    print(f"[ERROR] model={model_name} task_id={s['task_id']} variant={s['variant']} mode={mode}")
                    print(traceback.format_exc())
                except Exception as e:
                    continue

                row = {
                    "benchmark": args.benchmark,
                    "model": model_name,
                    "mode": mode,
                    "task_id": s["task_id"],
                    "variant": s["variant"],
                    "label": s["label"],
                    "bug_type": s.get("bug_type", "unknown"),
                    "failure_symptoms": s.get("failure_symptoms", "unknown"),
                    "pred": pred,
                    "raw": raw,
                }
                rows.append(row)
                append_jsonl(ckpt, row)
                done.add(key)
                newly += 1

                pbar.update(1)

                if args.delay:
                    time.sleep(args.delay)

        pbar.close()

        save_json(rows, str(final_json))
        elapsed = time.time() - t0
        print(f"[DONE] wrote: {ckpt}")
        print(f"[DONE] wrote: {final_json}")
        print(f"[STATS] total_rows={len(rows)} newly_written={newly} elapsed={elapsed/60:.1f} min")


if __name__ == "__main__":
    main()
