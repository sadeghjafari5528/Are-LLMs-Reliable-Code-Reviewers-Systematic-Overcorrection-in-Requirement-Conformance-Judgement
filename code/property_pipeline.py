#!/usr/bin/env python3
"""Leakage-aware property-testing prototype for paired HumanEval tasks.

The pipeline deliberately separates training tasks (used by greedy set cover)
from evaluation tasks.  A property is executable data: Hypothesis strategy and
check expressions are stored in JSON and executed in timeout-limited child
processes.  Child processes are fault isolation, not a security sandbox.
"""

from __future__ import annotations

import argparse
import copy
import csv
import inspect
import json
import math
import multiprocessing as mp
import os
import queue
import re
import time
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Any, Iterable, Sequence
from typing import get_origin


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATASET = ROOT / "dataset" / "humaneval" / "humaneval.jsonl"
DEFAULT_FIXTURE = ROOT / "dataset" / "humaneval" / "prototype_properties.json"
DEFAULT_TRAIN = ("Python/0", "Python/1", "Python/2")
DEFAULT_EVAL = ("Python/3", "Python/4")
REQUIRED_PROPERTY_FIELDS = {
    "property_id",
    "family",
    "description",
    "input_conditions",
    "expected_behavior",
    "strategy",
    "check",
}
VERDICTS = {"YES", "NO", "INCONCLUSIVE"}


@dataclass
class PropertyResult:
    status: str
    runtime_s: float
    cases_run: int
    counterexample: Any = None
    error: str = ""


@dataclass
class Confusion:
    tp: int = 0
    fn: int = 0
    fp: int = 0
    tn: int = 0
    inconclusive: int = 0

    @property
    def fpr(self) -> float:
        denominator = self.fp + self.tn
        return self.fp / denominator if denominator else 0.0

    @property
    def fnr(self) -> float:
        denominator = self.fn + self.tp
        return self.fn / denominator if denominator else 0.0


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")


def write_csv(path: Path, rows: Sequence[dict[str, Any]], fieldnames: Sequence[str] | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if fieldnames is None:
        fieldnames = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({key: json_cell(value) for key, value in row.items()})


def json_cell(value: Any) -> Any:
    if isinstance(value, (dict, list, tuple)):
        return json.dumps(json_safe(value), ensure_ascii=False, sort_keys=True)
    return value


def json_safe(value: Any, depth: int = 0) -> Any:
    """Convert arbitrary counterexamples to deterministic JSON-safe values."""
    if depth >= 12:
        return repr(value)
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, dict):
        if len({str(key) for key in value}) != len(value):
            return repr(value)
        return {
            str(key): json_safe(item, depth + 1)
            for key, item in value.items()
        }
    if isinstance(value, (list, tuple)):
        return [json_safe(item, depth + 1) for item in value]
    if isinstance(value, (set, frozenset)):
        return sorted((json_safe(item, depth + 1) for item in value), key=repr)
    return repr(value)


def assemble_code(item: dict[str, Any], key: str) -> str:
    return (item.get("declaration") or "") + (item.get(key) or "")


def entry_point(item: dict[str, Any]) -> str:
    # This paired dataset contains class-style entry_point labels (for example
    # ``HasCloseElements``) while declaration contains the actual Python name.
    # Executable source is authoritative here.
    match = re.search(r"\bdef\s+([A-Za-z_]\w*)\s*\(", item.get("declaration") or "")
    if match:
        return match.group(1)
    if item.get("entry_point"):
        return str(item["entry_point"])
    raise ValueError(f"Cannot find entry point for {item.get('task_id')}")


def validate_property(raw: dict[str, Any], task_id: str) -> dict[str, Any]:
    missing = REQUIRED_PROPERTY_FIELDS - raw.keys()
    if missing:
        raise ValueError(f"{task_id}: property is missing {sorted(missing)}")
    prop = {key: str(value) for key, value in raw.items() if key != "call_args"}
    if "call_args" in raw:
        prop["call_args"] = str(raw["call_args"])
    prop["task_id"] = task_id
    if not prop["property_id"] or not prop["family"]:
        raise ValueError(f"{task_id}: empty property_id/family")
    return prop


def load_fixture(path: Path, task_ids: Iterable[str]) -> list[dict[str, Any]]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    tasks = payload.get("tasks", {})
    properties: list[dict[str, Any]] = []
    for task_id in task_ids:
        if task_id not in tasks:
            raise ValueError(f"No fixture properties for {task_id}")
        properties.extend(validate_property(prop, task_id) for prop in tasks[task_id])
    ensure_unique_ids(properties)
    return properties


def extract_json_object(text: str) -> dict[str, Any]:
    text = text.strip()
    fenced = re.search(r"```(?:json)?\s*(\{.*\})\s*```", text, re.DOTALL | re.IGNORECASE)
    candidate = fenced.group(1) if fenced else text[text.find("{") : text.rfind("}") + 1]
    value = json.loads(candidate)
    if not isinstance(value, dict):
        raise ValueError("LLM response must contain a JSON object")
    return value


def property_prompt(item: dict[str, Any], count: int) -> str:
    schema = {
        "properties": [
            {
                "property_id": "unique_id",
                "family": "oracle|boundary|range|metamorphic",
                "description": "plain-language behavioral rule",
                "input_conditions": "valid input domain",
                "expected_behavior": "required outcome",
                "strategy": "a Hypothesis strategy expression using st; it MUST produce a tuple",
                "call_args": "optional Python expression selecting function arguments from args",
                "check": "side-effect-free Python boolean expression using args, result, candidate, math",
            }
        ]
    }
    return (
        "Extract executable behavioral properties from the requirement. Return JSON only. "
        "Do not inspect or imitate an implementation. Return exactly "
        f"{count} diverse properties: one complete oracle, one boundary, one range/type, "
        "and one metamorphic rule. The oracle must encode the requirement's actual semantics, "
        "not merely one special case.\n"
        "STRICT EXECUTION CONTRACT:\n"
        "- The strategy MUST produce one outer tuple whose items are generated variables.\n"
        "- For a function taking one list, use st.tuples(st.lists(...)); never use a bare "
        "  st.lists(...) and never convert the list to a tuple.\n"
        "- Every st.floats call MUST have finite min_value and max_value plus "
        "  allow_nan=False, allow_infinity=False. Avoid subnormal/extreme magnitudes.\n"
        "- `unique` is valid only on st.lists, never on st.floats.\n"
        "- `candidate` is the function under test. `result` is candidate(*call_args), "
        "  where call_args defaults to args. Auxiliary generated variables must be excluded "
        "  by call_args.\n"
        "- `check` must be one Python boolean expression. For floats use math.isclose with "
        "  explicit rel_tol and abs_tol; do not use exact equality.\n"
        "- Keep all collections bounded with max_size and all integers reasonably bounded.\n\n"
        f"FUNCTION SIGNATURE:\n{item.get('declaration', '')}\n\n"
        f"REQUIREMENT:\n{item.get('text') or item.get('prompt') or ''}\n\n"
        f"SCHEMA EXAMPLE:\n{json.dumps(schema, ensure_ascii=False, indent=2)}"
    )


def extract_with_llm(
    items: dict[str, dict[str, Any]], task_ids: Iterable[str], model_name: str, count: int,
    raw_dir: Path, refresh: bool = False,
) -> list[dict[str, Any]]:
    from factory import build_model

    # Construct the provider lazily: a completed raw-response cache can be
    # replayed without credentials, network access, or duplicate API cost.
    model = None
    properties: list[dict[str, Any]] = []
    raw_dir.mkdir(parents=True, exist_ok=True)
    for task_id in task_ids:
        raw_path = raw_dir / f"{task_id.replace('/', '_')}.txt"
        if raw_path.exists() and not refresh:
            response = raw_path.read_text(encoding="utf-8")
        else:
            if model is None:
                model = build_model(model_name)
            response = model.check_requirement(property_prompt(items[task_id], count))
            raw_path.write_text(response, encoding="utf-8")
        payload = extract_json_object(response)
        raw_properties = payload.get("properties")
        if not isinstance(raw_properties, list) or not raw_properties:
            raise ValueError(f"{task_id}: model returned no properties")
        task_slug = task_id.replace("/", "_")
        for index, raw_property in enumerate(raw_properties, start=1):
            prop = validate_property(raw_property, task_id)
            # Models commonly reuse ids such as `oracle_1` for every task.
            # Prefixing task and ordinal makes ids stable and globally unique.
            prop["model_property_id"] = prop["property_id"]
            prop["property_id"] = f"{task_slug}__{index:02d}__{prop['property_id']}"
            properties.append(prop)
    ensure_unique_ids(properties)
    return properties


def ensure_unique_ids(properties: Sequence[dict[str, Any]]) -> None:
    ids = [prop["property_id"] for prop in properties]
    duplicates = sorted({property_id for property_id in ids if ids.count(property_id) > 1})
    if duplicates:
        raise ValueError(f"Duplicate property ids: {duplicates}")


def deduplicate(properties: Sequence[dict[str, Any]]) -> tuple[list[dict[str, Any]], list[str]]:
    seen: dict[tuple[str, str, str], str] = {}
    kept: list[dict[str, Any]] = []
    removed: list[str] = []
    for prop in properties:
        key = (prop["task_id"], prop["strategy"], prop["check"])
        if key in seen:
            removed.append(prop["property_id"])
        else:
            seen[key] = prop["property_id"]
            kept.append(prop)
    return kept, removed


def _generate_cases_worker(strategy_source: str, max_examples: int, seed_value: int, out: Any) -> None:
    try:
        from hypothesis import HealthCheck, Phase, given, seed, settings
        from hypothesis import strategies as st

        strategy = eval(strategy_source, {"st": st})
        cases: list[Any] = []
        fingerprints: set[str] = set()

        @seed(seed_value)
        @settings(
            max_examples=max_examples,
            deadline=None,
            database=None,
            phases=(Phase.generate,),
            suppress_health_check=list(HealthCheck),
        )
        @given(case=strategy)
        def collect(case: Any) -> None:
            fingerprint = repr(case)
            if fingerprint not in fingerprints:
                fingerprints.add(fingerprint)
                cases.append(case)

        collect()
        out.put({"status": "ok", "cases": cases})
    except BaseException as exc:
        out.put({"status": "error", "error": repr(exc)})


def _run_property_worker(
    code: str, function_name: str, prop: dict[str, Any], cases: list[Any], out: Any
) -> None:
    started = time.perf_counter()
    try:
        namespace: dict[str, Any] = {}
        exec(code, namespace, namespace)
        candidate = namespace.get(function_name)
        if not callable(candidate):
            raise NameError(f"Function {function_name!r} was not defined")
        for index, raw_case in enumerate(cases):
            args = raw_case if isinstance(raw_case, tuple) else (raw_case,)
            locals_for_args = {"args": copy.deepcopy(args)}
            call_args = eval(prop.get("call_args", "args"), {"__builtins__": __builtins__}, locals_for_args)
            if not isinstance(call_args, tuple):
                call_args = tuple(call_args) if isinstance(call_args, list) else (call_args,)
            parameters = list(inspect.signature(candidate).parameters.values())
            if len(parameters) == 1:
                annotation = parameters[0].annotation
                annotation_text = str(annotation).lower()
                expects_list = get_origin(annotation) is list or "list[" in annotation_text
                if expects_list and not (
                    len(call_args) == 1 and isinstance(call_args[0], list)
                ):
                    # LLMs often emit a tuple of list elements for a unary list
                    # parameter. Preserve `args` for the check, but adapt the
                    # actual candidate invocation to the declared signature.
                    call_args = (list(call_args),)
            clean_args = copy.deepcopy(call_args)
            result = candidate(*clean_args)
            expression_locals = {
                "args": copy.deepcopy(args),
                "result": result,
                "candidate": candidate,
                "math": math,
            }
            # Comprehensions created by eval resolve free names from globals,
            # so expose the same controlled bindings in both namespaces.
            expression_globals = {"__builtins__": __builtins__, **expression_locals}
            passed = bool(eval(prop["check"], expression_globals, expression_locals))
            if not passed:
                out.put(
                    {
                        "status": "failed",
                        "runtime_s": time.perf_counter() - started,
                        "cases_run": index + 1,
                        "counterexample": raw_case,
                        "error": "property expression returned false",
                    }
                )
                return
        out.put(
            {
                "status": "passed",
                "runtime_s": time.perf_counter() - started,
                "cases_run": len(cases),
            }
        )
    except BaseException as exc:
        out.put(
            {
                "status": "failed",
                "runtime_s": time.perf_counter() - started,
                "cases_run": 0,
                "counterexample": raw_case if "raw_case" in locals() else None,
                "error": repr(exc),
            }
        )


def _run_examples_worker(code: str, test_code: str, out: Any) -> None:
    started = time.perf_counter()
    try:
        namespace: dict[str, Any] = {}
        exec(code, namespace, namespace)
        exec(test_code, namespace, namespace)
        out.put({"status": "passed", "runtime_s": time.perf_counter() - started})
    except BaseException as exc:
        out.put({"status": "failed", "runtime_s": time.perf_counter() - started, "error": repr(exc)})


def run_child(target: Any, arguments: tuple[Any, ...], timeout_s: float) -> dict[str, Any]:
    context = mp.get_context("spawn")
    output = context.Queue()
    process = context.Process(target=target, args=(*arguments, output))
    process.start()
    process.join(timeout_s)
    if process.is_alive():
        process.terminate()
        process.join()
        return {"status": "timeout", "runtime_s": timeout_s, "error": f"timeout>{timeout_s}s"}
    try:
        return output.get(timeout=0.5)
    except queue.Empty:
        return {"status": "error", "runtime_s": 0.0, "error": f"child exited {process.exitcode} without output"}


def generate_cases(prop: dict[str, Any], max_examples: int, timeout_s: float) -> list[Any]:
    stable_seed = sum((index + 1) * ord(char) for index, char in enumerate(prop["property_id"])) % (2**32)
    result = run_child(_generate_cases_worker, (prop["strategy"], max_examples, stable_seed), timeout_s)
    if result["status"] != "ok":
        raise RuntimeError(f"{prop['property_id']}: could not generate inputs: {result.get('error')}")
    if not result["cases"]:
        raise RuntimeError(f"{prop['property_id']}: Hypothesis generated no inputs")
    return result["cases"]


def run_property(
    code: str, function_name: str, prop: dict[str, Any], cases: list[Any], timeout_s: float
) -> PropertyResult:
    result = run_child(_run_property_worker, (code, function_name, prop, cases), timeout_s)
    return PropertyResult(
        status=result["status"],
        runtime_s=float(result.get("runtime_s", 0.0)),
        cases_run=int(result.get("cases_run", 0)),
        counterexample=result.get("counterexample"),
        error=str(result.get("error", "")),
    )


def run_examples(code: str, test_code: str, timeout_s: float) -> PropertyResult:
    result = run_child(_run_examples_worker, (code, test_code), timeout_s)
    return PropertyResult(
        status=result["status"],
        runtime_s=float(result.get("runtime_s", 0.0)),
        cases_run=1,
        error=str(result.get("error", "")),
    )


def greedy_set_cover(
    coverage: dict[str, set[str]], universe: set[str], budget: int, target: float
) -> tuple[list[str], set[str]]:
    selected: list[str] = []
    covered: set[str] = set()
    required = math.ceil(len(universe) * target)
    while len(selected) < budget and len(covered) < required:
        candidates = [family for family in coverage if family not in selected]
        if not candidates:
            break
        best = min(candidates, key=lambda family: (-len(coverage[family] - covered), family))
        gain = coverage[best] - covered
        if not gain:
            break
        selected.append(best)
        covered.update(gain)
    return selected, covered


def verdict_for(results: Sequence[PropertyResult]) -> str:
    if not results:
        return "INCONCLUSIVE"
    return "YES" if all(result.status == "passed" for result in results) else "NO"


def add_confusion(confusion: Confusion, label: int, verdict: str) -> None:
    if verdict not in VERDICTS:
        raise ValueError(f"Unknown verdict: {verdict}")
    if verdict == "INCONCLUSIVE":
        confusion.inconclusive += 1
    elif label == 1 and verdict == "YES":
        confusion.tp += 1
    elif label == 1 and verdict == "NO":
        confusion.fn += 1
    elif label == 0 and verdict == "YES":
        confusion.fp += 1
    else:
        confusion.tn += 1


def properties_by_task(properties: Sequence[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    grouped: dict[str, list[dict[str, Any]]] = {}
    for prop in properties:
        grouped.setdefault(prop["task_id"], []).append(prop)
    return grouped


def execute_pipeline(args: argparse.Namespace) -> dict[str, Any]:
    started = time.perf_counter()
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    rows = read_jsonl(args.dataset)
    items = {str(item["task_id"]): item for item in rows}
    task_ids = list(dict.fromkeys([*args.train_task_ids, *args.eval_task_ids]))
    overlap = set(args.train_task_ids) & set(args.eval_task_ids)
    if overlap:
        raise ValueError(f"Training/evaluation leakage: overlapping task ids {sorted(overlap)}")
    missing = [task_id for task_id in task_ids if task_id not in items]
    if missing:
        raise ValueError(f"Dataset is missing task ids: {missing}")

    if args.extractor == "fixture":
        properties = load_fixture(args.properties_fixture, task_ids)
        extraction_source = "offline_fixture"
    else:
        properties = extract_with_llm(
            items, task_ids, args.model, args.properties_per_task,
            output_dir / "llm_raw", refresh=args.refresh_llm,
        )
        extraction_source = f"llm:{args.model}"
    generated_count = len(properties)
    properties, duplicate_ids = deduplicate(properties)
    write_json(
        output_dir / "properties.json",
        {"source": extraction_source, "properties": properties, "duplicates_removed": duplicate_ids},
    )

    grouped = properties_by_task(properties)
    case_cache: dict[str, list[Any]] = {}
    validation_rows: list[dict[str, Any]] = []
    validation_results: dict[str, PropertyResult] = {}
    for prop in properties:
        try:
            cases = generate_cases(prop, args.max_examples, args.timeout)
        except Exception as exc:
            # Model-generated executable schemas are untrusted data. A malformed
            # Hypothesis strategy invalidates only that property, not the run.
            cases = []
            result = PropertyResult(
                status="invalid_strategy", runtime_s=0.0, cases_run=0, error=str(exc)
            )
        else:
            item = items[prop["task_id"]]
            result = run_property(
                assemble_code(item, "canonical_solution"), entry_point(item), prop, cases, args.timeout
            )
        case_cache[prop["property_id"]] = cases
        validation_results[prop["property_id"]] = result
        validation_rows.append(
            {
                "split": "train" if prop["task_id"] in args.train_task_ids else "evaluation",
                "task_id": prop["task_id"],
                "property_id": prop["property_id"],
                "family": prop["family"],
                "status": result.status,
                "quarantined": result.status != "passed",
                "cases_run": result.cases_run,
                "runtime_s": round(result.runtime_s, 6),
                "counterexample": result.counterexample,
                "error": result.error,
                "caveat": "Passing the reference is necessary but does not prove semantic correctness.",
            }
        )
    write_csv(output_dir / "validation.csv", validation_rows)

    detection_rows: list[dict[str, Any]] = []
    coverage: dict[str, set[str]] = {}
    train_universe = set(args.train_task_ids)
    for task_id in args.train_task_ids:
        item = items[task_id]
        for prop in grouped.get(task_id, []):
            if validation_results[prop["property_id"]].status != "passed":
                continue
            result = run_property(
                assemble_code(item, "buggy_solution"), entry_point(item), prop,
                case_cache[prop["property_id"]], args.timeout,
            )
            detected = result.status != "passed"
            if detected:
                coverage.setdefault(prop["family"], set()).add(task_id)
            else:
                coverage.setdefault(prop["family"], set())
            detection_rows.append(
                {
                    "split": "train",
                    "task_id": task_id,
                    "bug_id": task_id,
                    "property_id": prop["property_id"],
                    "family": prop["family"],
                    "detected": detected,
                    "status": result.status,
                    "runtime_s": round(result.runtime_s, 6),
                    "counterexample": result.counterexample,
                    "error": result.error,
                }
            )
    write_csv(output_dir / "bug_detection.csv", detection_rows)

    performance_rows: list[dict[str, Any]] = []
    for prop in properties:
        rows_for_property = [
            row for row in detection_rows if row["property_id"] == prop["property_id"]
        ]
        if not rows_for_property:
            continue
        performance_rows.append(
            {
                "property_id": prop["property_id"],
                "family": prop["family"],
                "bugs_evaluated": len(rows_for_property),
                "bugs_detected": sum(bool(row["detected"]) for row in rows_for_property),
                "total_runtime_s": round(
                    sum(float(row["runtime_s"]) for row in rows_for_property), 6
                ),
            }
        )
    write_csv(output_dir / "property_performance.csv", performance_rows)

    selected_families, train_covered = greedy_set_cover(
        coverage, train_universe, args.budget, args.coverage_target
    )
    selection_payload = {
        "selection_unit": "property_family",
        "reason": "HumanEval has one paired mutant per function; family selection transfers without using held-out bugs.",
        "training_task_ids": args.train_task_ids,
        "evaluation_task_ids": args.eval_task_ids,
        "budget": args.budget,
        "coverage_target": args.coverage_target,
        "family_coverage_on_training": {key: sorted(value) for key, value in coverage.items()},
        "selected_families": selected_families,
        "selected_property_ids": {
            "train": [
                prop["property_id"] for prop in properties
                if prop["task_id"] in args.train_task_ids
                and prop["family"] in selected_families
                and validation_results[prop["property_id"]].status == "passed"
            ],
            "evaluation_instances": [
                prop["property_id"] for prop in properties
                if prop["task_id"] in args.eval_task_ids
                and prop["family"] in selected_families
                and validation_results[prop["property_id"]].status == "passed"
            ],
        },
        "training_bugs_covered": sorted(train_covered),
    }
    write_json(output_dir / "selected_properties.json", selection_payload)

    comparison_rows: list[dict[str, Any]] = []
    counterexample_rows: list[dict[str, Any]] = []
    prediction_rows: list[dict[str, Any]] = []
    method_times: dict[str, float] = {"baseline_examples": 0.0, "simple_properties": 0.0, "proposed": 0.0}

    for task_id in args.eval_task_ids:
        item = items[task_id]
        function_name = entry_point(item)
        task_properties = grouped.get(task_id, [])
        proposed_properties = [
            prop for prop in task_properties
            if prop["family"] in selected_families
            and validation_results[prop["property_id"]].status == "passed"
        ]

        # Stage 5: the dataset buggy solution is the original and canonical is the repaired proxy.
        for prop in proposed_properties:
            shared_cases = case_cache[prop["property_id"]]
            original_result = run_property(
                assemble_code(item, "buggy_solution"), function_name, prop, shared_cases, args.timeout
            )
            fixed_result = run_property(
                assemble_code(item, "canonical_solution"), function_name, prop, shared_cases, args.timeout
            )
            comparison_rows.append(
                {
                    "task_id": task_id,
                    "property_id": prop["property_id"],
                    "family": prop["family"],
                    "shared_input_count": len(shared_cases),
                    "original_role": "dataset_buggy_solution",
                    "original_status": original_result.status,
                    "original_counterexample": original_result.counterexample,
                    "fixed_role": "dataset_canonical_solution_proxy",
                    "fixed_status": fixed_result.status,
                    "fixed_counterexample": fixed_result.counterexample,
                }
            )

        for variant, solution_key, label in (
            ("canonical", "canonical_solution", 1),
            ("buggy", "buggy_solution", 0),
        ):
            code = assemble_code(item, solution_key)
            baseline = run_examples(code, item.get("example_test") or "", args.timeout)
            method_times["baseline_examples"] += baseline.runtime_s
            prediction_rows.append(
                {
                    "task_id": task_id, "variant": variant, "label": label,
                    "method": "baseline_examples", "pred": "YES" if baseline.status == "passed" else "NO",
                    "properties_used": 0, "runtime_s": round(baseline.runtime_s, 6),
                }
            )

            for method, selected in (
                ("simple_properties", task_properties),
                ("proposed", proposed_properties),
            ):
                results: list[PropertyResult] = []
                for prop in selected:
                    if not case_cache[prop["property_id"]]:
                        result = validation_results[prop["property_id"]]
                    else:
                        result = run_property(
                            code, function_name, prop, case_cache[prop["property_id"]], args.timeout
                        )
                    results.append(result)
                    if result.status != "passed":
                        counterexample_rows.append(
                            {
                                "task_id": task_id,
                                "variant": variant,
                                "method": method,
                                "property_id": prop["property_id"],
                                "family": prop["family"],
                                "status": result.status,
                                "input": result.counterexample,
                                "error": result.error,
                            }
                        )
                runtime = sum(result.runtime_s for result in results)
                method_times[method] += runtime
                prediction_rows.append(
                    {
                        "task_id": task_id, "variant": variant, "label": label,
                        "method": method, "pred": verdict_for(results),
                        "properties_used": len(selected), "runtime_s": round(runtime, 6),
                    }
                )

    write_csv(output_dir / "code_comparison.csv", comparison_rows)
    write_csv(output_dir / "counterexamples.csv", counterexample_rows)
    write_csv(output_dir / "predictions.csv", prediction_rows)

    metrics_rows: list[dict[str, Any]] = []
    selected_evaluation_properties = sum(
        prop["task_id"] in args.eval_task_ids
        and prop["family"] in selected_families
        and validation_results[prop["property_id"]].status == "passed"
        for prop in properties
    )
    for method in ("baseline_examples", "simple_properties", "proposed"):
        confusion = Confusion()
        selected_rows = [row for row in prediction_rows if row["method"] == method]
        for row in selected_rows:
            add_confusion(confusion, int(row["label"]), str(row["pred"]))
        metrics_rows.append(
            {
                "method": method,
                "generated_properties": generated_count if method != "baseline_examples" else 0,
                "validated_properties": sum(r.status == "passed" for r in validation_results.values()) if method == "proposed" else 0,
                "selected_property_families": len(selected_families) if method == "proposed" else 0,
                "selected_evaluation_properties": selected_evaluation_properties if method == "proposed" else 0,
                "evaluation_bugs_detected": confusion.tn,
                "TP": confusion.tp,
                "FN": confusion.fn,
                "FP": confusion.fp,
                "TN": confusion.tn,
                "FNR": round(confusion.fnr, 6),
                "FPR": round(confusion.fpr, 6),
                "inconclusive": confusion.inconclusive,
                "decision_coverage": round(
                    (confusion.tp + confusion.fn + confusion.fp + confusion.tn) / len(selected_rows), 6
                ) if selected_rows else 0.0,
                "total_samples": len(selected_rows),
                "test_runtime_s": round(method_times[method], 6),
            }
        )
    write_csv(output_dir / "metrics.csv", metrics_rows)

    summary = {
        "extractor": extraction_source,
        "dataset": str(args.dataset.resolve()),
        "train_task_ids": args.train_task_ids,
        "evaluation_task_ids": args.eval_task_ids,
        "generated_properties": generated_count,
        "duplicates_removed": duplicate_ids,
        "validated_properties": sum(result.status == "passed" for result in validation_results.values()),
        "quarantined_properties": [
            property_id for property_id, result in validation_results.items() if result.status != "passed"
        ],
        "selected_families": selected_families,
        "selected_evaluation_properties": selected_evaluation_properties,
        "training_bugs_covered": sorted(train_covered),
        "metrics": metrics_rows,
        "wall_time_s": round(time.perf_counter() - started, 6),
        "limitations": [
            "Passing a property on canonical code does not prove that the property is correct.",
            (
                "Fixture extraction is an offline smoke-test path, not a live LLM call."
                if extraction_source == "offline_fixture"
                else "LLM responses are stochastic and may contain invalid executable schemas."
            ),
            "Child-process timeouts provide fault isolation, not an OS security sandbox.",
            "The canonical solution is used as a repaired-code proxy in this paired prototype.",
        ],
    }
    write_json(output_dir / "run_summary.json", summary)
    return summary


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "outputs" / "property_prototype")
    parser.add_argument("--extractor", choices=("fixture", "llm"), default="fixture")
    parser.add_argument("--properties-fixture", type=Path, default=DEFAULT_FIXTURE)
    parser.add_argument("--model", default="gpt-4o")
    parser.add_argument("--properties-per-task", type=int, default=4)
    parser.add_argument(
        "--refresh-llm", action="store_true",
        help="ignore cached llm_raw responses and call the model again",
    )
    parser.add_argument("--train-task-ids", nargs="+", default=list(DEFAULT_TRAIN))
    parser.add_argument("--eval-task-ids", nargs="+", default=list(DEFAULT_EVAL))
    parser.add_argument("--max-examples", type=int, default=40)
    parser.add_argument("--timeout", type=float, default=5.0)
    parser.add_argument("--budget", type=int, default=2)
    parser.add_argument("--coverage-target", type=float, default=1.0)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    if args.max_examples < 1 or args.timeout <= 0 or args.budget < 1:
        raise SystemExit("max-examples, timeout, and budget must be positive")
    if not 0 < args.coverage_target <= 1:
        raise SystemExit("coverage-target must be in (0, 1]")
    summary = execute_pipeline(args)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    mp.freeze_support()
    main()
