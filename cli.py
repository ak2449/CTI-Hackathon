import argparse
import json
import os
from pathlib import Path

import httpx
import yaml
from dotenv import dotenv_values
from pydantic import ValidationError

from .config import RunConfig, load_config
from .prompts import CHECK_MESSAGES, CHECK_PROMPT_VERSION, WeekdayCheck
from .provider import mock_completion, provider_session
from .run_log import RunLog


def mock_provider_reply(request: httpx.Request) -> httpx.Response:
    return mock_completion("phase0-mock", '{"weekday":"Tuesday"}')


def api_key(config: RunConfig, live: bool) -> str | None:
    if not live:
        return None
    name = config.provider.api_key_env
    value = os.environ.get(name)
    if value is None:
        value = dotenv_values(".env", interpolate=False).get(name)
    return (value or "").strip() or None


def provider_check(config: RunConfig, live: bool, key: str | None) -> int:
    root = Path.cwd()
    run = RunLog(
        root, config, mode="live" if live else "mock",
        prompt_version=CHECK_PROMPT_VERSION, secret=key,
    )
    with provider_session(run, mock_provider_reply, api_key=key) as provider:
        result = provider.generate(CHECK_MESSAGES, WeekdayCheck, config)

    expected = {"weekday": "Tuesday"}
    matches_expected = result.parsed_output == expected if result.status == "ok" else None
    run.record("provider_check_finished", expected=expected, matches_expected=matches_expected)
    print(json.dumps({
        "run_id": run.run_id,
        "mode": run.mode,
        "logs": str(run.path.relative_to(root)),
        "matches_expected": matches_expected,
        **result.model_dump(mode="json"),
    }, indent=2))
    return 0 if matches_expected else 1


def main() -> int:
    parser = argparse.ArgumentParser(description="SL3 benchmark and provider checks")
    commands = parser.add_subparsers(dest="command", required=True)

    def sl3_command(name: str, help_text: str) -> argparse.ArgumentParser:
        command = commands.add_parser(f"sl3-{name}", help=help_text)
        command.add_argument("--data-dir", type=Path, default=Path("data"))
        return command

    check = commands.add_parser("provider-check", help="run a benign weekday extraction check")
    check.add_argument("--config", type=Path, default=Path("configs/smoke.yaml"))
    check.add_argument("--live", action="store_true", help="use the configured API instead of the fixture")
    ingest = sl3_command("ingest", "freeze the supplied inputs and evaluation references")
    ingest.add_argument("--sources", type=Path, default=Path("."))

    bundles = sl3_command("build-enhancements", "group public supplemental control rows by base ID")
    bundles.add_argument("--controls", type=Path, default=Path("SL3_controls.xlsx"))

    baseline = sl3_command("run", "run or continue the single-call baseline")
    baseline.add_argument("--config", type=Path, default=Path("configs/sl3-smoke.yaml"))
    baseline.add_argument("--live", action="store_true")
    baseline.add_argument("--resume", help="run ID to continue")
    baseline.add_argument("--limit", type=int, choices=(1, 5), help="number of controls in a smoke run")
    baseline.add_argument("--split", choices=("smoke", "development", "validation", "test"), default="smoke")
    baseline.add_argument("--reuse-smoke", help="compatible completed smoke run to reuse on development")

    freeze = sl3_command("freeze", "freeze the Phase 4 protocol before the held-out run")
    freeze.add_argument("--validation-run-id", required=True)
    freeze.add_argument("--config", type=Path, default=Path("configs/sl3-test-terra-medium.yaml"))

    evaluation = sl3_command("evaluate", "score saved predictions offline")
    evaluation.add_argument("--run-id", required=True)
    evaluation.add_argument("--limit", type=int, choices=(1, 5), help="score the first 1 or 5 run controls")

    comparison = sl3_command("compare-enhancements", "compare paired development runs offline")
    comparison.add_argument("--base-run-id", required=True)
    comparison.add_argument("--enhanced-run-id", required=True)

    sl3_command("freeze-architecture-inputs", "pin the shared Phase 5 public inputs")

    decisions = sl3_command("decisions", "run explicit candidate assessments")
    decisions.add_argument("--config", type=Path, required=True)
    decisions.add_argument("--architecture", choices=("exhaustive", "pairwise"), default="exhaustive")
    decisions.add_argument("--split", choices=("smoke", "development", "validation", "test"), default="smoke")
    decisions.add_argument("--through", choices=("pair", "one", "five", "all"), required=True)
    decisions.add_argument("--resume", help="run ID of the matching pilot")
    decisions.add_argument("--live", action="store_true")

    preview = sl3_command("preview-pair", "show the exact pairwise message without making an API request")
    preview.add_argument("--example-id", help="opaque SL3 example ID, defaults to the first smoke control")
    preview.add_argument("--candidate-id", required=True, help="RAND attack vector ID")

    vector_preview = sl3_command("preview-vector", "show the vector-first request for the 20 development controls")
    vector_preview.add_argument("--candidate-id", required=True, help="RAND attack vector ID")
    vector_preview.add_argument("--decision-mode", choices=("score", "binary"), default="score")

    vector_run = sl3_command("vector-first", "assess all 20 development controls per request")
    vector_run.add_argument("--config", type=Path, default=Path("configs/sl3-vector-first-development-luna.yaml"))
    vector_run.add_argument("--through", choices=("one", "all"), required=True)
    vector_run.add_argument("--candidate-id", help="RAND attack vector ID for the pilot")
    vector_run.add_argument("--decision-mode", choices=("score", "binary"), default="score")
    vector_run.add_argument("--resume", help="run ID of the vector-first pilot")
    vector_run.add_argument("--live", action="store_true")

    vector_compare = sl3_command("compare-vector-first", "compare saved vector-first and pairwise development scores")
    vector_compare.add_argument("--vector-run-id", required=True)
    vector_compare.add_argument("--pairwise-run-id", required=True)
    vector_compare.add_argument("--thresholds", nargs="+", type=int, choices=range(1, 11), default=(3, 5, 7, 9))

    sl3_command("preview-exhaustive-grid", "show the request for all 620 development pairs")

    grid_run = sl3_command("exhaustive-grid", "score all 620 development pairs in one response")
    grid_run.add_argument("--config", type=Path, default=Path("configs/sl3-exhaustive-grid-development-luna.yaml"))
    grid_run.add_argument("--live", action="store_true")

    grid_score = sl3_command("score-exhaustive-grid", "score a saved exhaustive response offline")
    grid_score.add_argument("--run-id", required=True)
    grid_score.add_argument("--thresholds", nargs="+", type=int, choices=range(1, 11), default=(3, 5, 7, 9))

    score_decisions = sl3_command("score-architecture", "score saved architecture predictions offline")
    score_decisions.add_argument("--architecture", choices=("direct", "exhaustive", "pairwise"), required=True)
    score_decisions.add_argument("--run-id", required=True)
    score_decisions.add_argument("--limit", type=int, choices=(1, 5, 20), help="controls to score, defaults to the run split")
    score_decisions.add_argument("--thresholds", nargs="+", type=int, choices=range(1, 11),
                                 help="inclusive minimum mapping scores for a saved numeric pairwise run")

    pairwise_freeze = sl3_command("freeze-pairwise-test", "select and freeze a cutoff from pairwise validation")
    pairwise_freeze.add_argument("--validation-run-id", required=True)
    pairwise_freeze.add_argument("--config", type=Path, default=Path("configs/sl3-pairwise-test-luna.yaml"))

    architectures = sl3_command("compare-architectures", "compare all three methods on the same smoke controls")
    architectures.add_argument("--direct-run-id", required=True)
    architectures.add_argument("--exhaustive-run-id", required=True)
    architectures.add_argument("--pairwise-run-id", required=True)
    architectures.add_argument("--pairwise-threshold", type=int, choices=range(1, 11),
                               help="inclusive minimum mapping score when comparing a numeric pairwise run")
    architectures.add_argument("--figures", action="store_true", help="save a Matplotlib figure from the comparison")
    args = parser.parse_args()
    root = Path.cwd()

    try:
        if args.command == "provider-check":
            config = load_config(args.config)
            return provider_check(config, args.live, api_key(config, args.live))
        if args.command in ("sl3-run", "sl3-decisions"):
            config = load_config(args.config)
            mode = "live" if args.live else "mock"
            key = api_key(config, args.live)
            if args.command == "sl3-run" and args.split == "test":
                from .phase4 import run_held_out

                if args.limit or args.resume or args.reuse_smoke:
                    raise ValueError("test mode uses the full split and resumes its existing run automatically")
                result = run_held_out(root, args.data_dir, config, mode=mode, api_key=key)
            elif args.command == "sl3-run":
                from .baseline import run_baseline

                result = run_baseline(root, args.data_dir, config, mode=mode, api_key=key,
                                      limit=args.limit, resume_id=args.resume, split_name=args.split,
                                      reuse_smoke_id=args.reuse_smoke)
            elif args.split == "test":
                from .pairwise_protocol import run_pairwise_test

                if args.architecture != "pairwise" or args.through != "all" or args.resume:
                    raise ValueError("use pairwise with the full test split; the run resumes automatically")
                result = run_pairwise_test(root, args.data_dir, config, mode=mode, api_key=key)
            else:
                from .architecture import run_decisions

                result = run_decisions(root, args.data_dir, config, mode=mode, api_key=key,
                                       through=args.through, resume_id=args.resume,
                                       architecture=args.architecture, split_name=args.split)
        elif args.command == "sl3-ingest":
            from .ingest import ingest as ingest_sl3

            result = ingest_sl3(args.sources, args.data_dir, Path("configs/rand-appendix-a.yaml"))
        elif args.command == "sl3-build-enhancements":
            from .ingest import build_enhancement_bundles

            result = build_enhancement_bundles(args.controls, args.data_dir)
        elif args.command == "sl3-evaluate":
            from .evaluate import evaluate

            result = evaluate(root, args.data_dir, args.run_id, args.limit)
        elif args.command == "sl3-compare-enhancements":
            from .compare_enhancements import compare_enhancements

            result = compare_enhancements(root, args.data_dir, args.base_run_id, args.enhanced_run_id)
        elif args.command == "sl3-freeze":
            from .phase4 import freeze_protocol

            result = freeze_protocol(root, args.data_dir, load_config(args.config), args.validation_run_id)
        elif args.command == "sl3-freeze-architecture-inputs":
            from .architecture import freeze_inputs as pin_architecture_inputs

            result = pin_architecture_inputs(root, args.data_dir)
        elif args.command == "sl3-freeze-pairwise-test":
            from .pairwise_protocol import freeze_pairwise_protocol

            result = freeze_pairwise_protocol(root, args.data_dir, load_config(args.config), args.validation_run_id)
        elif args.command == "sl3-preview-pair":
            from .architecture import preview_pair

            result = preview_pair(args.data_dir, args.example_id, args.candidate_id)
        elif args.command == "sl3-preview-vector":
            from .vector_first import preview_vector

            result = preview_vector(root, args.data_dir, args.candidate_id, decision_mode=args.decision_mode)
        elif args.command == "sl3-vector-first":
            from .vector_first import run_vector_first

            config = load_config(args.config)
            result = run_vector_first(root, args.data_dir, config, mode="live" if args.live else "mock",
                                      api_key=api_key(config, args.live), through=args.through, resume_id=args.resume,
                                      decision_mode=args.decision_mode, candidate_id=args.candidate_id)
        elif args.command == "sl3-compare-vector-first":
            from .vector_first_eval import compare_vector_first

            result = compare_vector_first(root, args.data_dir, args.vector_run_id, args.pairwise_run_id,
                                          tuple(args.thresholds))
        elif args.command == "sl3-preview-exhaustive-grid":
            from .exhaustive_grid import PROMPT_VERSION, prepare_request

            _, messages = prepare_request(root, args.data_dir)
            result = {"prompt_version": PROMPT_VERSION, "messages": messages}
        elif args.command == "sl3-exhaustive-grid":
            from .exhaustive_grid import run_exhaustive_grid

            config = load_config(args.config)
            result = run_exhaustive_grid(root, args.data_dir, config, mode="live" if args.live else "mock",
                                          api_key=api_key(config, args.live))
        elif args.command == "sl3-score-exhaustive-grid":
            from .exhaustive_grid_eval import score_exhaustive_grid

            result = score_exhaustive_grid(root, args.data_dir, args.run_id, tuple(args.thresholds))
        elif args.command == "sl3-score-architecture":
            from .architecture_eval import score_run, score_thresholds

            if args.thresholds:
                if args.architecture != "pairwise":
                    raise ValueError("thresholds apply only to numeric pairwise runs")
                result = score_thresholds(root, args.data_dir, args.run_id, args.thresholds, args.limit)
            else:
                result, _ = score_run(root, args.data_dir, args.run_id, args.architecture, args.limit)
        elif args.command == "sl3-compare-architectures":
            from .architecture_eval import compare_architectures

            result = compare_architectures(root, args.data_dir, args.direct_run_id,
                                           args.exhaustive_run_id, args.pairwise_run_id,
                                           pairwise_threshold=args.pairwise_threshold)
            if args.figures:
                from .architecture_figures import plot_comparison

                result["figures"] = plot_comparison(root, result)
    except ValidationError as exc:
        fields = [".".join(map(str, error["loc"])) or "root" for error in exc.errors(include_input=False)]
        parser.error(f"validation failed at {', '.join(fields)}")
    except (OSError, KeyError, ValueError, yaml.YAMLError) as exc:
        parser.error(str(exc) if not isinstance(exc, yaml.YAMLError) else "could not parse YAML")

    print(json.dumps(result, indent=2))
    if args.command in ("sl3-decisions", "sl3-vector-first"):
        return int(result["valid_requests"] != result["planned_requests"])
    if args.command == "sl3-exhaustive-grid":
        return int(result["status"] != "ok")
    return int(args.command == "sl3-run" and result["valid_assessments"] != result["target_controls"])


if __name__ == "__main__":
    raise SystemExit(main())
