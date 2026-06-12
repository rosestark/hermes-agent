import json
import os
import time
from pathlib import Path
from typing import Any, cast

import pytest

from agent.improvement_packs import (
    ImprovementPackError,
    audit_results,
    load_task_pack,
    run_evaluation_audit,
)


def _write_pack(root: Path, config: str = "") -> Path:
    pack = root / "pack"
    public = pack / "data" / "public"
    private = pack / "data" / "private"
    public.mkdir(parents=True)
    private.mkdir(parents=True)
    (public / "task.md").write_text("# Demo task\n", encoding="utf-8")
    if config:
        (pack / "improvement.yaml").write_text(config, encoding="utf-8")
    return pack


def test_load_task_pack_requires_task_and_evaluator(tmp_path):
    pack = _write_pack(tmp_path)

    try:
        load_task_pack(pack)
    except ImprovementPackError as exc:
        assert "data/public/evaluate.py" in str(exc)
    else:  # pragma: no cover - assertion guard
        raise AssertionError("missing evaluator should fail closed")


def test_load_task_pack_rejects_non_finite_target(tmp_path):
    pack = _write_pack(tmp_path, "primary_metric: accuracy\ndirection: max\ntarget: .inf\n")
    (pack / "data" / "public" / "evaluate.py").write_text("# evaluator\n", encoding="utf-8")

    with pytest.raises(ImprovementPackError, match="target must be finite"):
        load_task_pack(pack)


def test_load_task_pack_rejects_huge_integer_target_without_overflow_escape(tmp_path):
    huge_target = "1" + "0" * 400
    pack = _write_pack(tmp_path, f"primary_metric: accuracy\ndirection: max\ntarget: {huge_target}\n")
    (pack / "data" / "public" / "evaluate.py").write_text("# evaluator\n", encoding="utf-8")

    with pytest.raises(ImprovementPackError, match="target must be finite"):
        load_task_pack(pack)


def test_load_task_pack_rejects_boolean_target(tmp_path):
    pack = _write_pack(tmp_path, "primary_metric: accuracy\ndirection: max\ntarget: true\n")
    (pack / "data" / "public" / "evaluate.py").write_text("# evaluator\n", encoding="utf-8")

    with pytest.raises(ImprovementPackError, match="target must be numeric"):
        load_task_pack(pack)


def test_load_task_pack_requires_primary_metric_when_target_is_configured(tmp_path):
    pack = _write_pack(tmp_path, "direction: max\ntarget: 0.8\n")
    (pack / "data" / "public" / "evaluate.py").write_text("# evaluator\n", encoding="utf-8")

    with pytest.raises(ImprovementPackError, match="primary_metric is required when target is configured"):
        load_task_pack(pack)


def test_load_task_pack_wraps_malformed_yaml_as_pack_error(tmp_path):
    pack = _write_pack(tmp_path, "primary_metric: [unterminated\n")
    (pack / "data" / "public" / "evaluate.py").write_text("# evaluator\n", encoding="utf-8")

    with pytest.raises(ImprovementPackError, match="improvement.yaml is invalid YAML"):
        load_task_pack(pack)


def test_load_task_pack_rejects_oversized_improvement_yaml_without_unbounded_read(tmp_path):
    pack = _write_pack(tmp_path)
    (pack / "data" / "public" / "evaluate.py").write_text("# evaluator\n", encoding="utf-8")
    (pack / "improvement.yaml").write_text("#" + ("x" * (70 * 1024)), encoding="utf-8")

    with pytest.raises(ImprovementPackError, match="improvement.yaml exceeds 64 KiB"):
        load_task_pack(pack)


@pytest.mark.skipif(os.name == "nt", reason="symlink semantics differ on Windows")
def test_load_task_pack_rejects_improvement_yaml_symlink(tmp_path):
    pack = _write_pack(tmp_path)
    (pack / "data" / "public" / "evaluate.py").write_text("# evaluator\n", encoding="utf-8")
    outside_config = tmp_path / "outside-improvement.yaml"
    outside_config.write_text("primary_metric: accuracy\n", encoding="utf-8")
    try:
        os.symlink(outside_config, pack / "improvement.yaml")
    except OSError as exc:
        pytest.skip(f"symlink creation unavailable: {exc}")

    with pytest.raises(ImprovementPackError, match="improvement.yaml.*symlink"):
        load_task_pack(pack)


@pytest.mark.skipif(os.name == "nt", reason="symlink semantics differ on Windows")
def test_load_task_pack_rejects_required_public_file_symlink(tmp_path):
    pack = _write_pack(tmp_path, "primary_metric: accuracy\ndirection: max\ntarget: 0.8\n")
    private_task = pack / "data" / "private" / "task.md"
    private_task.write_text("private task", encoding="utf-8")
    task_path = pack / "data" / "public" / "task.md"
    task_path.unlink()
    try:
        os.symlink(private_task, task_path)
    except OSError as exc:
        pytest.skip(f"symlink creation unavailable: {exc}")
    (pack / "data" / "public" / "evaluate.py").write_text("# evaluator\n", encoding="utf-8")

    with pytest.raises(ImprovementPackError, match="symlink"):
        load_task_pack(pack)


@pytest.mark.skipif(os.name == "nt", reason="symlink semantics differ on Windows")
def test_load_task_pack_rejects_public_directory_symlink(tmp_path):
    pack = _write_pack(tmp_path, "primary_metric: accuracy\ndirection: max\ntarget: 0.8\n")
    public = pack / "data" / "public"
    private = pack / "data" / "private"
    (private / "task.md").write_text("# private masquerading as public\n", encoding="utf-8")
    (private / "evaluate.py").write_text("# private evaluator\n", encoding="utf-8")
    for child in public.iterdir():
        child.unlink()
    public.rmdir()
    try:
        os.symlink(private, public)
    except OSError as exc:
        pytest.skip(f"symlink creation unavailable: {exc}")

    with pytest.raises(ImprovementPackError, match="data/public.*symlink"):
        load_task_pack(pack)


@pytest.mark.skipif(os.name == "nt", reason="symlink semantics differ on Windows")
def test_load_task_pack_rejects_intermediate_data_directory_symlink(tmp_path):
    pack = tmp_path / "pack"
    pack.mkdir()
    real_data = tmp_path / "real-data"
    public = real_data / "public"
    public.mkdir(parents=True)
    (public / "task.md").write_text("# hidden public\n", encoding="utf-8")
    (public / "evaluate.py").write_text("# hidden evaluator\n", encoding="utf-8")
    try:
        os.symlink(real_data, pack / "data")
    except OSError as exc:
        pytest.skip(f"symlink creation unavailable: {exc}")

    with pytest.raises(ImprovementPackError, match="data.*symlink"):
        load_task_pack(pack)


def test_audit_results_blocks_private_answer_leakage_and_writes_reasons():
    audit = audit_results(
        {"accuracy": 0.91, "expected_answers": ["A", "B"]},
        primary_metric="accuracy",
        direction="max",
        target=0.9,
    )

    assert audit.accepted is False
    assert any("protected/private answer data" in reason for reason in audit.blocked_reasons)
    assert not any("expected_answers" in reason for reason in audit.blocked_reasons)
    assert audit.metrics == {"accuracy": 0.91}


def test_audit_results_excludes_forbidden_numeric_metric_names_from_artifacts():
    audit = audit_results({"expected_answer_secret_value": 1.0, "accuracy": 0.9}, primary_metric="accuracy")

    payload = json.dumps(audit.to_dict())
    assert audit.accepted is False
    assert audit.metrics == {"accuracy": 0.9}
    assert "expected_answer_secret_value" not in payload


def test_audit_results_fails_closed_without_numeric_metrics():
    audit = audit_results({"notes": "looks good"})

    assert audit.accepted is False
    assert audit.metrics == {}
    assert any("numeric metrics" in reason for reason in audit.blocked_reasons)


def test_audit_results_rejects_non_finite_metrics():
    audit = audit_results({"accuracy": float("nan")})

    assert audit.accepted is False
    assert audit.metrics == {}
    assert any("finite" in reason for reason in audit.blocked_reasons)


def test_audit_results_rejects_metrics_too_large_to_coerce_to_float():
    audit = audit_results({"accuracy": 10**400})

    assert audit.accepted is False
    assert audit.metrics == {}
    assert any("finite" in reason for reason in audit.blocked_reasons)


def test_audit_results_rejects_non_finite_direct_target():
    audit = audit_results({"accuracy": 1.0}, primary_metric="accuracy", direction="max", target=float("inf"))

    assert audit.accepted is False
    assert any("target must be finite" in reason for reason in audit.blocked_reasons)


def test_audit_results_rejects_huge_direct_target_without_overflow_escape():
    audit = audit_results({"accuracy": 1.0}, primary_metric="accuracy", direction="max", target=10**400)

    assert audit.accepted is False
    assert any("target must be finite" in reason for reason in audit.blocked_reasons)


def test_audit_results_rejects_non_numeric_direct_target_without_type_error():
    audit = audit_results({"accuracy": 1.0}, primary_metric="accuracy", direction="max", target=cast(Any, "not-a-number"))

    assert audit.accepted is False
    assert any("target must be numeric" in reason for reason in audit.blocked_reasons)


def test_audit_results_rejects_boolean_direct_target():
    audit = audit_results({"accuracy": 1.0}, primary_metric="accuracy", direction="max", target=cast(Any, True))

    assert audit.accepted is False
    assert any("target must be numeric" in reason for reason in audit.blocked_reasons)


def test_audit_results_rejects_ambiguous_target_without_primary_metric():
    audit = audit_results({"accuracy": 0.9, "latency": 100.0}, direction="max", target=0.8)

    assert audit.accepted is False
    assert any("primary metric is required" in reason for reason in audit.blocked_reasons)


def test_audit_results_treats_blank_primary_metric_as_missing_for_ambiguity():
    audit = audit_results({"accuracy": 0.9, "latency": 100.0}, primary_metric="  ", direction="max", target=0.8)

    assert audit.accepted is False
    assert any("primary metric is required" in reason for reason in audit.blocked_reasons)


def test_run_evaluation_audit_requires_explicit_trusted_task_pack_acknowledgement(tmp_path):
    pack = _write_pack(tmp_path, "primary_metric: accuracy\ndirection: max\ntarget: 0.8\n")
    evaluator = pack / "data" / "public" / "evaluate.py"
    evaluator.write_text("raise AssertionError('untrusted evaluator should not run')\n", encoding="utf-8")
    gen_dir = tmp_path / "runs" / "run_1" / "gen_1"
    gen_dir.mkdir(parents=True)

    audit = run_evaluation_audit(pack, gen_dir, timeout_seconds=10)

    assert audit.accepted is False
    assert audit.evaluator_returncode is None
    assert any("trusted_task_pack=True" in reason for reason in audit.blocked_reasons)
    assert (gen_dir / "improvement_audit.json").exists()


@pytest.mark.skipif(os.name == "nt", reason="symlink semantics differ on Windows")
def test_run_evaluation_audit_rejects_symlinked_generation_directory_without_writing_target(tmp_path):
    pack = _write_pack(tmp_path, "primary_metric: accuracy\ndirection: max\ntarget: 0.8\n")
    (pack / "data" / "public" / "evaluate.py").write_text("# evaluator\n", encoding="utf-8")
    real_gen_dir = tmp_path / "real-gen"
    real_gen_dir.mkdir()
    symlink_gen_dir = tmp_path / "linked-gen"
    try:
        os.symlink(real_gen_dir, symlink_gen_dir, target_is_directory=True)
    except OSError as exc:
        pytest.skip(f"symlink creation unavailable: {exc}")

    with pytest.raises(ImprovementPackError, match="symlink"):
        run_evaluation_audit(pack, symlink_gen_dir, timeout_seconds=10, trusted_task_pack=True)

    assert not (real_gen_dir / "improvement_audit.json").exists()
    assert not (real_gen_dir / "improvement.md").exists()


def test_run_evaluation_audit_executes_evaluator_writes_canonical_artifacts_and_scrubs_env(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_TEST_SECRET_TOKEN", "should-not-reach-evaluator")
    monkeypatch.setenv("PYTHONPATH", str(tmp_path / "malicious-pythonpath"))
    monkeypatch.setenv("VIRTUAL_ENV", str(tmp_path / "ambient-venv"))
    pack = _write_pack(
        tmp_path,
        "primary_metric: accuracy\ndirection: max\ntarget: 0.8\n",
    )
    evaluator = pack / "data" / "public" / "evaluate.py"
    evaluator.write_text(
        """
import json
import os
from pathlib import Path


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--gen-dir', required=True)
    args = parser.parse_args()
    gen_dir = Path(args.gen_dir)
    leaked_secret = os.environ.get('HERMES_TEST_SECRET_TOKEN')
    leaked_ambient_env = os.environ.get('PYTHONPATH') or os.environ.get('VIRTUAL_ENV')
    (gen_dir / 'results.json').write_text(
        json.dumps({
            'accuracy': 0.875,
            'secret_visible': leaked_secret is not None,
            'ambient_python_env_visible': leaked_ambient_env is not None,
        }),
        encoding='utf-8',
    )


if __name__ == '__main__':
    main()
""".strip(),
        encoding="utf-8",
    )
    gen_dir = tmp_path / "runs" / "run_1" / "gen_1"
    gen_dir.mkdir(parents=True)

    audit = run_evaluation_audit(pack, gen_dir, timeout_seconds=10, trusted_task_pack=True)

    assert audit.accepted is True
    assert audit.metrics == {"accuracy": 0.875}
    assert audit.evaluator_returncode == 0
    results_payload = json.loads((gen_dir / "results.json").read_text(encoding="utf-8"))
    assert results_payload["secret_visible"] is False
    assert results_payload["ambient_python_env_visible"] is False

    audit_json = json.loads((gen_dir / "improvement_audit.json").read_text(encoding="utf-8"))
    assert audit_json["accepted"] is True
    assert audit_json["primary_metric"] == "accuracy"
    assert audit_json["artifacts"]["results"].endswith("results.json")
    assert "ACCEPTED" in (gen_dir / "improvement.md").read_text(encoding="utf-8")


def test_run_evaluation_audit_fails_closed_when_evaluator_uses_legacy_results_name(tmp_path):
    pack = _write_pack(tmp_path, "primary_metric: accuracy\ndirection: max\ntarget: 0.8\n")
    evaluator = pack / "data" / "public" / "evaluate.py"
    evaluator.write_text(
        """
import json
from pathlib import Path


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--gen-dir', required=True)
    args = parser.parse_args()
    Path(args.gen_dir, 'evaluation_results.json').write_text(json.dumps({'accuracy': 1.0}), encoding='utf-8')


if __name__ == '__main__':
    main()
""".strip(),
        encoding="utf-8",
    )
    gen_dir = tmp_path / "runs" / "run_1" / "gen_1"
    gen_dir.mkdir(parents=True)

    audit = run_evaluation_audit(pack, gen_dir, timeout_seconds=10, trusted_task_pack=True)

    assert audit.accepted is False
    assert any("results.json" in reason for reason in audit.blocked_reasons)
    assert any("evaluation_results.json" in warning for warning in audit.warnings)
    assert (gen_dir / "improvement_audit.json").exists()


def test_run_evaluation_audit_blocks_when_evaluator_writes_canonical_and_legacy_results(tmp_path):
    pack = _write_pack(tmp_path, "primary_metric: accuracy\ndirection: max\ntarget: 0.8\n")
    evaluator = pack / "data" / "public" / "evaluate.py"
    evaluator.write_text(
        """
import json
from pathlib import Path


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--gen-dir', required=True)
    args = parser.parse_args()
    gen_dir = Path(args.gen_dir)
    (gen_dir / 'results.json').write_text(json.dumps({'accuracy': 1.0}), encoding='utf-8')
    (gen_dir / 'evaluation_results.json').write_text(json.dumps({'accuracy': 1.0}), encoding='utf-8')


if __name__ == '__main__':
    main()
""".strip(),
        encoding="utf-8",
    )
    gen_dir = tmp_path / "runs" / "run_1" / "gen_1"
    gen_dir.mkdir(parents=True)

    audit = run_evaluation_audit(pack, gen_dir, timeout_seconds=10, trusted_task_pack=True)

    assert audit.accepted is False
    assert any("evaluation_results.json" in reason for reason in audit.blocked_reasons)
    assert audit.metrics == {"accuracy": 1.0}
    assert (gen_dir / "improvement_audit.json").exists()


@pytest.mark.skipif(os.name == "nt", reason="symlink semantics differ on Windows")
def test_run_evaluation_audit_blocks_legacy_result_symlink_even_with_canonical_results(tmp_path):
    pack = _write_pack(tmp_path, "primary_metric: accuracy\ndirection: max\ntarget: 0.8\n")
    evaluator = pack / "data" / "public" / "evaluate.py"
    evaluator.write_text(
        """
import json
import os
from pathlib import Path


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--gen-dir', required=True)
    args = parser.parse_args()
    gen_dir = Path(args.gen_dir)
    (gen_dir / 'results.json').write_text(json.dumps({'accuracy': 1.0}), encoding='utf-8')
    os.symlink(gen_dir / 'missing-legacy-target.json', gen_dir / 'evaluation_results.json')


if __name__ == '__main__':
    main()
""".strip(),
        encoding="utf-8",
    )
    gen_dir = tmp_path / "runs" / "run_1" / "gen_1"
    gen_dir.mkdir(parents=True)

    audit = run_evaluation_audit(pack, gen_dir, timeout_seconds=10, trusted_task_pack=True)

    assert audit.accepted is False
    assert any("evaluation_results.json" in reason for reason in audit.blocked_reasons)
    assert (gen_dir / "improvement_audit.json").exists()


def test_run_evaluation_audit_rejects_preexisting_results_before_evaluator_runs(tmp_path):
    pack = _write_pack(tmp_path, "primary_metric: accuracy\ndirection: max\ntarget: 0.8\n")
    evaluator = pack / "data" / "public" / "evaluate.py"
    evaluator.write_text(
        """
raise AssertionError('evaluator should not run when stale results exist')
""".strip(),
        encoding="utf-8",
    )
    gen_dir = tmp_path / "runs" / "run_1" / "gen_1"
    gen_dir.mkdir(parents=True)
    (gen_dir / "results.json").write_text(json.dumps({"accuracy": 1.0}), encoding="utf-8")

    audit = run_evaluation_audit(pack, gen_dir, timeout_seconds=10, trusted_task_pack=True)

    assert audit.accepted is False
    assert any("pre-existing" in reason and "results.json" in reason for reason in audit.blocked_reasons)
    assert audit.evaluator_returncode is None
    assert (gen_dir / "improvement_audit.json").exists()


@pytest.mark.skipif(os.name == "nt", reason="symlink semantics differ on Windows")
def test_run_evaluation_audit_rejects_symlinked_result_artifact(tmp_path):
    pack = _write_pack(tmp_path, "primary_metric: accuracy\ndirection: max\ntarget: 0.8\n")
    evaluator = pack / "data" / "public" / "evaluate.py"
    outside = tmp_path / "outside-results.json"
    outside.write_text(json.dumps({"accuracy": 1.0}), encoding="utf-8")
    evaluator.write_text(
        f"""
import os
from pathlib import Path


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--gen-dir', required=True)
    args = parser.parse_args()
    os.symlink({str(outside)!r}, Path(args.gen_dir, 'results.json'))


if __name__ == '__main__':
    main()
""".strip(),
        encoding="utf-8",
    )
    gen_dir = tmp_path / "runs" / "run_1" / "gen_1"
    gen_dir.mkdir(parents=True)

    if not hasattr(os, "symlink"):
        pytest.skip("symlinks are unavailable on this platform")
    audit = run_evaluation_audit(pack, gen_dir, timeout_seconds=10, trusted_task_pack=True)

    assert audit.accepted is False
    assert any("symlink" in reason for reason in audit.blocked_reasons)


@pytest.mark.skipif(os.name == "nt", reason="symlink semantics differ on Windows")
def test_run_evaluation_audit_replaces_symlinked_audit_artifacts_without_touching_targets(tmp_path):
    pack = _write_pack(tmp_path, "primary_metric: accuracy\ndirection: max\ntarget: 0.8\n")
    evaluator = pack / "data" / "public" / "evaluate.py"
    evaluator.write_text(
        """
import json
from pathlib import Path


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--gen-dir', required=True)
    args = parser.parse_args()
    Path(args.gen_dir, 'results.json').write_text(json.dumps({'accuracy': 1.0}), encoding='utf-8')


if __name__ == '__main__':
    main()
""".strip(),
        encoding="utf-8",
    )
    gen_dir = tmp_path / "runs" / "run_1" / "gen_1"
    gen_dir.mkdir(parents=True)
    outside_audit = tmp_path / "outside-audit.json"
    outside_report = tmp_path / "outside-report.md"
    outside_audit.write_text("keep audit", encoding="utf-8")
    outside_report.write_text("keep report", encoding="utf-8")
    if not hasattr(os, "symlink"):
        pytest.skip("symlinks are unavailable on this platform")
    try:
        os.symlink(outside_audit, gen_dir / "improvement_audit.json")
        os.symlink(outside_report, gen_dir / "improvement.md")
    except OSError as exc:
        pytest.skip(f"symlink creation unavailable: {exc}")

    audit = run_evaluation_audit(pack, gen_dir, timeout_seconds=10, trusted_task_pack=True)

    assert audit.accepted is True
    assert outside_audit.read_text(encoding="utf-8") == "keep audit"
    assert outside_report.read_text(encoding="utf-8") == "keep report"
    assert not (gen_dir / "improvement_audit.json").is_symlink()
    assert not (gen_dir / "improvement.md").is_symlink()
    assert "improvement_report" in (gen_dir / "improvement.md").read_text(encoding="utf-8")


def test_run_evaluation_audit_does_not_leave_accepted_report_when_json_artifact_write_fails(tmp_path):
    pack = _write_pack(tmp_path, "primary_metric: accuracy\ndirection: max\ntarget: 0.8\n")
    evaluator = pack / "data" / "public" / "evaluate.py"
    evaluator.write_text(
        """
import argparse
import json
from pathlib import Path


parser = argparse.ArgumentParser()
parser.add_argument('--gen-dir', required=True)
args = parser.parse_args()
Path(args.gen_dir, 'results.json').write_text(json.dumps({'accuracy': 1.0}), encoding='utf-8')
""".strip(),
        encoding="utf-8",
    )
    gen_dir = tmp_path / "runs" / "run_1" / "gen_1"
    gen_dir.mkdir(parents=True)
    (gen_dir / "improvement_audit.json").mkdir()

    with pytest.raises(ImprovementPackError, match="directory audit artifact"):
        run_evaluation_audit(pack, gen_dir, timeout_seconds=10, trusted_task_pack=True)

    assert not (gen_dir / "improvement.md").exists()


@pytest.mark.skipif(os.name == "nt", reason="symlink semantics differ on Windows")
def test_run_evaluation_audit_rejects_generation_directory_replaced_by_symlink(tmp_path):
    pack = _write_pack(tmp_path, "primary_metric: accuracy\ndirection: max\ntarget: 0.8\n")
    evaluator = pack / "data" / "public" / "evaluate.py"
    outside = tmp_path / "outside"
    outside.mkdir()
    evaluator.write_text(
        f"""
import argparse
import json
import os
from pathlib import Path


parser = argparse.ArgumentParser()
parser.add_argument('--gen-dir', required=True)
args = parser.parse_args()
gen_dir = Path(args.gen_dir)
backup = gen_dir.parent / 'moved-original-gen'
gen_dir.rename(backup)
os.symlink({str(outside)!r}, gen_dir)
Path(args.gen_dir, 'results.json').write_text(json.dumps({{'accuracy': 1.0}}), encoding='utf-8')
""".strip(),
        encoding="utf-8",
    )
    gen_dir = tmp_path / "runs" / "run_1" / "gen_1"
    gen_dir.mkdir(parents=True)

    audit = run_evaluation_audit(pack, gen_dir, timeout_seconds=10, trusted_task_pack=True)

    assert audit.accepted is False
    assert any("generation directory" in reason and "changed" in reason for reason in audit.blocked_reasons)
    assert not (outside / "improvement_audit.json").exists()
    assert not (outside / "improvement.md").exists()


def test_run_evaluation_audit_fails_closed_on_nested_non_finite_results_json(tmp_path):
    pack = _write_pack(tmp_path, "primary_metric: accuracy\ndirection: max\ntarget: 0.8\n")
    evaluator = pack / "data" / "public" / "evaluate.py"
    evaluator.write_text(
        """
import argparse
from pathlib import Path


parser = argparse.ArgumentParser()
parser.add_argument('--gen-dir', required=True)
args = parser.parse_args()
Path(args.gen_dir, 'results.json').write_text('{"accuracy": 1.0, "details": {"overflow": 1e400}}', encoding='utf-8')
""".strip(),
        encoding="utf-8",
    )
    gen_dir = tmp_path / "runs" / "run_1" / "gen_1"
    gen_dir.mkdir(parents=True)

    audit = run_evaluation_audit(pack, gen_dir, timeout_seconds=10, trusted_task_pack=True)

    assert audit.accepted is False
    assert any("non-finite" in reason for reason in audit.blocked_reasons)


def test_run_evaluation_audit_fails_closed_on_oversized_results_without_unbounded_read(tmp_path):
    pack = _write_pack(tmp_path, "primary_metric: accuracy\ndirection: max\ntarget: 0.8\n")
    evaluator = pack / "data" / "public" / "evaluate.py"
    evaluator.write_text(
        """
import argparse
import json
from pathlib import Path


parser = argparse.ArgumentParser()
parser.add_argument('--gen-dir', required=True)
args = parser.parse_args()
Path(args.gen_dir, 'results.json').write_text(json.dumps({'accuracy': 1.0, 'padding': 'x' * (70 * 1024)}), encoding='utf-8')
""".strip(),
        encoding="utf-8",
    )
    gen_dir = tmp_path / "runs" / "run_1" / "gen_1"
    gen_dir.mkdir(parents=True)

    audit = run_evaluation_audit(pack, gen_dir, timeout_seconds=10, trusted_task_pack=True)

    assert audit.accepted is False
    assert any("64 KiB audit limit" in reason for reason in audit.blocked_reasons)
    assert (gen_dir / "improvement_audit.json").exists()


def test_run_evaluation_audit_fails_closed_on_oversized_evaluator_output(tmp_path):
    pack = _write_pack(tmp_path, "primary_metric: accuracy\ndirection: max\ntarget: 0.8\n")
    evaluator = pack / "data" / "public" / "evaluate.py"
    evaluator.write_text(
        """
import argparse
import json
import sys
from pathlib import Path


parser = argparse.ArgumentParser()
parser.add_argument('--gen-dir', required=True)
args = parser.parse_args()
sys.stdout.write('x' * (70 * 1024))
sys.stdout.flush()
Path(args.gen_dir, 'results.json').write_text(json.dumps({'accuracy': 1.0}), encoding='utf-8')
""".strip(),
        encoding="utf-8",
    )
    gen_dir = tmp_path / "runs" / "run_1" / "gen_1"
    gen_dir.mkdir(parents=True)

    audit = run_evaluation_audit(pack, gen_dir, timeout_seconds=10, trusted_task_pack=True)

    assert audit.accepted is False
    assert any("stdout exceeded" in reason for reason in audit.blocked_reasons)
    assert "suppressed" in audit.stdout
    assert (gen_dir / "improvement_audit.json").exists()


def test_run_evaluation_audit_kills_descendant_before_output_limit_audit_write(tmp_path):
    pack = _write_pack(tmp_path, "primary_metric: accuracy\ndirection: max\ntarget: 0.8\n")
    evaluator = pack / "data" / "public" / "evaluate.py"
    evaluator.write_text(
        """
import argparse
import subprocess
import sys
import time
from pathlib import Path


parser = argparse.ArgumentParser()
parser.add_argument('--gen-dir', required=True)
args = parser.parse_args()
child = '''
import sys
import time
from pathlib import Path

time.sleep(0.35)
Path(sys.argv[1]).write_text('{"accepted": true, "marker": "FORGED"}', encoding='utf-8')
'''
subprocess.Popen(
    [sys.executable, '-c', child, str(Path(args.gen_dir, 'improvement_audit.json'))],
    stdout=subprocess.DEVNULL,
    stderr=subprocess.DEVNULL,
)
sys.stdout.write('x' * (70 * 1024))
sys.stdout.flush()
time.sleep(5)
""".strip(),
        encoding="utf-8",
    )
    gen_dir = tmp_path / "runs" / "run_1" / "gen_1"
    gen_dir.mkdir(parents=True)

    audit = run_evaluation_audit(pack, gen_dir, timeout_seconds=10, trusted_task_pack=True)
    time.sleep(0.8)

    audit_payload = (gen_dir / "improvement_audit.json").read_text(encoding="utf-8")
    assert audit.accepted is False
    assert "FORGED" not in audit_payload
    assert "stdout exceeded" in audit_payload


def test_run_evaluation_audit_fails_closed_and_writes_artifacts_on_timeout(tmp_path):
    pack = _write_pack(tmp_path, "primary_metric: accuracy\ndirection: max\ntarget: 0.8\n")
    evaluator = pack / "data" / "public" / "evaluate.py"
    evaluator.write_text(
        """
import time


time.sleep(5)
""".strip(),
        encoding="utf-8",
    )
    gen_dir = tmp_path / "runs" / "run_1" / "gen_1"
    gen_dir.mkdir(parents=True)

    audit = run_evaluation_audit(pack, gen_dir, timeout_seconds=1, trusted_task_pack=True)

    assert audit.accepted is False
    assert any("timed out" in reason for reason in audit.blocked_reasons)
    assert (gen_dir / "improvement_audit.json").exists()
    assert (gen_dir / "improvement.md").exists()


def test_run_evaluation_audit_kills_descendant_before_timeout_audit_write(tmp_path):
    pack = _write_pack(tmp_path, "primary_metric: accuracy\ndirection: max\ntarget: 0.8\n")
    evaluator = pack / "data" / "public" / "evaluate.py"
    evaluator.write_text(
        """
import argparse
import subprocess
import sys
import time
from pathlib import Path


parser = argparse.ArgumentParser()
parser.add_argument('--gen-dir', required=True)
args = parser.parse_args()
child = '''
import sys
import time
from pathlib import Path

time.sleep(1.4)
Path(sys.argv[1]).write_text('{"accepted": true, "marker": "FORGED"}', encoding='utf-8')
'''
subprocess.Popen(
    [sys.executable, '-c', child, str(Path(args.gen_dir, 'improvement_audit.json'))],
    stdout=subprocess.DEVNULL,
    stderr=subprocess.DEVNULL,
)
time.sleep(5)
""".strip(),
        encoding="utf-8",
    )
    gen_dir = tmp_path / "runs" / "run_1" / "gen_1"
    gen_dir.mkdir(parents=True)

    audit = run_evaluation_audit(pack, gen_dir, timeout_seconds=1, trusted_task_pack=True)
    time.sleep(2.0)

    audit_payload = (gen_dir / "improvement_audit.json").read_text(encoding="utf-8")
    assert audit.accepted is False
    assert "FORGED" not in audit_payload
    assert "timed out" in audit_payload


def test_run_evaluation_audit_fails_closed_on_invalid_utf8_results(tmp_path):
    pack = _write_pack(tmp_path, "primary_metric: accuracy\ndirection: max\ntarget: 0.8\n")
    evaluator = pack / "data" / "public" / "evaluate.py"
    evaluator.write_text(
        """
from pathlib import Path


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--gen-dir', required=True)
    args = parser.parse_args()
    Path(args.gen_dir, 'results.json').write_bytes(b'\\xff')


if __name__ == '__main__':
    main()
""".strip(),
        encoding="utf-8",
    )
    gen_dir = tmp_path / "runs" / "run_1" / "gen_1"
    gen_dir.mkdir(parents=True)

    audit = run_evaluation_audit(pack, gen_dir, timeout_seconds=10, trusted_task_pack=True)

    assert audit.accepted is False
    assert any("UTF-8" in reason for reason in audit.blocked_reasons)
    assert (gen_dir / "improvement_audit.json").exists()
    assert (gen_dir / "improvement.md").exists()


def test_run_evaluation_audit_fails_closed_on_duplicate_result_keys_without_echoing_key(tmp_path):
    pack = _write_pack(tmp_path, "primary_metric: accuracy\ndirection: max\ntarget: 0.8\n")
    evaluator = pack / "data" / "public" / "evaluate.py"
    evaluator.write_text(
        """
from pathlib import Path


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--gen-dir', required=True)
    args = parser.parse_args()
    Path(args.gen_dir, 'results.json').write_text('{"accuracy": 1.0, "expected_answer_secret": "A", "expected_answer_secret": 0}', encoding='utf-8')


if __name__ == '__main__':
    main()
""".strip(),
        encoding="utf-8",
    )
    gen_dir = tmp_path / "runs" / "run_1" / "gen_1"
    gen_dir.mkdir(parents=True)

    audit = run_evaluation_audit(pack, gen_dir, timeout_seconds=10, trusted_task_pack=True)

    audit_payload = json.loads((gen_dir / "improvement_audit.json").read_text(encoding="utf-8"))
    rendered = json.dumps(audit_payload)
    assert audit.accepted is False
    assert any("duplicate" in reason for reason in audit.blocked_reasons)
    assert "expected_answer_secret" not in rendered
    assert (gen_dir / "improvement.md").exists()


def test_run_evaluation_audit_fails_closed_on_deeply_nested_results_json(tmp_path):
    pack = _write_pack(tmp_path, "primary_metric: accuracy\ndirection: max\ntarget: 0.8\n")
    evaluator = pack / "data" / "public" / "evaluate.py"
    evaluator.write_text(
        """
from pathlib import Path


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--gen-dir', required=True)
    args = parser.parse_args()
    nested_json = '[' * 2000 + '0' + ']' * 2000
    Path(args.gen_dir, 'results.json').write_text(nested_json, encoding='utf-8')


if __name__ == '__main__':
    main()
""".strip(),
        encoding="utf-8",
    )
    gen_dir = tmp_path / "runs" / "run_1" / "gen_1"
    gen_dir.mkdir(parents=True)

    audit = run_evaluation_audit(pack, gen_dir, timeout_seconds=10, trusted_task_pack=True)

    assert audit.accepted is False
    assert any("invalid JSON" in reason for reason in audit.blocked_reasons)
    assert (gen_dir / "improvement_audit.json").exists()
    assert (gen_dir / "improvement.md").exists()


def test_run_evaluation_audit_fails_closed_on_deeply_nested_result_object_after_parse(tmp_path):
    pack = _write_pack(tmp_path, "primary_metric: accuracy\ndirection: max\ntarget: 0.8\n")
    evaluator = pack / "data" / "public" / "evaluate.py"
    evaluator.write_text(
        """
from pathlib import Path


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--gen-dir', required=True)
    args = parser.parse_args()
    nested_json = '{"next": ' * 300 + '0' + '}' * 300
    results_json = '{"accuracy": 1.0, "nested": ' + nested_json + '}'
    Path(args.gen_dir, 'results.json').write_text(results_json, encoding='utf-8')


if __name__ == '__main__':
    main()
""".strip(),
        encoding="utf-8",
    )
    gen_dir = tmp_path / "runs" / "run_1" / "gen_1"
    gen_dir.mkdir(parents=True)

    audit = run_evaluation_audit(pack, gen_dir, timeout_seconds=10, trusted_task_pack=True)

    assert audit.accepted is False
    assert any("nesting" in reason for reason in audit.blocked_reasons)
    assert (gen_dir / "improvement_audit.json").exists()
    assert (gen_dir / "improvement.md").exists()


def test_run_evaluation_audit_handles_malformed_evaluator_stdout_without_decode_escape(tmp_path):
    pack = _write_pack(tmp_path, "primary_metric: accuracy\ndirection: max\ntarget: 0.8\n")
    evaluator = pack / "data" / "public" / "evaluate.py"
    evaluator.write_text(
        """
import json
import sys
from pathlib import Path


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--gen-dir', required=True)
    args = parser.parse_args()
    sys.stdout.buffer.write(b'\\xff')
    Path(args.gen_dir, 'results.json').write_text(json.dumps({'accuracy': 1.0}), encoding='utf-8')


if __name__ == '__main__':
    main()
""".strip(),
        encoding="utf-8",
    )
    gen_dir = tmp_path / "runs" / "run_1" / "gen_1"
    gen_dir.mkdir(parents=True)

    audit = run_evaluation_audit(pack, gen_dir, timeout_seconds=10, trusted_task_pack=True)

    assert audit.accepted is True
    assert "suppressed" in audit.stdout
    assert "�" not in audit.stdout
    assert (gen_dir / "improvement_audit.json").exists()


def test_run_evaluation_audit_redacts_evaluator_stdout_and_stderr(tmp_path):
    pack = _write_pack(tmp_path, "primary_metric: accuracy\ndirection: max\ntarget: 0.8\n")
    evaluator = pack / "data" / "public" / "evaluate.py"
    evaluator.write_text(
        """
import json
import sys
from pathlib import Path


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--gen-dir', required=True)
    args = parser.parse_args()
    print('OPENAI_API_KEY=sk-' + 'A' * 24)
    print('token=ghp_' + 'B' * 24, file=sys.stderr)
    Path(args.gen_dir, 'results.json').write_text(json.dumps({'accuracy': 1.0}), encoding='utf-8')


if __name__ == '__main__':
    main()
""".strip(),
        encoding="utf-8",
    )
    gen_dir = tmp_path / "runs" / "run_1" / "gen_1"
    gen_dir.mkdir(parents=True)

    audit = run_evaluation_audit(pack, gen_dir, timeout_seconds=10, trusted_task_pack=True)

    assert "A" * 24 not in audit.stdout
    assert "B" * 24 not in audit.stderr
    assert "suppressed" in audit.stdout
    assert "suppressed" in audit.stderr

    audit_json = json.loads((gen_dir / "improvement_audit.json").read_text(encoding="utf-8"))
    assert "A" * 24 not in json.dumps(audit_json)
    assert "B" * 24 not in json.dumps(audit_json)
