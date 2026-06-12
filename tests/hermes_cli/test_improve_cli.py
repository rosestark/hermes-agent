import argparse
import json
from pathlib import Path

from hermes_cli.improve import register_improve_parser


def test_improve_is_registered_as_builtin_subcommand():
    from hermes_cli.main import _BUILTIN_SUBCOMMANDS

    assert "improve" in _BUILTIN_SUBCOMMANDS


def _write_pack(root: Path) -> tuple[Path, Path]:
    pack = root / "pack"
    public = pack / "data" / "public"
    public.mkdir(parents=True)
    (public / "task.md").write_text("# CLI task\n", encoding="utf-8")
    (pack / "improvement.yaml").write_text("primary_metric: score\ndirection: max\ntarget: 2\n", encoding="utf-8")
    (public / "evaluate.py").write_text(
        """
import json
from pathlib import Path


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--gen-dir', required=True)
    args = parser.parse_args()
    Path(args.gen_dir, 'results.json').write_text(json.dumps({'score': 3}), encoding='utf-8')


if __name__ == '__main__':
    main()
""".strip(),
        encoding="utf-8",
    )
    gen_dir = root / "runs" / "run_1" / "gen_1"
    gen_dir.mkdir(parents=True)
    return pack, gen_dir


def test_improve_audit_parser_runs_evaluator_and_prints_json(tmp_path, capsys):
    pack, gen_dir = _write_pack(tmp_path)
    parser = argparse.ArgumentParser()
    subparsers = parser.add_subparsers(dest="command")
    register_improve_parser(subparsers)

    args = parser.parse_args([
        "improve",
        "audit",
        "--task-pack",
        str(pack),
        "--gen-dir",
        str(gen_dir),
        "--trusted-task-pack",
        "--json",
    ])

    exit_code = args.func(args)

    assert exit_code == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["accepted"] is True
    assert payload["metrics"] == {"score": 3.0}
    assert (gen_dir / "improvement_audit.json").exists()


def test_improve_audit_parser_returns_nonzero_without_trusted_task_pack_acknowledgement(tmp_path, capsys):
    pack, gen_dir = _write_pack(tmp_path)
    parser = argparse.ArgumentParser()
    subparsers = parser.add_subparsers(dest="command")
    register_improve_parser(subparsers)

    args = parser.parse_args([
        "improve",
        "audit",
        "--task-pack",
        str(pack),
        "--gen-dir",
        str(gen_dir),
        "--json",
    ])

    exit_code = args.func(args)

    assert exit_code == 1
    payload = json.loads(capsys.readouterr().out)
    assert payload["accepted"] is False
    assert "trusted_task_pack=True" in payload["blocked_reasons"][0]


def test_improve_audit_parser_returns_nonzero_for_blocked_audit(tmp_path, capsys):
    pack, gen_dir = _write_pack(tmp_path)
    # Force target miss without touching evaluator code.
    (pack / "improvement.yaml").write_text("primary_metric: score\ndirection: max\ntarget: 4\n", encoding="utf-8")
    parser = argparse.ArgumentParser()
    subparsers = parser.add_subparsers(dest="command")
    register_improve_parser(subparsers)

    args = parser.parse_args([
        "improve",
        "audit",
        "--task-pack",
        str(pack),
        "--gen-dir",
        str(gen_dir),
        "--trusted-task-pack",
        "--json",
    ])

    exit_code = args.func(args)

    assert exit_code == 1
    payload = json.loads(capsys.readouterr().out)
    assert payload["accepted"] is False
    assert "did not meet target" in payload["blocked_reasons"][0]


def test_improve_audit_parser_can_exit_for_top_level_cli_dispatch(tmp_path, capsys):
    pack, gen_dir = _write_pack(tmp_path)
    (pack / "improvement.yaml").write_text("primary_metric: score\ndirection: max\ntarget: 4\n", encoding="utf-8")
    parser = argparse.ArgumentParser()
    subparsers = parser.add_subparsers(dest="command")
    register_improve_parser(subparsers, exit_on_completion=True)

    args = parser.parse_args([
        "improve",
        "audit",
        "--task-pack",
        str(pack),
        "--gen-dir",
        str(gen_dir),
        "--trusted-task-pack",
        "--json",
    ])

    try:
        args.func(args)
    except SystemExit as exc:
        assert exc.code == 1
    else:  # pragma: no cover - assertion guard
        raise AssertionError("top-level CLI dispatch should raise SystemExit with audit code")
    assert json.loads(capsys.readouterr().out)["accepted"] is False
