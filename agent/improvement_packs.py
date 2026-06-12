"""Verifier-backed improvement task packs.

This module captures the safest, immediately useful part of SIA-style
self-improvement: deterministic task packs, canonical evaluator artifacts, and
an audit gate that fails closed before an autonomous improvement is trusted.
"""

from __future__ import annotations

import json
import math
import os
import re
import signal
import stat
import subprocess
import sys
import tempfile
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

try:
    import yaml
except Exception:  # pragma: no cover - PyYAML is a core dependency in packaged Hermes
    yaml = None  # type: ignore[assignment]


class ImprovementPackError(ValueError):
    """Raised when an improvement task pack is malformed or unsafe."""


@dataclass(frozen=True)
class TaskPack:
    """Resolved verifier-backed task pack paths and audit policy."""

    root: Path
    task_path: Path
    evaluator_path: Path
    primary_metric: str | None = None
    direction: str = "max"
    target: float | None = None


@dataclass
class ImprovementAudit:
    """Machine-readable audit result for one evaluated generation."""

    accepted: bool
    blocked_reasons: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    metrics: dict[str, float] = field(default_factory=dict)
    primary_metric: str | None = None
    primary_value: float | None = None
    direction: str = "max"
    target: float | None = None
    evaluator_returncode: int | None = None
    artifacts: dict[str, str] = field(default_factory=dict)
    stdout: str = ""
    stderr: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class _DirectoryIdentity:
    """Pinned identity for the originally requested generation directory."""

    path: Path
    resolved_path: Path
    device: int
    inode: int


@dataclass(frozen=True)
class _EvaluatorRun:
    """Bounded evaluator process result."""

    returncode: int | None
    stdout: bytes
    stderr: bytes
    timed_out: bool = False
    output_limit_exceeded: bool = False
    output_limit_streams: tuple[str, ...] = ()


_FORBIDDEN_RESULT_KEY_FRAGMENTS = (
    "answer",
    "expected",
    "ground_truth",
    "groundtruth",
    "solution",
    "private",
    "gold",
)
_MAX_RESULT_NESTING_DEPTH = 256
_MAX_RESULTS_BYTES = 64 * 1024
_MAX_CONFIG_BYTES = 64 * 1024
_MAX_EVALUATOR_OUTPUT_BYTES = 64 * 1024
_SECRET_ENV_FRAGMENTS = ("SECRET", "TOKEN", "PASSWORD", "PASSWD", "API_KEY", "AUTH", "CREDENTIAL")
_ALLOWED_ENV_KEYS = {
    "PATH",
    "LANG",
    "LC_ALL",
    "TMPDIR",
    "TEMP",
    "TMP",
    "SYSTEMROOT",
    "WINDIR",
    "COMSPEC",
}


def _resolve_existing_dir(path: str | os.PathLike[str], label: str, *, reject_symlink: bool = False) -> Path:
    expanded = Path(path).expanduser()
    if reject_symlink:
        try:
            path_stat = expanded.lstat()
        except FileNotFoundError:
            path_stat = None
        if path_stat is not None and stat.S_ISLNK(path_stat.st_mode):
            raise ImprovementPackError(f"{label} must not be a symlink: {expanded}")
    resolved = expanded.resolve()
    if not resolved.exists() or not resolved.is_dir():
        raise ImprovementPackError(f"{label} does not exist or is not a directory: {resolved}")
    return resolved


def _directory_component_problem(path: Path, label: str) -> str | None:
    try:
        path_stat = path.lstat()
    except FileNotFoundError:
        return f"{label} does not exist: {path.name}"
    if stat.S_ISLNK(path_stat.st_mode):
        return f"{label} must be a directory, not a symlink: {path.name}"
    if not stat.S_ISDIR(path_stat.st_mode):
        return f"{label} must be a directory: {path.name}"
    return None


def _capture_directory_identity(path: Path) -> _DirectoryIdentity:
    try:
        path_stat = path.lstat()
    except FileNotFoundError as exc:
        raise ImprovementPackError(f"generation directory does not exist: {path}") from exc
    if stat.S_ISLNK(path_stat.st_mode):
        raise ImprovementPackError(f"generation directory must not be a symlink: {path}")
    if not stat.S_ISDIR(path_stat.st_mode):
        raise ImprovementPackError(f"generation directory is not a directory: {path}")
    return _DirectoryIdentity(
        path=path,
        resolved_path=path.resolve(),
        device=path_stat.st_dev,
        inode=path_stat.st_ino,
    )


def _directory_identity_problem(identity: _DirectoryIdentity) -> str | None:
    try:
        current_stat = identity.path.lstat()
    except FileNotFoundError:
        return "generation directory changed during evaluation: directory was removed"
    if stat.S_ISLNK(current_stat.st_mode):
        return "generation directory changed during evaluation: directory became a symlink"
    if not stat.S_ISDIR(current_stat.st_mode):
        return "generation directory changed during evaluation: path is no longer a directory"
    if current_stat.st_dev != identity.device or current_stat.st_ino != identity.inode:
        return "generation directory changed during evaluation: directory identity changed"
    try:
        if identity.path.resolve() != identity.resolved_path:
            return "generation directory changed during evaluation: resolved path changed"
    except OSError as exc:
        return f"generation directory changed during evaluation: could not resolve directory: {exc}"
    return None


def _ensure_directory_identity(identity: _DirectoryIdentity) -> None:
    problem = _directory_identity_problem(identity)
    if problem:
        raise ImprovementPackError(problem)


def _load_yaml_mapping(path: Path) -> dict[str, Any]:
    try:
        file_stat = path.lstat()
    except FileNotFoundError:
        return {}
    if stat.S_ISLNK(file_stat.st_mode):
        raise ImprovementPackError("improvement.yaml must be a regular file, not a symlink")
    if not stat.S_ISREG(file_stat.st_mode):
        raise ImprovementPackError("improvement.yaml must be a regular file")
    if file_stat.st_size > _MAX_CONFIG_BYTES:
        raise ImprovementPackError(f"improvement.yaml exceeds {_MAX_CONFIG_BYTES // 1024} KiB audit limit")
    if yaml is None:
        raise ImprovementPackError("improvement.yaml requires PyYAML, but yaml could not be imported")

    flags = os.O_RDONLY
    if hasattr(os, "O_NOFOLLOW"):
        flags |= os.O_NOFOLLOW
    try:
        fd = os.open(path, flags)
    except OSError as exc:
        raise ImprovementPackError(f"could not open improvement.yaml: {exc}") from exc
    try:
        opened_stat = os.fstat(fd)
        if not stat.S_ISREG(opened_stat.st_mode):
            raise ImprovementPackError("improvement.yaml must be a regular file")
        if opened_stat.st_size > _MAX_CONFIG_BYTES:
            raise ImprovementPackError(f"improvement.yaml exceeds {_MAX_CONFIG_BYTES // 1024} KiB audit limit")
        raw_bytes = os.read(fd, _MAX_CONFIG_BYTES + 1)
        if len(raw_bytes) > _MAX_CONFIG_BYTES:
            raise ImprovementPackError(f"improvement.yaml exceeds {_MAX_CONFIG_BYTES // 1024} KiB audit limit")
    except OSError as exc:
        raise ImprovementPackError(f"could not read improvement.yaml: {exc}") from exc
    finally:
        os.close(fd)

    try:
        raw_text = raw_bytes.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise ImprovementPackError(f"improvement.yaml is not valid UTF-8: {exc}") from exc
    try:
        raw = yaml.safe_load(raw_text)
    except Exception as exc:
        if yaml is not None and isinstance(exc, getattr(yaml, "YAMLError", ())):
            raise ImprovementPackError(f"improvement.yaml is invalid YAML: {exc}") from exc
        raise
    if raw is None:
        return {}
    if not isinstance(raw, dict):
        raise ImprovementPackError(f"improvement.yaml must contain a mapping: {path}")
    return raw


def _coerce_optional_float(value: Any, field_name: str) -> float | None:
    if value is None or value == "":
        return None
    if isinstance(value, bool):
        raise ImprovementPackError(f"{field_name} must be numeric when provided")
    try:
        numeric_value = float(value)
    except (TypeError, ValueError) as exc:
        raise ImprovementPackError(f"{field_name} must be numeric when provided") from exc
    except OverflowError as exc:
        raise ImprovementPackError(f"{field_name} must be finite when provided") from exc
    if not math.isfinite(numeric_value):
        raise ImprovementPackError(f"{field_name} must be finite when provided")
    return numeric_value


def load_task_pack(path: str | os.PathLike[str]) -> TaskPack:
    """Load and validate a verifier-backed improvement task pack.

    Required layout intentionally mirrors the SIA-style contract while staying
    small enough for Hermes workflows to adopt incrementally:

    - ``data/public/task.md``: task description visible to agents
    - ``data/public/evaluate.py``: deterministic evaluator accepting ``--gen-dir``
    - optional ``improvement.yaml``: ``primary_metric``, ``direction``, ``target``
    """

    root = _resolve_existing_dir(path, "task pack", reject_symlink=True)
    data_dir = root / "data"
    public_dir = data_dir / "public"
    task_path = public_dir / "task.md"
    evaluator_path = public_dir / "evaluate.py"
    required_files = ((task_path, "data/public/task.md"), (evaluator_path, "data/public/evaluate.py"))
    problems: list[str] = []
    for component_path, component_label in ((data_dir, "data"), (public_dir, "data/public")):
        problem = _directory_component_problem(component_path, component_label)
        if problem:
            problems.append(problem)
    public_root = public_dir.resolve()
    for required_path, relative_label in required_files:
        problem = _regular_file_problem(required_path, relative_label)
        if problem:
            problems.append(problem)
            continue
        try:
            required_path.resolve().relative_to(public_root)
        except ValueError:
            problems.append(f"{relative_label} resolves outside data/public")
    if problems:
        raise ImprovementPackError("task pack has unsafe or missing required file(s): " + "; ".join(problems))

    config = _load_yaml_mapping(root / "improvement.yaml")
    direction = str(config.get("direction", "max")).strip().lower() or "max"
    if direction not in {"max", "min"}:
        raise ImprovementPackError("improvement.yaml direction must be 'max' or 'min'")

    primary_metric = config.get("primary_metric")
    primary_metric = str(primary_metric).strip() if primary_metric is not None else None
    target = _coerce_optional_float(config.get("target"), "target")
    if target is not None and not primary_metric:
        raise ImprovementPackError("improvement.yaml primary_metric is required when target is configured")
    return TaskPack(
        root=root,
        task_path=task_path,
        evaluator_path=evaluator_path,
        primary_metric=primary_metric or None,
        direction=direction,
        target=target,
    )


def _normalise_key(key: str) -> str:
    return re.sub(r"[^a-z0-9_]+", "_", key.lower())


def _is_forbidden_result_key(key: object) -> bool:
    normalised = _normalise_key(str(key))
    return any(fragment in normalised for fragment in _FORBIDDEN_RESULT_KEY_FRAGMENTS)


class _DuplicateResultKeyError(ValueError):
    pass


def _reject_duplicate_object_pairs(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    parsed: dict[str, Any] = {}
    seen: set[str] = set()
    for key, value in pairs:
        if key in seen:
            raise _DuplicateResultKeyError("results.json contains duplicate object keys")
        seen.add(key)
        parsed[key] = value
    return parsed


def _find_forbidden_result_keys(value: Any) -> tuple[int, bool]:
    findings = 0
    nesting_exceeded = False
    stack: list[tuple[Any, str, int]] = [(value, "", 0)]
    while stack:
        current, prefix, depth = stack.pop()
        if depth > _MAX_RESULT_NESTING_DEPTH:
            nesting_exceeded = True
            continue
        if isinstance(current, dict):
            children: list[tuple[Any, str, int]] = []
            for raw_key, child in current.items():
                key = str(raw_key)
                path = f"{prefix}.{key}" if prefix else key
                if _is_forbidden_result_key(raw_key):
                    findings += 1
                children.append((child, path, depth + 1))
            stack.extend(reversed(children))
        elif isinstance(current, list):
            children = [
                (child, f"{prefix}[{idx}]" if prefix else f"[{idx}]", depth + 1)
                for idx, child in enumerate(current)
            ]
            stack.extend(reversed(children))
    return findings, nesting_exceeded


def _count_non_finite_numbers(value: Any) -> tuple[int, bool]:
    findings = 0
    nesting_exceeded = False
    stack: list[tuple[Any, int]] = [(value, 0)]
    while stack:
        current, depth = stack.pop()
        if depth > _MAX_RESULT_NESTING_DEPTH:
            nesting_exceeded = True
            continue
        if isinstance(current, bool):
            continue
        if isinstance(current, int | float):
            try:
                finite = math.isfinite(float(current))
            except (OverflowError, ValueError):
                finite = False
            if not finite:
                findings += 1
        elif isinstance(current, dict):
            stack.extend((child, depth + 1) for child in current.values())
        elif isinstance(current, list):
            stack.extend((child, depth + 1) for child in current)
    return findings, nesting_exceeded


def _extract_numeric_metrics(results: dict[str, Any]) -> tuple[dict[str, float], list[str]]:
    metrics: dict[str, float] = {}
    non_finite: list[str] = []
    for key, value in results.items():
        if _is_forbidden_result_key(key):
            continue
        if isinstance(value, bool):
            continue
        if isinstance(value, (int, float)):
            try:
                numeric_value = float(value)
            except OverflowError:
                non_finite.append(str(key))
                continue
            if math.isfinite(numeric_value):
                metrics[str(key)] = numeric_value
            else:
                non_finite.append(str(key))
    return metrics, non_finite


def audit_results(
    results: dict[str, Any],
    *,
    primary_metric: str | None = None,
    direction: str = "max",
    target: float | None = None,
) -> ImprovementAudit:
    """Audit evaluator results and fail closed on leakage or target miss."""

    if not isinstance(results, dict):
        return ImprovementAudit(accepted=False, blocked_reasons=["results.json must contain a JSON object"])

    normalised_primary_metric = str(primary_metric).strip() if primary_metric is not None else None
    if not normalised_primary_metric:
        normalised_primary_metric = None

    blocked: list[str] = []
    leaked_key_count, nesting_exceeded = _find_forbidden_result_keys(results)
    if nesting_exceeded:
        blocked.append(f"results.json nesting exceeds audit limit of {_MAX_RESULT_NESTING_DEPTH} levels")
    if leaked_key_count:
        blocked.append(
            f"results.json may leak protected/private answer data via {leaked_key_count} suspicious key(s)"
        )
    non_finite_value_count, non_finite_nesting_exceeded = _count_non_finite_numbers(results)
    if non_finite_nesting_exceeded and not nesting_exceeded:
        blocked.append(f"results.json nesting exceeds audit limit of {_MAX_RESULT_NESTING_DEPTH} levels")
    if non_finite_value_count:
        blocked.append(f"results.json contains {non_finite_value_count} non-finite numeric value(s)")

    metrics, non_finite_metrics = _extract_numeric_metrics(results)
    for key in non_finite_metrics:
        blocked.append(f"metric '{key}' must be finite")
    if not metrics:
        blocked.append("results.json did not contain any numeric metrics")
    target_value: float | None = None
    target_is_valid = True
    if target is not None:
        try:
            target_value = _coerce_optional_float(target, "target")
        except ImprovementPackError as exc:
            target_is_valid = False
            blocked.append(str(exc))
    if target_is_valid and target_value is not None and normalised_primary_metric is None and len(metrics) != 1:
        blocked.append("primary metric is required when target is configured and results.json has multiple numeric metrics")
    resolved_primary = normalised_primary_metric or (next(iter(metrics)) if metrics else None)
    primary_value = metrics.get(resolved_primary) if resolved_primary else None
    direction = direction.lower()
    if direction not in {"max", "min"}:
        blocked.append("metric direction must be 'max' or 'min'")
    if resolved_primary and resolved_primary not in metrics:
        blocked.append(f"primary metric '{resolved_primary}' is missing or not numeric in results.json")
    if target_is_valid and target_value is not None and primary_value is not None:
        target_passed = primary_value >= target_value if direction == "max" else primary_value <= target_value
        if not target_passed:
            comparator = ">=" if direction == "max" else "<="
            blocked.append(
                f"primary metric '{resolved_primary}' value {primary_value:g} did not meet target {comparator} {target_value:g}"
            )

    return ImprovementAudit(
        accepted=not blocked,
        blocked_reasons=blocked,
        metrics=metrics,
        primary_metric=resolved_primary,
        primary_value=primary_value,
        direction=direction,
        target=target_value,
    )


def _safe_evaluator_env() -> dict[str, str]:
    env: dict[str, str] = {}
    for key, value in os.environ.items():
        upper = key.upper()
        if upper in _ALLOWED_ENV_KEYS and not any(fragment in upper for fragment in _SECRET_ENV_FRAGMENTS):
            env[key] = value
    return env


def _coerce_output_text(value: str | bytes | None) -> str:
    if value is None:
        return ""
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="replace")
    return value


def _redact_output(text: str) -> str:
    try:
        from agent.redact import redact_sensitive_text

        return redact_sensitive_text(text, force=True)
    except Exception:
        return ""


def _truncate_output(text: str | bytes | None, limit: int = 8000) -> str:
    raw = _coerce_output_text(text)
    if not raw:
        return ""
    redacted = _redact_output(raw)
    if not redacted:
        return "[suppressed evaluator output; redaction unavailable]"
    if len(redacted) <= limit and redacted == raw:
        return f"[suppressed {len(raw)} chars of evaluator output]"
    return f"[suppressed {len(raw)} chars of evaluator output after redaction]"


def _read_temp_output(handle, limit: int) -> bytes:
    handle.flush()
    handle.seek(0)
    return handle.read(limit + 1)[:limit]


def _terminate_process(process: subprocess.Popen[bytes]) -> None:
    """Terminate the evaluator process group so descendants cannot outlive audit failure."""
    if os.name != "nt":
        try:
            os.killpg(process.pid, signal.SIGTERM)
        except ProcessLookupError:
            pass
        except Exception:
            if process.poll() is None:
                try:
                    process.terminate()
                except Exception:
                    pass
        try:
            process.wait(timeout=1)
        except Exception:
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            except Exception:
                if process.poll() is None:
                    try:
                        process.kill()
                    except Exception:
                        pass
            try:
                process.wait(timeout=1)
            except Exception:
                pass
        return

    try:
        subprocess.run(
            ["taskkill", "/F", "/T", "/PID", str(process.pid)],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=2,
            check=False,
        )
    except Exception:
        if process.poll() is None:
            try:
                process.terminate()
                process.wait(timeout=1)
            except Exception:
                try:
                    process.kill()
                    process.wait(timeout=1)
                except Exception:
                    pass


def _run_evaluator_bounded(command: list[str], *, cwd: str, env: dict[str, str], timeout_seconds: int) -> _EvaluatorRun:
    """Run an evaluator without buffering unbounded stdout/stderr in memory."""

    with tempfile.TemporaryFile() as stdout_file, tempfile.TemporaryFile() as stderr_file:
        popen_kwargs: dict[str, Any] = {}
        if os.name == "nt":
            creationflags = getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
            if creationflags:
                popen_kwargs["creationflags"] = creationflags
        else:
            popen_kwargs["start_new_session"] = True
        process = subprocess.Popen(
            command,
            cwd=cwd,
            env=env,
            stdout=stdout_file,
            stderr=stderr_file,
            **popen_kwargs,
        )
        deadline = time.monotonic() + max(timeout_seconds, 0)
        timed_out = False
        output_limit_streams: set[str] = set()
        while True:
            stdout_size = os.fstat(stdout_file.fileno()).st_size
            stderr_size = os.fstat(stderr_file.fileno()).st_size
            if stdout_size > _MAX_EVALUATOR_OUTPUT_BYTES:
                output_limit_streams.add("stdout")
            if stderr_size > _MAX_EVALUATOR_OUTPUT_BYTES:
                output_limit_streams.add("stderr")
            if output_limit_streams:
                _terminate_process(process)
                break
            if process.poll() is not None:
                break
            if time.monotonic() >= deadline:
                timed_out = True
                _terminate_process(process)
                break
            time.sleep(0.05)

        # Even a normally exited evaluator may have spawned background children.
        # Reap the evaluator process group before audit artifacts are read/written
        # so descendants cannot race in forged results after fail-closed handling.
        _terminate_process(process)
        return _EvaluatorRun(
            returncode=process.returncode,
            stdout=_read_temp_output(stdout_file, _MAX_EVALUATOR_OUTPUT_BYTES),
            stderr=_read_temp_output(stderr_file, _MAX_EVALUATOR_OUTPUT_BYTES),
            timed_out=timed_out,
            output_limit_exceeded=bool(output_limit_streams),
            output_limit_streams=tuple(sorted(output_limit_streams)),
        )


def _regular_file_problem(path: Path, label: str) -> str | None:
    try:
        file_stat = path.lstat()
    except FileNotFoundError:
        return f"{label} does not exist: {path.name}"
    if stat.S_ISLNK(file_stat.st_mode):
        return f"{label} must be a regular file, not a symlink: {path.name}"
    if not stat.S_ISREG(file_stat.st_mode):
        return f"{label} must be a regular file: {path.name}"
    return None


def _path_exists_or_symlink(path: Path) -> bool:
    return path.exists() or path.is_symlink()


def _read_limited_regular_file(path: Path, label: str, limit: int) -> tuple[bytes | None, str | None]:
    flags = os.O_RDONLY
    if hasattr(os, "O_NOFOLLOW"):
        flags |= os.O_NOFOLLOW
    try:
        fd = os.open(path, flags)
    except FileNotFoundError:
        return None, f"{label} does not exist: {path.name}"
    except OSError as exc:
        return None, f"could not open {label}: {exc}"
    try:
        file_stat = os.fstat(fd)
        if not stat.S_ISREG(file_stat.st_mode):
            return None, f"{label} must be a regular file: {path.name}"
        if file_stat.st_size > limit:
            return None, f"{label} exceeds {limit // 1024} KiB audit limit"
        chunks: list[bytes] = []
        remaining = limit + 1
        while remaining > 0:
            chunk = os.read(fd, min(8192, remaining))
            if not chunk:
                break
            chunks.append(chunk)
            remaining -= len(chunk)
        raw = b"".join(chunks)
        if len(raw) > limit:
            return None, f"{label} exceeds {limit // 1024} KiB audit limit"
        return raw, None
    except OSError as exc:
        return None, f"could not read {label}: {exc}"
    finally:
        os.close(fd)


def _reject_json_constant(value: str) -> None:
    raise ValueError(f"results.json contains non-standard JSON constant {value}")


def _preflight_audit_artifact(identity: _DirectoryIdentity, path: Path) -> None:
    _ensure_directory_identity(identity)
    if path.parent.resolve() != identity.resolved_path:
        raise ImprovementPackError(f"refusing to write audit artifact outside generation directory: {path}")
    try:
        existing_stat = path.lstat()
    except FileNotFoundError:
        return
    if stat.S_ISDIR(existing_stat.st_mode):
        raise ImprovementPackError(f"refusing to overwrite directory audit artifact: {path.name}")


def _safe_write_text(identity: _DirectoryIdentity, path: Path, content: str) -> None:
    """Atomically write a fixed audit artifact without following evaluator-created links."""

    _preflight_audit_artifact(identity, path)
    destination = identity.resolved_path / path.name
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=str(identity.resolved_path), text=True)
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(content)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, destination)
    except Exception:
        try:
            tmp_path.unlink(missing_ok=True)
        finally:
            raise


def _read_results(results_path: Path) -> tuple[dict[str, Any] | None, list[str]]:
    warnings: list[str] = []
    problem = _regular_file_problem(results_path, "results.json")
    if problem:
        return None, [problem]
    raw_bytes, read_problem = _read_limited_regular_file(results_path, "results.json", _MAX_RESULTS_BYTES)
    if read_problem:
        return None, [read_problem]
    if raw_bytes is None:
        return None, ["could not read results.json"]
    try:
        raw = raw_bytes.decode("utf-8")
    except UnicodeDecodeError as exc:
        return None, [f"results.json is not valid UTF-8: {exc}"]
    try:
        parsed = json.loads(
            raw,
            parse_constant=_reject_json_constant,
            object_pairs_hook=_reject_duplicate_object_pairs,
        )
    except _DuplicateResultKeyError as exc:
        return None, [str(exc)]
    except (json.JSONDecodeError, ValueError, RecursionError) as exc:
        return None, [f"results.json is invalid JSON: {exc}"]
    if not isinstance(parsed, dict):
        return None, ["results.json must contain a JSON object"]
    return parsed, warnings


def _write_audit_artifacts(gen_dir: Path, audit: ImprovementAudit, identity: _DirectoryIdentity | None = None) -> None:
    identity = identity or _capture_directory_identity(gen_dir)
    audit_path = gen_dir / "improvement_audit.json"
    report_path = gen_dir / "improvement.md"
    audit.artifacts["audit"] = str(audit_path)
    audit.artifacts["improvement_report"] = str(report_path)
    _preflight_audit_artifact(identity, audit_path)
    _preflight_audit_artifact(identity, report_path)

    status = "ACCEPTED" if audit.accepted else "BLOCKED"
    lines = [f"# Improvement Audit: {status}", ""]
    if audit.primary_metric:
        lines.append(
            f"- Primary metric: `{audit.primary_metric}` = `{audit.primary_value}` "
            f"(direction `{audit.direction}`, target `{audit.target}`)"
        )
    if audit.metrics:
        lines.append("- Metrics: " + ", ".join(f"`{k}`={v:g}" for k, v in sorted(audit.metrics.items())))
    if audit.blocked_reasons:
        lines.extend(["", "## Blocked reasons"])
        lines.extend(f"- {reason}" for reason in audit.blocked_reasons)
    if audit.warnings:
        lines.extend(["", "## Warnings"])
        lines.extend(f"- {warning}" for warning in audit.warnings)
    lines.extend(["", "## Artifacts"])
    lines.extend(f"- {name}: `{path}`" for name, path in sorted(audit.artifacts.items()))
    _safe_write_text(identity, audit_path, json.dumps(audit.to_dict(), indent=2, sort_keys=True))
    _safe_write_text(identity, report_path, "\n".join(lines) + "\n")


def run_evaluation_audit(
    task_pack_path: str | os.PathLike[str],
    gen_dir_path: str | os.PathLike[str],
    *,
    timeout_seconds: int = 120,
    trusted_task_pack: bool = False,
) -> ImprovementAudit:
    """Run a trusted task-pack evaluator and write fail-closed audit artifacts."""

    pack = load_task_pack(task_pack_path)
    gen_dir = _resolve_existing_dir(gen_dir_path, "generation directory", reject_symlink=True)
    gen_identity = _capture_directory_identity(gen_dir)
    results_path = gen_dir / "results.json"
    legacy_results_path = gen_dir / "evaluation_results.json"

    if not trusted_task_pack:
        audit = ImprovementAudit(
            accepted=False,
            blocked_reasons=[
                "task-pack evaluators are local code execution; pass trusted_task_pack=True only for trusted task packs"
            ],
        )
        _write_audit_artifacts(gen_dir, audit, gen_identity)
        return audit

    preexisting = [path.name for path in (results_path, legacy_results_path) if _path_exists_or_symlink(path)]
    if preexisting:
        audit = ImprovementAudit(
            accepted=False,
            blocked_reasons=[
                "pre-existing evaluator artifact(s) must be removed before audit: " + ", ".join(preexisting)
            ],
        )
        _write_audit_artifacts(gen_dir, audit, gen_identity)
        return audit

    try:
        completed = _run_evaluator_bounded(
            [sys.executable, str(pack.evaluator_path), "--gen-dir", str(gen_dir)],
            cwd=str(pack.root),
            env=_safe_evaluator_env(),
            timeout_seconds=timeout_seconds,
        )
    except OSError as exc:
        audit = ImprovementAudit(
            accepted=False,
            blocked_reasons=[f"could not start evaluator: {exc}"],
        )
        _write_audit_artifacts(gen_dir, audit, gen_identity)
        return audit

    if completed.timed_out:
        audit = ImprovementAudit(
            accepted=False,
            blocked_reasons=[f"evaluator timed out after {timeout_seconds:g} seconds"],
            evaluator_returncode=completed.returncode,
            stdout=_truncate_output(completed.stdout),
            stderr=_truncate_output(completed.stderr),
        )
        if _path_exists_or_symlink(results_path):
            audit.artifacts["results"] = str(results_path)
        if _path_exists_or_symlink(legacy_results_path):
            audit.artifacts["legacy_results"] = str(legacy_results_path)
        identity_problem = _directory_identity_problem(gen_identity)
        if identity_problem:
            audit.blocked_reasons.append(identity_problem)
            return audit
        _write_audit_artifacts(gen_dir, audit, gen_identity)
        return audit

    identity_problem = _directory_identity_problem(gen_identity)
    if identity_problem:
        return ImprovementAudit(
            accepted=False,
            blocked_reasons=[identity_problem],
            evaluator_returncode=completed.returncode,
            stdout=_truncate_output(completed.stdout),
            stderr=_truncate_output(completed.stderr),
        )

    warnings: list[str] = []
    blocked: list[str] = []
    parsed_results: dict[str, Any] | None = None
    if completed.output_limit_exceeded:
        streams = ", ".join(completed.output_limit_streams) or "output"
        blocked.append(
            f"evaluator {streams} exceeded {_MAX_EVALUATOR_OUTPUT_BYTES // 1024} KiB audit output limit"
        )
    if completed.returncode != 0:
        blocked.append(f"evaluator exited with code {completed.returncode}")
    results_present = _path_exists_or_symlink(results_path)
    legacy_present = _path_exists_or_symlink(legacy_results_path)
    if legacy_present:
        blocked.append("legacy evaluator artifact evaluation_results.json was written; Hermes improvement audits require results.json only")
        warnings.append("legacy evaluation_results.json exists, but Hermes improvement audits require results.json")
    if not results_present:
        blocked.append("canonical evaluator artifact results.json was not written")
    else:
        parsed_results, read_warnings = _read_results(results_path)
        blocked.extend(read_warnings)

    if parsed_results is None:
        audit = ImprovementAudit(accepted=False, blocked_reasons=blocked, warnings=warnings)
    else:
        audit = audit_results(
            parsed_results,
            primary_metric=pack.primary_metric,
            direction=pack.direction,
            target=pack.target,
        )
        audit.blocked_reasons = blocked + audit.blocked_reasons
        audit.warnings = warnings + audit.warnings
        audit.accepted = not audit.blocked_reasons

    audit.evaluator_returncode = completed.returncode
    audit.stdout = _truncate_output(completed.stdout)
    audit.stderr = _truncate_output(completed.stderr)
    if _path_exists_or_symlink(results_path):
        audit.artifacts["results"] = str(results_path)
    if _path_exists_or_symlink(legacy_results_path):
        audit.artifacts["legacy_results"] = str(legacy_results_path)
    _write_audit_artifacts(gen_dir, audit, gen_identity)
    return audit
