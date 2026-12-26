"""Autonomous Checkpoint Rollback & Hot-Swap Orchestrator (Milestone 4, Phase 4.4).

Manages atomic production model state, golden anchor tracking, hot-swap rollbacks,
and release deployment execution based on statistical release gate verdicts.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import datetime
import json
import os
from pathlib import Path
import re
import tempfile
from typing import Any, Optional, Union

try:
    import fcntl
except ImportError:  # pragma: no cover - Windows fallback
    fcntl = None  # type: ignore[assignment]

from loguru import logger

from evaluation.statistical_gating import GateDecision, GateReport


class CorruptDeploymentStateError(RuntimeError):
    """Raised when persistent deployment state cannot be parsed or validated."""


@dataclass
class DeploymentState:
    """Production deployment pointer state and audit history."""

    active_model_id: str
    active_checkpoint_path: str
    golden_anchor_id: str
    golden_anchor_checkpoint_path: str
    last_action: str = "INITIALIZED"
    last_timestamp: str = field(
        default_factory=lambda: datetime.datetime.now(datetime.timezone.utc).isoformat()
    )
    history: list[dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        """Serialize state to dictionary."""
        return asdict(self)


class RollbackOrchestrator:
    """Manages atomic deployment pointers, golden anchors, and automatic rollbacks."""

    STATE_FILENAME = "active_deployment.json"
    _MODEL_ID_RE = re.compile(r"^[A-Za-z0-9._:@/-]{1,128}$")

    def __init__(
        self,
        metadata_dir: Union[str, Path],
        allowed_checkpoint_root: Optional[Union[str, Path]] = None,
    ):
        """Initialize the Rollback Orchestrator.

        Args:
            metadata_dir: Directory where deployment state metadata and audit ledgers are kept.
            allowed_checkpoint_root: Optional directory confining all registered/promoted checkpoints.
        """
        self.metadata_dir = Path(metadata_dir)
        self.metadata_dir.mkdir(parents=True, exist_ok=True)
        self.state_file = self.metadata_dir / self.STATE_FILENAME
        self._lock_file = self.metadata_dir / f".{self.STATE_FILENAME}.lock"
        self.allowed_checkpoint_root = (
            Path(allowed_checkpoint_root).resolve() if allowed_checkpoint_root is not None else None
        )
        self.state = self._load_or_init_state()

    def _validate_model_id(self, model_id: str) -> str:
        if not isinstance(model_id, str) or not self._MODEL_ID_RE.fullmatch(model_id) or ".." in model_id:
            raise ValueError(f"Invalid model_id: {model_id!r}")
        return model_id

    def _validate_checkpoint_path(self, checkpoint_path: Union[str, Path], allow_empty: bool = False) -> str:
        raw = str(checkpoint_path)
        if not raw.strip():
            if allow_empty:
                return ""
            raise ValueError("checkpoint_path must be a non-empty path.")
        if "\x00" in raw or "\n" in raw or "\r" in raw:
            raise ValueError(f"checkpoint_path contains control characters: {raw!r}")
        p = Path(raw)
        if ".." in p.parts:
            raise ValueError(f"checkpoint_path must not contain '..' traversal segments: {raw!r}")
        if p.is_symlink():
            raise ValueError(f"checkpoint_path must not be a symlink: {raw!r}")
        if self.allowed_checkpoint_root is not None:
            resolved = p.resolve()
            if not resolved.is_relative_to(self.allowed_checkpoint_root):
                raise ValueError(
                    f"checkpoint_path '{raw}' escapes allowed root '{self.allowed_checkpoint_root}'."
                )
        return raw

    def _load_or_init_state(self) -> DeploymentState:
        """Load persistent deployment state from disk or initialize fresh state.

        Fails closed with CorruptDeploymentStateError if an existing state file is corrupt,
        preserving the file on disk rather than silently wiping the golden anchor pointer.
        """
        if self.state_file.exists():
            try:
                with open(self.state_file, "r", encoding="utf-8") as f:
                    data = json.load(f)
                if not isinstance(data, dict) or not isinstance(data.get("history", []), list):
                    raise ValueError("Deployment state root must be a JSON object with list history.")
                return DeploymentState(
                    active_model_id=str(data.get("active_model_id", "baseline_v0")),
                    active_checkpoint_path=str(data.get("active_checkpoint_path", "")),
                    golden_anchor_id=str(data.get("golden_anchor_id", "baseline_v0")),
                    golden_anchor_checkpoint_path=str(data.get("golden_anchor_checkpoint_path", "")),
                    last_action=str(data.get("last_action", "LOADED")),
                    last_timestamp=str(
                        data.get(
                            "last_timestamp",
                            datetime.datetime.now(datetime.timezone.utc).isoformat(),
                        )
                    ),
                    history=list(data.get("history", [])),
                )
            except Exception as e:
                raise CorruptDeploymentStateError(
                    f"Refusing to overwrite corrupt deployment state at {self.state_file}: {e}"
                ) from e

        init_state = DeploymentState(
            active_model_id="baseline_v0",
            active_checkpoint_path="",
            golden_anchor_id="baseline_v0",
            golden_anchor_checkpoint_path="",
        )
        self._save_state(init_state)
        return init_state

    def _save_state(self, state: DeploymentState) -> None:
        """Atomically persist state to disk using file lock, unique temp file, fsync, and os.replace."""
        payload = json.dumps(state.to_dict(), indent=2)
        with open(self._lock_file, "a+", encoding="utf-8") as lock_fh:
            if fcntl is not None:
                fcntl.flock(lock_fh.fileno(), fcntl.LOCK_EX)
            tmp_path: Optional[str] = None
            try:
                with tempfile.NamedTemporaryFile(
                    mode="w",
                    encoding="utf-8",
                    dir=self.metadata_dir,
                    prefix=f".{self.STATE_FILENAME}.",
                    suffix=".tmp",
                    delete=False,
                ) as tmp_fh:
                    tmp_path = tmp_fh.name
                    tmp_fh.write(payload)
                    tmp_fh.flush()
                    os.fsync(tmp_fh.fileno())
                os.replace(tmp_path, self.state_file)
                tmp_path = None
                try:
                    dir_fd = os.open(str(self.metadata_dir), os.O_RDONLY)
                    try:
                        os.fsync(dir_fd)
                    finally:
                        os.close(dir_fd)
                except OSError:
                    pass
                self.state = state
            finally:
                if tmp_path is not None and os.path.exists(tmp_path):
                    try:
                        os.unlink(tmp_path)
                    except OSError:
                        pass
                if fcntl is not None:
                    fcntl.flock(lock_fh.fileno(), fcntl.LOCK_UN)

    def register_golden_anchor(self, model_id: str, checkpoint_path: str) -> None:
        """Register a verified, regression-free model as the golden anchor checkpoint."""
        model_id = self._validate_model_id(model_id)
        safe_path = self._validate_checkpoint_path(checkpoint_path)
        now = datetime.datetime.now(datetime.timezone.utc).isoformat()
        new_state = DeploymentState(
            active_model_id=model_id if not self.state.active_checkpoint_path else self.state.active_model_id,
            active_checkpoint_path=safe_path if not self.state.active_checkpoint_path else self.state.active_checkpoint_path,
            golden_anchor_id=model_id,
            golden_anchor_checkpoint_path=safe_path,
            last_action="REGISTER_ANCHOR",
            last_timestamp=now,
            history=[
                *self.state.history,
                {
                    "action": "REGISTER_ANCHOR",
                    "model_id": model_id,
                    "checkpoint_path": safe_path,
                    "timestamp": now,
                },
            ],
        )
        self._save_state(new_state)
        logger.info(f"Registered Golden Anchor: {model_id} -> {safe_path}")

    def promote_candidate(
        self,
        candidate_id: str,
        checkpoint_path: str,
        report: Optional[GateReport] = None,
    ) -> dict[str, Any]:
        """Atomically promote a candidate model to active production status."""
        candidate_id = self._validate_model_id(candidate_id)
        safe_path = self._validate_checkpoint_path(checkpoint_path)
        now = datetime.datetime.now(datetime.timezone.utc).isoformat()
        prev_model = self.state.active_model_id
        prev_path = self.state.active_checkpoint_path

        audit_entry = {
            "action": "PROMOTED",
            "candidate_id": candidate_id,
            "checkpoint_path": safe_path,
            "previous_model": prev_model,
            "previous_path": prev_path,
            "gate_decision": report.decision.value if report else "MANUAL",
            "mean_delta": report.overall_bootstrap.mean_delta if report else 0.0,
            "timestamp": now,
        }
        new_state = DeploymentState(
            active_model_id=candidate_id,
            active_checkpoint_path=safe_path,
            golden_anchor_id=self.state.golden_anchor_id,
            golden_anchor_checkpoint_path=self.state.golden_anchor_checkpoint_path,
            last_action="PROMOTED",
            last_timestamp=now,
            history=[*self.state.history, audit_entry],
        )
        self._save_state(new_state)
        logger.info(f"🚀 Model Promoted: {prev_model} -> {candidate_id} ({safe_path})")
        return audit_entry

    def rollback_to_anchor(
        self,
        report: Optional[GateReport] = None,
        reason: str = "",
    ) -> dict[str, Any]:
        """Atomically restore active deployment pointer to the verified golden anchor."""
        anchor_id = self.state.golden_anchor_id
        anchor_path = self._validate_checkpoint_path(self.state.golden_anchor_checkpoint_path)
        now = datetime.datetime.now(datetime.timezone.utc).isoformat()
        failed_model = self.state.active_model_id
        failed_path = self.state.active_checkpoint_path

        audit_entry = {
            "action": "ROLLED_BACK",
            "failed_model": failed_model,
            "failed_path": failed_path,
            "restored_anchor": anchor_id,
            "anchor_path": anchor_path,
            "reason": reason or (report.recommendation_summary if report else "Gate trigger"),
            "gate_decision": report.decision.value if report else "TRIGGER_ROLLBACK",
            "timestamp": now,
        }
        new_state = DeploymentState(
            active_model_id=anchor_id,
            active_checkpoint_path=anchor_path,
            golden_anchor_id=anchor_id,
            golden_anchor_checkpoint_path=anchor_path,
            last_action="ROLLED_BACK",
            last_timestamp=now,
            history=[*self.state.history, audit_entry],
        )
        self._save_state(new_state)
        logger.warning(
            f"⚠️ Emergency Rollback Executed: {failed_model} rolled back to golden anchor {anchor_id}"
        )
        return audit_entry

    def execute_gate_decision(
        self,
        report: GateReport,
        candidate_model_id: str,
        candidate_checkpoint_path: str,
    ) -> dict[str, Any]:
        """Execute automated deployment action driven by GateReport verdict.

        - PROCEED_DEPLOY: Promotes candidate to active status.
        - TRIGGER_ROLLBACK: Reverts to golden anchor immediately.
        - BLOCK_RELEASE / ALERT_DRIFT: Leaves active state untouched and logs audit record.
        """
        now = datetime.datetime.now(datetime.timezone.utc).isoformat()

        if report.decision == GateDecision.PROCEED_DEPLOY:
            return self.promote_candidate(
                candidate_id=candidate_model_id,
                checkpoint_path=candidate_checkpoint_path,
                report=report,
            )
        elif report.decision == GateDecision.TRIGGER_ROLLBACK:
            # Only perform active rollback if the regressed model is the currently active deployment
            if candidate_model_id == self.state.active_model_id:
                return self.rollback_to_anchor(
                    report=report,
                    reason=report.recommendation_summary,
                )
            else:
                audit_entry = {
                    "action": "HELD_TRIGGER_ROLLBACK",
                    "candidate_id": candidate_model_id,
                    "current_active": self.state.active_model_id,
                    "gate_decision": report.decision.value,
                    "summary": (
                        f"Candidate {candidate_model_id} triggered rollback evaluation before release; "
                        f"candidate rejected, active model {self.state.active_model_id} retained untouched."
                    ),
                    "timestamp": now,
                }
                self.state.history.append(audit_entry)
                self._save_state(self.state)
                logger.warning(
                    f"Candidate {candidate_model_id} rejected due to regressions. Active deployment remains {self.state.active_model_id}."
                )
                return audit_entry
        else:
            # BLOCK_RELEASE or ALERT_DRIFT: Keep current model
            audit_entry = {
                "action": f"HELD_{report.decision.value}",
                "candidate_id": candidate_model_id,
                "current_active": self.state.active_model_id,
                "gate_decision": report.decision.value,
                "summary": report.recommendation_summary,
                "timestamp": now,
            }
            self.state.history.append(audit_entry)
            self._save_state(self.state)
            logger.info(
                f"Release Gate Decision: {report.decision.value}. Active deployment remains {self.state.active_model_id}."
            )
            return audit_entry

