"""Verifiable rule-based reward functions for reasoning tasks (DeepSeek-R1 style)."""

from __future__ import annotations

import math
from typing import Optional


class VerifiableRewardEngine:
    """Deterministic linear-time rule-based reward verification for reasoning trajectories.

    Implements:
    1. Format Reward: Enforces <think>...</think><answer>...</answer> structural XML tags.
    2. Accuracy Reward: Extracts predicted answer from <answer> or \\boxed{} and compares with ground truth.
    """

    MAX_COMPLETION_CHARS = 200_000

    def __init__(
        self,
        format_weight: float = 0.5,
        accuracy_weight: float = 1.0,
    ):
        """Initialize the VerifiableRewardEngine.

        Args:
            format_weight: Weight assigned to valid structural format (default 0.5).
            accuracy_weight: Weight assigned to correct final answer (default 1.0).
        """
        self.format_weight = float(format_weight)
        self.accuracy_weight = float(accuracy_weight)

    @staticmethod
    def _find_tag_span(text: str, open_tag: str, close_tag: str, start_from: int = 0) -> Optional[tuple[int, int, str]]:
        """Linear-time O(N) tag extraction without regex backtracking."""
        start = text.find(open_tag, start_from)
        if start == -1:
            return None
        content_start = start + len(open_tag)
        end = text.find(close_tag, content_start)
        if end == -1:
            return None
        return start, end + len(close_tag), text[content_start:end]

    @staticmethod
    def _extract_boxed(text: str) -> Optional[str]:
        """Linear-time balanced-brace extractor for \\boxed{...} supporting nested braces."""
        marker = r"\boxed{"
        idx = text.find(marker)
        if idx == -1:
            return None
        pos = idx + len(marker)
        depth = 1
        while pos < len(text) and depth > 0:
            ch = text[pos]
            if ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
            pos += 1
        if depth != 0:
            return None
        return text[idx + len(marker) : pos - 1].strip() or None

    def compute_format_reward(self, text: str) -> float:
        """Evaluate whether completion contains properly formed and ordered thinking and answer tags.

        Requirements:
        1. Contains <think> and </think> with non-empty content.
        2. Contains <answer> and </answer> after </think> with non-empty content.

        Returns:
            1.0 if fully compliant, 0.0 otherwise.
        """
        if not text or len(text) > self.MAX_COMPLETION_CHARS:
            return 0.0

        think_span = self._find_tag_span(text, "<think>", "</think>")
        if think_span is None:
            return 0.0
        _, think_end, think_content = think_span
        if not think_content.strip():
            return 0.0

        answer_span = self._find_tag_span(text, "<answer>", "</answer>", start_from=think_end)
        if answer_span is None:
            return 0.0
        _, _, answer_content = answer_span
        if not answer_content.strip():
            return 0.0

        return 1.0

    def extract_answer(self, text: str) -> Optional[str]:
        """Extract final predicted answer from <answer> tags (after </think> if present) or \\boxed{} notation.

        Returns:
            Normalized extracted answer string, or None if no tag found.
        """
        if not text or len(text) > self.MAX_COMPLETION_CHARS:
            return None

        # Prefer <answer> appearing after </think> so mentions inside <think> don't shadow final answer
        think_span = self._find_tag_span(text, "<think>", "</think>")
        search_from = think_span[1] if think_span is not None else 0

        answer_span = self._find_tag_span(text, "<answer>", "</answer>", start_from=search_from)
        if answer_span is None and search_from > 0:
            answer_span = self._find_tag_span(text, "<answer>", "</answer>", start_from=0)
        if answer_span is not None:
            extracted = answer_span[2].strip()
            if extracted:
                return extracted

        # Fallback check: balanced \boxed{...}
        return self._extract_boxed(text)

    def compute_accuracy_reward(self, text: str, ground_truth: str) -> float:
        """Evaluate mathematical or exact match accuracy of extracted answer against ground truth.

        Supports:
        - String exact match (case/whitespace insensitive).
        - Numerical float equivalence with relative & absolute tolerance.

        Returns:
            1.0 if match confirmed, 0.0 otherwise.
        """
        predicted = self.extract_answer(text)
        if predicted is None:
            return 0.0

        pred_clean = predicted.strip().lower()
        gt_clean = str(ground_truth).strip().lower()

        # 1. Exact string match
        if pred_clean == gt_clean:
            return 1.0

        # 2. Numerical equivalence check
        try:
            val_pred = float(pred_clean)
            val_gt = float(gt_clean)
            if math.isfinite(val_pred) and math.isfinite(val_gt) and math.isclose(
                val_pred, val_gt, rel_tol=1e-5, abs_tol=1e-8
            ):
                return 1.0
        except ValueError:
            pass

        return 0.0

    def score_completion(
        self,
        completion: str,
        ground_truth: Optional[str] = None,
    ) -> dict[str, float]:
        """Compute composite verifiable reward and sub-metric breakdown.

        Returns:
            Dictionary containing "total_reward", "format_reward", and "accuracy_reward".
        """
        format_r = self.compute_format_reward(completion)

        if ground_truth is not None:
            accuracy_r = self.compute_accuracy_reward(completion, ground_truth)
        else:
            accuracy_r = 0.0

        total_reward = self.format_weight * format_r + self.accuracy_weight * accuracy_r

        return {
            "total_reward": total_reward,
            "format_reward": format_r,
            "accuracy_reward": accuracy_r,
        }

