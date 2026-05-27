"""
shape_audit.py ” Geometric shape analysis for response trajectories.

Measures the internal geometry of how the model moved while producing a
response, without examining the text itself. Three signal families:

  1. Template Gravity     “ how much trajectory energy falls on high-usage
                            manifold dimensions (the "gravity wells" of
                            trained behavior)
  2. Rigidification       “ detecting collapse: entropy dropping + residual
                            dropping + template gravity rising simultaneously
  3. Trajectory Coherence “ directional consistency, with special attention
                            to branching points (high logit-entropy tokens)

All signals are observation-only. They do not gate any decisions.
Wire into steering/storage only after their behavior is understood
from several sessions of logged data.

Consumes:
    - List[DeltaObservation] accumulated during generation
    - List[TokenConfidence] from ConfidenceScorer
    - Manifold basis usage vector (from delta_manifold.get_basis_usage())

Produces:
    - ShapeProfile dataclass with all measurements + dict serializer
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional, Dict, Any, Tuple

import numpy as np

# These are the types we consume ” imported by the mapper, not by us directly.
# We use duck-typing so shape_audit has no hard dependency on the other modules.
# DeltaObservation must have: .projections (np.ndarray), .residual (float),
#                              .delta_norm (float)
# TokenConfidence must have:  .entropy (float), .probability (float)


@dataclass
class ShapeProfile:
    """Complete geometric profile for a single response."""


    template_gravity: float = 0.0
    # Per-token template gravity trajectory (for windowed analysis)
    tg_trajectory: List[float] = field(default_factory=list)
    # What fraction of dimensions carry 80% of usage-weighted energy
    # Low = energy concentrated on few high-traffic dims. High = spread out.
    tg_concentration: float = 0.0


    rigidification_score: float = 0.0
    collapse_windows: int = 0
    collapse_detected: bool = False


    directional_consistency: float = 0.0
    manifold_directional_coherence: float = 0.0
    branching_stability: float = 0.0
    # >1 = MORE consistent at decision points, <1 = destabilized by choices
    branching_ratio: float = 0.0
    # What fraction of basis dimensions are actively engaged
    basis_engagement: float = 0.0


    token_count: int = 0
    paired_count: int = 0  # how many tokens had both delta + confidence
    basis_size: int = 0
    mean_residual: float = 0.0
    mean_logit_entropy: float = 0.0
    delta_stride: int = 1
    delta_ema_alpha: float = 0.0

    def to_dict(self, include_trajectory: bool = False) -> Dict[str, Any]:
        """Serializable summary for session logs.
        
        Args:
            include_trajectory: If True, include per-token tg_trajectory list.
                                 Omitted by default to keep log lines compact.
        """
        d = {
            # Template Gravity
            "template_gravity": round(self.template_gravity, 4),
            "tg_concentration": round(self.tg_concentration, 4),
            # Rigidification
            "rigidification": round(self.rigidification_score, 4),
            "collapse_detected": self.collapse_detected,
            "collapse_windows": self.collapse_windows,
            # Trajectory Coherence
            "directional_consistency": round(self.directional_consistency, 4),
            "manifold_directional_coherence": round(self.manifold_directional_coherence, 4),
            "branching_stability": round(self.branching_stability, 4),
            "branching_ratio": round(self.branching_ratio, 4),
            "basis_engagement": round(self.basis_engagement, 4),
            # Context
            "token_count": self.token_count,
            "paired_count": self.paired_count,
            "basis_size": self.basis_size,
            "mean_residual": round(self.mean_residual, 4),
            "mean_logit_entropy": round(self.mean_logit_entropy, 4),
            "delta_stride": int(self.delta_stride),
            "delta_ema_alpha": round(self.delta_ema_alpha, 4),
        }
        if include_trajectory:
            d["tg_trajectory"] = [round(v, 4) for v in self.tg_trajectory]
        return d

    def log_line(self) -> str:
        """One-line summary for console output."""
        parts = [
            f"tg={self.template_gravity:.3f}",
            f"rigid={self.rigidification_score:.3f}",
            f"dir_coh={self.directional_consistency:.3f}",
            f"manifold_dir={self.manifold_directional_coherence:.3f}",
            f"branch={self.branching_stability:.3f}({self.branching_ratio:.2f}x)",
            f"engage={self.basis_engagement:.3f}",
        ]
        if self.delta_stride > 1 or self.delta_ema_alpha > 0.0:
            parts.append(f"sample[s={self.delta_stride},a={self.delta_ema_alpha:.2f}]")
        if self.collapse_detected:
            parts.append(f"COLLAPSE({self.collapse_windows}w)")
        return " | ".join(parts)


class ShapeAuditor:
    """
    Computes geometric shape features from paired delta-manifold
    observations and confidence-scorer token data.

    The pairing is index-based: delta_observations[i] corresponds to the
    i-th generated token. In practice, the delta callback only fires for
    tokens where delta_norm > epsilon, so the delta list may be shorter
    than the token confidence list. The auditor handles this by using the
    shorter list and noting the paired_count.

    Integration in mapper.py requires four changes:

        1. Add to __init__:
             self._generation_trajectory: List[DeltaObservation] = []
             self.shape_auditor = ShapeAuditor()

        2. In delta_callback, accumulate (after the existing append):
             self._generation_trajectory.append(observation)

        3. After generation, keep tok_conf and call the auditor:
             shape_profile = self.shape_auditor.audit(
                 delta_observations=self._generation_trajectory,
                 token_confidences=tok_conf,   # already computed
                 basis_usage=self.resonance_archive.delta_manifold.get_basis_usage()
             )

        4. Before generation starts, clear the buffer:
             self._generation_trajectory = []

    Also requires one accessor on DeltaManifold:
        def get_basis_usage(self) -> Optional[np.ndarray]:
            return self._basis_usage.copy() if self._basis_usage is not None else None
    """

    def __init__(
        self,
        # Sliding window for rigidification detection
        collapse_window: int = 16,
        # Minimum rigidification score required to mark collapse_detected
        collapse_score_threshold: float = 0.08,
        # Minimum windows that must satisfy collapse-triple trend
        collapse_min_windows: int = 3,
        # Logit entropy threshold for "branching point" (nats)
        # Tokens above this had multiple viable continuations
        branching_entropy_threshold: float = 2.0,
        # Minimum paired tokens to produce a meaningful profile
        min_tokens: int = 10,
        # Emit console diagnostics each audit pass.
        debug_prints: bool = True,
    ):
        self.collapse_window = collapse_window
        self.collapse_score_threshold = max(0.0, float(collapse_score_threshold))
        self.collapse_min_windows = max(1, int(collapse_min_windows))
        self.branching_entropy_threshold = branching_entropy_threshold
        self.min_tokens = min_tokens
        self.debug_prints = bool(debug_prints)

    def audit(
        self,
        delta_observations: list,
        token_confidences: Optional[list] = None,
        basis_usage: Optional[np.ndarray] = None,
    ) -> ShapeProfile:
        """
        Run the full shape audit on a response's per-token data.

        Args:
            delta_observations: List of DeltaObservation from the generation.
                Each must have .projections (ndarray), .residual (float),
                .delta_norm (float).
            token_confidences: List of TokenConfidence from ConfidenceScorer.
                Each must have .entropy (float). May be longer than
                delta_observations (not every token produces a delta).
            basis_usage: Manifold's per-dimension usage vector
                (exponential-decay tracked). From manifold.get_basis_usage().
                If None, template gravity uses uniform weighting.

        Returns:
            ShapeProfile with all signal families populated.
        """
        profile = ShapeProfile()


        indexed_valid_deltas = [
            (idx, obs)
            for idx, obs in enumerate(delta_observations)
            if obs is not None
            and hasattr(obs, "projections")
            and obs.projections is not None
            and obs.projections.size > 0
        ]

        # Handle basis version changes during generation.
        #
        # The novelty-preserving merge in DeltaManifold only *appends*
        # orthogonal directions -- existing components are unchanged.
        # So when basis grows (403 -> 404 -> 405), old projections are
        # still valid for dimensions 0..K_old-1; we just zero-pad.
        #
        # Destructive changes (prune or reset) reindex dimensions,
        # so we must segment: discard everything before the shrink.
        indexed_valid_deltas = _handle_basis_transitions(indexed_valid_deltas)

        valid_deltas = [obs for _, obs in indexed_valid_deltas]

        if len(valid_deltas) < self.min_tokens:
            profile.token_count = len(valid_deltas)
            if self.debug_prints:
                print(
                    f"  Shape debug: insufficient deltas "
                    f"(have={len(valid_deltas)} min={self.min_tokens})"
                )
            return profile


        # Zero-pad projections to max dimensionality.  Additive basis
        # growth means earlier observations simply have zeros in the
        # new dimensions -- mathematically correct since appended
        # components are orthogonal to the prior span.
        max_k = max(obs.projections.shape[0] for obs in valid_deltas)
        projections = np.zeros((len(valid_deltas), max_k), dtype=np.float32)
        for i, obs in enumerate(valid_deltas):
            k = obs.projections.shape[0]
            projections[i, :k] = obs.projections
        residuals = np.array([obs.residual for obs in valid_deltas])       # (T,)
        delta_norms = np.array([obs.delta_norm for obs in valid_deltas])   # (T,)
        manifold_dir_vals = np.array(
            [
                getattr(obs, "directional_coherence", 0.0)
                for obs in valid_deltas
                if hasattr(obs, "directional_coherence")
            ],
            dtype=np.float32,
        )

        T, K = projections.shape
        profile.token_count = T
        profile.basis_size = K
        profile.mean_residual = float(np.mean(residuals))
        if manifold_dir_vals.size > 0:
            profile.manifold_directional_coherence = float(np.mean(manifold_dir_vals))


        # Delta list is often shorter than confidence list because
        # low-energy steps are skipped. Pair by index up to min length.
        entropies = np.zeros(T)
        stride_vals: List[int] = []
        ema_vals: List[float] = []
        if token_confidences:
            paired_count = 0
            for i, (obs_idx, _) in enumerate(indexed_valid_deltas):
                sample_idx = obs_idx
                obs_meta = getattr(valid_deltas[i], "metadata", None) or {}
                if isinstance(obs_meta, dict):
                    raw_sample_idx = obs_meta.get("delta_sample_index")
                    if isinstance(raw_sample_idx, (int, np.integer)):
                        sample_idx = int(raw_sample_idx)
                    raw_stride = obs_meta.get("delta_stride")
                    if isinstance(raw_stride, (int, np.integer)):
                        stride_vals.append(int(raw_stride))
                    raw_alpha = obs_meta.get("delta_ema_alpha")
                    if isinstance(raw_alpha, (float, int, np.floating, np.integer)):
                        ema_vals.append(float(raw_alpha))

                if sample_idx < 0 or sample_idx >= len(token_confidences):
                    continue
                if hasattr(token_confidences[sample_idx], "entropy"):
                    entropies[i] = token_confidences[sample_idx].entropy
                    paired_count += 1
            profile.paired_count = paired_count
        else:
            profile.paired_count = 0

        if stride_vals:
            profile.delta_stride = int(round(float(np.mean(stride_vals))))
        if ema_vals:
            profile.delta_ema_alpha = float(np.mean(ema_vals))

        profile.mean_logit_entropy = float(np.mean(entropies))

        if self.debug_prints:
            pair_ratio = (
                float(profile.paired_count) / float(profile.token_count)
                if profile.token_count > 0
                else 0.0
            )
            print(
                f"  Shape debug: paired={profile.paired_count}/{profile.token_count} "
                f"({pair_ratio:.2%}) basis={profile.basis_size} "
                f"stride={profile.delta_stride} ema_alpha={profile.delta_ema_alpha:.2f}"
            )
            if pair_ratio < 0.60:
                print(
                    "  Shape warning: low delta/confidence pairing coverage; "
                    "branching metrics may be noisy."
                )


        (
            profile.template_gravity,
            profile.tg_trajectory,
            profile.tg_concentration,
        ) = self._compute_template_gravity(projections, basis_usage)


        tg_arr = np.array(profile.tg_trajectory)
        (
            profile.rigidification_score,
            profile.collapse_windows,
            profile.collapse_detected,
        ) = self._compute_rigidification(entropies, residuals, tg_arr)


        # Use manifold directional coherence (computed on original deltas)
        # as the primary directional consistency signal.
        profile.directional_consistency = profile.manifold_directional_coherence

        # Compute branching metrics separately in projection space.
        (
            profile.branching_stability,
            profile.branching_ratio,
            profile.basis_engagement,
        ) = self._compute_branching_and_engagement(
            projections, entropies, profile.directional_consistency
        )

        if self.debug_prints:
            print(
                f"  Shape debug: dir={profile.directional_consistency:.3f} "
                f"manifold_dir={profile.manifold_directional_coherence:.3f} "
                f"branch={profile.branching_stability:.3f} "
                f"rigid={profile.rigidification_score:.3f} "
                f"tg={profile.template_gravity:.3f}"
            )

        return profile


    # Signal 1: Template Gravity


    def _compute_template_gravity(
        self,
        proj_matrix: np.ndarray,
        basis_usage: Optional[np.ndarray],
    ) -> Tuple[float, List[float], float]:
        """
        How much of the trajectory's energy falls on high-usage dimensions.

        The manifold's usage vector tracks which PCA dimensions have been
        activated most over the manifold's lifetime (exponential decay).
        High-usage dimensions are the directions the model has traveled
        many times ” the gravity wells of trained behavior.

        Template gravity = sum of |projection| weighted by normalized usage.
        High value = response follows well-worn paths.
        Low value = response energy is in less-traveled or residual directions.

        Concentration: what fraction of dimensions carry 80% of the
        usage-weighted energy. Lower = more concentrated on a few wells.

        Returns:
            (mean_template_gravity, per_token_trajectory, concentration)
        """
        T, K = proj_matrix.shape
        abs_proj = np.abs(proj_matrix)  # (T, K)

        if basis_usage is not None and len(basis_usage) >= K:
            usage = basis_usage[:K].copy()
            total = usage.sum()
            if total > 0:
                usage_weights = usage / total
            else:
                usage_weights = np.ones(K) / K
        else:
            usage_weights = np.ones(K) / K

        # Per-token template gravity
        per_token_tg = abs_proj @ usage_weights  # (T,)
        mean_tg = float(np.mean(per_token_tg))

        # Concentration: how many dims carry 80% of weighted energy
        mean_abs_proj = np.mean(abs_proj, axis=0)  # (K,)
        weighted_energy = mean_abs_proj * usage_weights
        w_sum = weighted_energy.sum()
        if w_sum > 1e-12:
            sorted_energy = np.sort(weighted_energy)[::-1]
            cumulative = np.cumsum(sorted_energy) / w_sum
            dims_for_80 = int(np.searchsorted(cumulative, 0.8) + 1)
            concentration = dims_for_80 / K if K > 0 else 0.0
        else:
            concentration = 0.0

        return mean_tg, per_token_tg.tolist(), concentration


    # Signal 2: Rigidification


    def _compute_rigidification(
        self,
        entropies: np.ndarray,
        residuals: np.ndarray,
        template_gravity: np.ndarray,
    ) -> Tuple[float, int, bool]:
        """
        Detect the collapse triple within a single response:
            entropy dropping + residual dropping + template gravity rising

        This is "the web going offline" ” the model settling into a trained
        attractor basin mid-response. Uses a sliding window over the token
        sequence to find regions where all three trends fire simultaneously.

        Returns:
            (rigidification_score 0-1, collapse_window_count, collapse_detected)
        """
        T = len(entropies)
        w = min(self.collapse_window, max(4, T // 3))

        if w < 4 or T < w:
            return 0.0, 0, False

        collapse_strengths = []

        for start in range(T - w + 1):
            sl = slice(start, start + w)
            x = np.arange(w, dtype=float)

            ent_slope = _slope(x, entropies[sl])
            res_slope = _slope(x, residuals[sl])
            tg_slope = _slope(x, template_gravity[sl])

            # All three trends must fire together
            if ent_slope < 0 and res_slope < 0 and tg_slope > 0:
                # Geometric mean of absolute slopes ” balanced, no single
                # signal can dominate the score
                strength = (
                    abs(ent_slope) * abs(res_slope) * abs(tg_slope)
                ) ** (1.0 / 3.0)
                collapse_strengths.append(strength)
            else:
                collapse_strengths.append(0.0)

        n_collapse = sum(1 for s in collapse_strengths if s > 0)
        peak = max(collapse_strengths) if collapse_strengths else 0.0

        # Soft sigmoid to 0-1 range
        score = float(2.0 / (1.0 + np.exp(-8.0 * peak)) - 1.0)
        score = max(0.0, score)

        collapse_detected = (
            score >= self.collapse_score_threshold
            and n_collapse >= self.collapse_min_windows
        )
        return score, n_collapse, collapse_detected


    # Signal 3: Trajectory Coherence


    def _compute_branching_and_engagement(
        self,
        proj_matrix: np.ndarray,
        entropies: np.ndarray,
        directional_consistency: float,
    ) -> Tuple[float, float, float]:
        """
        Branching stability and basis engagement of the trajectory through
        PCA space.

        branching_stability: same but only at tokens where logit entropy
        exceeds threshold. High-entropy tokens are decision points where
        the model had multiple viable next tokens. If the trajectory stays
        consistent even at these points, the conceptual direction is robust
        regardless of which specific token was chosen.

        branching_ratio: branching_stability / directional_consistency.
          > 1.0 = MORE consistent at decision points than overall
                  (model knows where it's going even when word choice
                  is flexible ” strong geometric signal)
          < 1.0 = decision points destabilize the trajectory
                  (word choice uncertainty bleeds into conceptual direction)

        basis_engagement: effective dimensionality of the projection sequence
        as a fraction of available basis size. Uses participation ratio of
        per-dimension variance. Low = trajectory stuck in a subspace.
        High = utilizing the full representational capacity of the manifold.

        Returns:
            (branch_stability, branch_ratio, basis_engagement)
        """
        T, K = proj_matrix.shape

        if T < 3:
            return 0.0, 0.0, 0.0

        # Consecutive cosine similarities
        cosines_branch = []

        for t in range(1, T):
            a = proj_matrix[t - 1]
            b = proj_matrix[t]
            norm_a = np.linalg.norm(a)
            norm_b = np.linalg.norm(b)

            if norm_a < 1e-10 or norm_b < 1e-10:
                continue

            cs = float(np.dot(a, b) / (norm_a * norm_b))

            if entropies[t] > self.branching_entropy_threshold:
                cosines_branch.append(cs)

        if cosines_branch:
            branch_stability = float(np.mean(cosines_branch))
        else:
            # No high-entropy tokens ” model was certain throughout.
            # Branching stability undefined; default to overall.
            branch_stability = directional_consistency

        if abs(directional_consistency) < 1e-10:
            branch_ratio = 1.0
        else:
            branch_ratio = branch_stability / directional_consistency

        # Basis engagement
        # Participation ratio of per-dimension variance
        proj_var = np.var(proj_matrix, axis=0)  # (K,)
        total_var = proj_var.sum()
        if total_var > 1e-12:
            participation = total_var ** 2 / np.sum(proj_var ** 2)
            engagement = participation / K  # normalize to 0-1
        else:
            engagement = 0.0

        return branch_stability, branch_ratio, engagement


# Utilities

def _handle_basis_transitions(
    indexed_deltas: List[Tuple[int, Any]],
) -> List[Tuple[int, Any]]:
    """Segment trajectory on destructive basis changes, keep additive ones.

    When basis_size grows (additive: new orthogonal directions appended),
    older projections remain valid -- just shorter.  The audit zero-pads
    these later so they can coexist in the same (T, K_max) matrix.

    When basis_size *shrinks* (destructive: prune or reset changed which
    dimensions map to which indices), everything before the shrink is
    invalid.  We keep only observations from the last destructive change
    onward.

    Returns the (possibly truncated) list of (index, observation) tuples.
    """
    if not indexed_deltas:
        return indexed_deltas

    last_destructive = -1
    prev_size = None

    for pos, (idx, obs) in enumerate(indexed_deltas):
        cur_size = obs.projections.shape[0]
        if prev_size is not None and cur_size < prev_size:
            # Dimensionality shrank -- destructive change
            last_destructive = pos
        prev_size = cur_size

    if last_destructive >= 0:
        return indexed_deltas[last_destructive:]
    return indexed_deltas


def _slope(x: np.ndarray, y: np.ndarray) -> float:
    """Least-squares slope of y vs x."""
    n = len(x)
    if n < 2:
        return 0.0
    xm = x.mean()
    ym = y.mean()
    denom = float(np.sum((x - xm) ** 2))
    if denom < 1e-12:
        return 0.0
    return float(np.sum((x - xm) * (y - ym)) / denom)
