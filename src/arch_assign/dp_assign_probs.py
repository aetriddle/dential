# src/arch_assign/dp_assign_probs.py
from __future__ import annotations
import numpy as np
from scipy.optimize import linear_sum_assignment
from ..classifier.fdi_map import FDI_TO_IDX

def dp_sequence_geom(det_logprobs: np.ndarray, fdi_seq: list[int],
                     t_det: np.ndarray, t_anc: np.ndarray,
                     det_conf: np.ndarray | None = None,
                     lam_logp: float = 1.0, lam_conf: float = 0.3, lam_t: float = 2.0,
                     gap_det: float = -0.30, gap_anc: float = -0.35):
    """
    Geometry-aware DP (allows skipping anchors for missing teeth; may skip detections if gap_det used).
    We still run a post-fill step in the enumerator to guarantee EVERY detection gets an FDI.
    score(i<->j) = lam_logp*logp[i,cls(FDI_j)] + lam_conf*log(det_conf[i]+1e-6) - lam_t*(t_det[i]-t_anc[j])**2
    """
    N, M = det_logprobs.shape[0], len(fdi_seq)
    dp = np.full((N + 1, M + 1), -1e9, dtype=np.float32)
    bt = np.zeros((N + 1, M + 1), np.int8)
    dp[0, 0] = 0.0

    if det_conf is None:
        det_conf = np.ones((N,), dtype=np.float32)
    logconf = np.log(det_conf + 1e-6).astype(np.float32)

    for i in range(N + 1):
        for j in range(M + 1):
            if i < N and j < M:
                cls = FDI_TO_IDX[fdi_seq[j]]
                s = (lam_logp * det_logprobs[i, cls]
                     + lam_conf * logconf[i]
                     - lam_t * ((t_det[i] - t_anc[j]) ** 2))
                v = dp[i, j] + s
                if v > dp[i + 1, j + 1]:
                    dp[i + 1, j + 1] = v
                    bt[i + 1, j + 1] = 1  # match & advance both
            if i < N:
                # This is the "skip detection" path used only inside DP.
                # We'll FORCE-FILL later so final output has no '?'.
                v = dp[i, j] + gap_det
                if v > dp[i + 1, j]:
                    dp[i + 1, j] = v
                    bt[i + 1, j] = 2
            if j < M:
                v = dp[i, j] + gap_anc
                if v > dp[i, j + 1]:
                    dp[i, j + 1] = v
                    bt[i, j + 1] = 3  # skip anchor (missing tooth)

    # backtrack
    i, j = N, M
    pairs: list[tuple[int, int]] = []
    while i > 0 or j > 0:
        b = bt[i, j]
        if b == 1:
            pairs.append((i - 1, j - 1)); i -= 1; j -= 1
        elif b == 2:
            i -= 1
        else:
            j -= 1
    pairs.reverse()
    return pairs  # list of (det_row_i, anchor_j)


def hungarian_assign_geom(det_logprobs: np.ndarray, fdi_seq: list[int],
                          t_det: np.ndarray, t_anc: np.ndarray,
                          det_conf: np.ndarray | None = None,
                          lam_logp: float = 1.0, lam_conf: float = 0.3, lam_t: float = 2.0,
                          geo_penalty_threshold: float = 0.5):
    """
    Hungarian algorithm for globally optimal assignment with anatomical constraints.
    
    Builds a cost matrix combining:
    - Classification probability (only from valid jaw sequence)
    - Detection confidence
    - Geometric distance along the arch
    
    Then uses linear_sum_assignment to find optimal 1-to-1 matching.
    
    Args:
        det_logprobs: (N, 32) log probabilities from classifier
        fdi_seq: List of 16 valid FDI numbers for this jaw (e.g., UPPER_SEQ or LOWER_SEQ)
        t_det: (N,) normalized position [0,1] of each detection along arch
        t_anc: (16,) normalized position [0,1] of each anchor point along arch
        det_conf: (N,) detection confidences
        lam_logp: Weight for classification log-probability
        lam_conf: Weight for detection confidence
        lam_t: Weight for geometric distance penalty
        geo_penalty_threshold: Maximum allowed geometric distance; assignments beyond this are heavily penalized
    
    Returns:
        pairs: List of (det_idx, anchor_idx) tuples for matched pairs
    """
    N = det_logprobs.shape[0]  # Number of detections
    M = len(fdi_seq)  # Number of anchors (typically 16)
    
    if N == 0:
        return []
    
    if det_conf is None:
        det_conf = np.ones((N,), dtype=np.float32)
    
    logconf = np.log(det_conf + 1e-6).astype(np.float32)
    
    # Build cost matrix (N x M)
    # We want to MAXIMIZE score, but Hungarian MINIMIZES cost
    # So cost = -score
    cost_matrix = np.zeros((N, M), dtype=np.float32)
    
    cls_idx_seq = np.array([FDI_TO_IDX[f] for f in fdi_seq], dtype=int)
    
    for i in range(N):
        for j in range(M):
            # Score components
            cls_score = lam_logp * det_logprobs[i, cls_idx_seq[j]]
            conf_score = lam_conf * logconf[i]
            geo_dist = (t_det[i] - t_anc[j]) ** 2
            geo_penalty = lam_t * geo_dist
            
            # Additional penalty for anatomically unlikely positions
            # If detection is too far from anchor, add extra penalty
            if np.sqrt(geo_dist) > geo_penalty_threshold:
                geo_penalty += 10.0  # Strong penalty for distant assignments
            
            # Total score (higher is better)
            score = cls_score + conf_score - geo_penalty
            
            # Cost is negative score (lower is better for Hungarian)
            cost_matrix[i, j] = -score
    
    # Handle unequal sizes: Hungarian needs square matrix or can handle rectangular
    # scipy's implementation handles rectangular matrices (N != M) automatically
    if N <= M:
        # More anchors than detections (normal case - missing teeth)
        row_ind, col_ind = linear_sum_assignment(cost_matrix)
    else:
        # More detections than anchors (unusual - might have FPs or duplicates)
        # Pad with high-cost dummy columns
        cost_padded = np.full((N, N), 1e9, dtype=np.float32)
        cost_padded[:N, :M] = cost_matrix
        row_ind, col_ind = linear_sum_assignment(cost_padded)
        # Filter out dummy assignments
        valid_mask = col_ind < M
        row_ind = row_ind[valid_mask]
        col_ind = col_ind[valid_mask]
    
    # Filter assignments with extremely poor scores (likely false positives)
    pairs = []
    for k in range(len(row_ind)):
        i, j = int(row_ind[k]), int(col_ind[k])
        # Check if this assignment has reasonable score
        # If cost is too high (score too negative), skip it
        if cost_matrix[i, j] < 1e8:  # Not a dummy assignment
            pairs.append((i, j))
    
    return pairs  # list of (det_row_i, anchor_j)


def constrain_logprobs_to_jaw(det_logprobs: np.ndarray, fdi_seq: list[int]) -> np.ndarray:
    """
    Create a constrained version of logprobs where only teeth from fdi_seq are valid.
    All other teeth get -inf (impossible).
    
    This ensures anatomically impossible assignments (e.g., tooth 18 in lower jaw) never happen.
    
    Args:
        det_logprobs: (N, 32) unconstrained log probabilities
        fdi_seq: List of valid FDI numbers for this jaw
    
    Returns:
        constrained_logprobs: (N, 32) with -inf for invalid teeth
    """
    N = det_logprobs.shape[0]
    constrained = np.full_like(det_logprobs, -np.inf)
    
    valid_indices = [FDI_TO_IDX[f] for f in fdi_seq]
    constrained[:, valid_indices] = det_logprobs[:, valid_indices]
    
    return constrained
