"""How close is the agent's edge choice to the top-K rule? (2026-12-09; used by rl/diagnose_removal.py)

Every function takes (n, E) bool keep masks with the same number of kept edges per subject at a forced level, or
per-subject counts for greedy-stopped masks, and returns aggregates only (means over subjects / pairs).

overlap      |agent kept ∩ reference kept| / k, with the reference keeping the same k edges per subject. A random
             choice gives keep = k/E in expectation.
excess       (overlap − keep) / (1 − keep): 0 = no closer to the reference than random, 1 = identical to it.
references   top_fc  = each subject's top-|raw FC| edges (the personal top-K rule)
             top_z   = each subject's top-|z| edges (deviation from the population; what the predictor sees)
             shared  = the population top-K (edges most often in train subjects' top-|FC|): is the agent personal?
pairwise_jaccard   mean Jaccard between the kept sets of different subjects (a sample): 1 = one mask for everyone
pos_frac     fraction of kept edges with positive raw FC
retention_corr     correlation across edges between how often the agent keeps an edge and how often top-K does
"""
import numpy as np
import torch


def keep_topk_by(scores, k):
    """(n, E) bool: each subject's k highest scores; k an int or an (n,) tensor of per-subject counts."""
    n, E = scores.shape
    rank = scores.argsort(dim=1, descending=True).argsort(dim=1)          # 0 = highest score
    k = torch.as_tensor(k, device=scores.device).reshape(-1, 1) if not isinstance(k, int) else k
    return rank < k


def overlap_excess(agent, reference):
    """(mean overlap, mean keep, mean excess) over subjects with 0 < k < E (excess undefined at 0 and E)."""
    E = agent.shape[1]
    k = agent.sum(1).float()
    ok = (k > 0) & (k < E)
    if not ok.any():
        return np.nan, np.nan, np.nan
    inter = (agent & reference).sum(1).float()[ok]
    k, keep = k[ok], k[ok] / E
    overlap = inter / k
    return overlap.mean().item(), keep.mean().item(), ((overlap - keep) / (1 - keep)).mean().item()


def pairwise_jaccard(masks, max_n=500, generator=None):
    """Mean Jaccard |A∩B| / |A∪B| over distinct pairs of a random sample of up to max_n masks (empty pairs skipped)."""
    n = masks.shape[0]
    if n < 2:
        return np.nan
    idx = torch.randperm(n, generator=generator)[:max_n].to(masks.device)
    m = masks[idx].float()
    inter = m @ m.T
    size = m.sum(1)
    union = size[:, None] + size[None, :] - inter
    off = ~torch.eye(len(idx), dtype=torch.bool, device=m.device) & (union > 0)
    return (inter[off] / union[off]).mean().item() if off.any() else np.nan


def pos_frac(masks, raw):
    """Fraction of kept edges (over all subjects) with positive raw FC."""
    kept = masks.sum().item()
    return ((masks & (raw > 0)).sum().item() / kept) if kept else np.nan


def retention_corr(agent, reference):
    """Pearson correlation across edges of the fraction of subjects keeping each edge."""
    a, b = agent.float().mean(0), reference.float().mean(0)
    if a.std() == 0 or b.std() == 0:
        return np.nan
    return torch.corrcoef(torch.stack([a, b]))[0, 1].item()


def removal_rank_corr(removal_step, scores):
    """Per-subject Spearman correlation between the step an edge was removed (ties = same step, average ranks) and
    its score rank (e.g. |raw FC|: > 0 = weaker edges go first, as in top-K). removal_step (n, E) long, edges never
    removed set to the last step + 1 by the caller. Returns (mean, SD) over subjects."""
    n, E = removal_step.shape
    steps = int(removal_step.max().item()) + 1
    counts = torch.zeros(n, steps, device=removal_step.device).scatter_add_(
        1, removal_step, torch.ones_like(removal_step, dtype=torch.float))
    before = counts.cumsum(1) - counts
    step_rank = (before + (counts + 1) / 2).gather(1, removal_step)        # average rank (1-based) of each tie group
    score_rank = scores.argsort(dim=1).argsort(dim=1).float() + 1          # 1 = lowest score
    a = step_rank - step_rank.mean(1, keepdim=True)
    b = score_rank - score_rank.mean(1, keepdim=True)
    rho = (a * b).sum(1) / (a.norm(dim=1) * b.norm(dim=1)).clamp_min(1e-12)
    return rho.mean().item(), rho.std().item()


def level_row(agent, refs, raw, generator=None):
    """Aggregates for one set of agent masks vs the reference masks keeping the same k per subject.
    refs: {name: (n, E) bool}, must contain 'top_fc'."""
    row = {}
    for name, ref in refs.items():
        overlap, keep, excess = overlap_excess(agent, ref)
        row[f'overlap_{name}'] = overlap
        row[f'excess_{name}'] = excess
    row['keep_frac'] = agent.float().mean().item()
    gen_state = generator.get_state() if generator is not None else None
    row['pairwise_jaccard_agent'] = pairwise_jaccard(agent, generator=generator)
    if gen_state is not None:   # the same sample of masks for agent and top-K
        generator.set_state(gen_state)
    row['pairwise_jaccard_top_fc'] = pairwise_jaccard(refs['top_fc'], generator=generator)
    row['pos_frac_agent'] = pos_frac(agent, raw)
    row['pos_frac_top_fc'] = pos_frac(refs['top_fc'], raw)
    row['retention_corr_top_fc'] = retention_corr(agent, refs['top_fc'])
    return row
