"""Plackett–Luce removal distribution and the actor-critic."""
import itertools
import math

import pytest
import torch

from rl.policy import ActorCritic, NEG, removal_entropy, removal_log_prob, sample_removal

POLICY_CFG = {'embedding_dim': 8, 'demo_embed_dim': 4, 'hidden_channels': 16, 'heads': 2, 'gnn_num_layers': 2,
              'mlp_hidden': 16, 'init_stop_prob': 0.05}


def brute_force_ordered(logits, kept, order):
    p, remaining = 1.0, [i for i in range(len(logits)) if kept[i]]
    for i in order:
        w = torch.tensor([logits[j] for j in remaining]).exp()
        p *= (math.exp(logits[i]) / w.sum()).item()
        remaining.remove(i)
    return math.log(p)


def test_removal_log_prob_matches_enumeration():
    logits = torch.tensor([[0.3, -1.0, 2.0, 0.5, 1.1]])
    kept = torch.tensor([[True, True, True, False, True]])
    masked = logits.masked_fill(~kept, NEG)
    total = 0.0
    for order in itertools.permutations([0, 1, 2, 4], 2):
        lp = removal_log_prob(masked, torch.tensor([order]), kept).item()
        assert lp == pytest.approx(brute_force_ordered(logits[0].tolist(), kept[0].tolist(), order), abs=1e-5)
        total += math.exp(lp)
    assert total == pytest.approx(1.0, abs=1e-5)   # a distribution over ordered pairs of kept edges


def test_removal_log_prob_padding():
    logits = torch.tensor([[0.3, -1.0, 2.0, 0.5], [1.0, 0.0, -0.5, 0.2]])
    kept = torch.ones(2, 4, dtype=torch.bool)
    full = removal_log_prob(logits, torch.tensor([[2, 0, 1], [0, 3, 1]]), kept)
    padded = removal_log_prob(logits, torch.tensor([[2, 0, -1], [0, 3, 1]]), kept)
    two = removal_log_prob(logits[:1], torch.tensor([[2, 0]]), kept[:1])
    assert padded[0].item() == pytest.approx(two.item(), abs=1e-6)
    assert padded[1].item() == pytest.approx(full[1].item(), abs=1e-6)


def test_gumbel_top_m_frequencies():
    logits = torch.tensor([[1.0, 0.0, -1.0, 0.5]]).repeat(40000, 1)
    g = torch.Generator().manual_seed(0)
    order = sample_removal(logits, 1, generator=g)
    freq = torch.bincount(order[:, 0], minlength=4).float() / len(order)
    assert torch.allclose(freq, logits[0].softmax(0), atol=0.01)
    order2 = sample_removal(logits[:20000], 2, generator=g)
    first_two = (order2[:, 0] == 0) & (order2[:, 1] == 3)
    expected = math.exp(removal_log_prob(logits[:1], torch.tensor([[0, 3]]), torch.ones(1, 4, dtype=torch.bool)))
    assert first_two.float().mean().item() == pytest.approx(expected, abs=0.01)
    greedy = sample_removal(logits[:1], 2, greedy=True)
    assert greedy.tolist() == [[0, 3]]


def test_removal_entropy_range():
    kept = torch.tensor([[True, True, True, True], [True, True, False, False]])
    uniform = torch.zeros(2, 4)
    h = removal_entropy(uniform, kept)
    assert torch.allclose(h, torch.ones(2), atol=1e-5)
    peaked = torch.tensor([[50.0, 0, 0, 0], [50.0, 0, 0, 0]])
    assert (removal_entropy(peaked, kept) < 1e-3).all()


@pytest.fixture
def policy_setup(fc21):
    edge_list, X = fc21
    torch.manual_seed(0)
    policy = ActorCritic(POLICY_CFG, 21, 3, torch.tensor(edge_list), n_steps=20)
    edge_vals = torch.tensor(X)
    demo = torch.randn(len(X), 3)
    return policy, edge_vals, demo, len(edge_list)


def test_act_and_evaluate_agree(policy_setup):
    policy, edge_vals, demo, E = policy_setup
    mask = torch.ones(len(edge_vals), E, dtype=torch.bool)
    mask[:, :20] = False
    g = torch.Generator().manual_seed(0)
    stop, order, logp, value = policy.act(edge_vals, mask, 2, demo, 10, generator=g)
    assert order.shape == (len(edge_vals), 10) and value.shape == (len(edge_vals),)
    assert (order >= 20).all()                                     # never picks an already-removed edge
    assert all(len(set(r)) == 10 for r in order.tolist())          # without replacement
    lp2, ent, v2 = policy.evaluate_actions(edge_vals, mask, torch.full((len(edge_vals),), 2), demo, stop, order)
    assert torch.allclose(logp, lp2, atol=1e-5) and torch.allclose(value, v2, atol=1e-5)
    assert torch.isfinite(ent).all()
    # Initial STOP probability is close to init_stop_prob
    _, stop_logit = policy.policy_logits(edge_vals, mask, 2, demo)
    assert torch.allclose(torch.sigmoid(stop_logit), torch.full_like(stop_logit, 0.05), atol=0.02)


def test_forced_last_step_and_gradients(policy_setup):
    policy, edge_vals, demo, E = policy_setup
    B = len(edge_vals)
    mask = torch.zeros(B, E, dtype=torch.bool)
    mask[:, :10] = True                       # last step: remove all 10 remaining edges
    stop = torch.zeros(B, dtype=torch.bool)
    order = torch.arange(10).repeat(B, 1)
    _, stop_logit = policy.policy_logits(edge_vals, mask, 19, demo)
    logp, ent, value = policy.evaluate_actions(edge_vals, mask, torch.full((B,), 19), demo, stop, order)
    assert torch.allclose(logp, torch.nn.functional.logsigmoid(-stop_logit), atol=1e-6)
    # Mixed minibatch (different steps, padded orders) backpropagates finite gradients
    mask2 = torch.ones(B, E, dtype=torch.bool)
    order2 = torch.full((B, 12), -1)
    order2[:, :10] = torch.arange(10)
    t = torch.tensor([0, 19] * (B // 2))
    m = torch.where(t[:, None] == 19, mask, mask2)
    stop2 = torch.tensor([True, False] * (B // 2))
    lp, ent, v = policy.evaluate_actions(edge_vals, m, t, demo, stop2, order2)
    (lp.sum() + ent.sum() + v.sum()).backward()
    for p in policy.parameters():
        if p.grad is not None:
            assert torch.isfinite(p.grad).all()


# ---- Edge features (rl.policy.edge_features, v4) and the STOP warmup (freeze_stop) ----
import numpy as np   # noqa: E402

FEATURES = ['z', 'sign', 'abs']


def scaler(E, seed=1):
    rng = np.random.default_rng(seed)
    return rng.normal(0.2, 0.3, E).astype(np.float32), rng.uniform(0.1, 0.5, E).astype(np.float32)


def make_policy(edge_list, features=None, seed=0, **cfg):
    torch.manual_seed(seed)
    c = {**POLICY_CFG, **cfg}
    if features is not None:
        c['edge_features'] = features
    return ActorCritic(c, 21, 3, torch.tensor(edge_list), n_steps=20, edge_scaler=scaler(len(edge_list)))


def test_edge_inputs_match_hand_computation(fc21):
    edge_list, X = fc21
    policy = make_policy(edge_list, FEATURES)
    z = torch.tensor(X)
    mean, scale = scaler(len(edge_list))
    raw = X * scale + mean
    rms = np.sqrt((scale ** 2 + mean ** 2).mean())
    feats = policy.edge_inputs(z)
    assert feats.shape == (len(X), len(edge_list), 3)
    assert torch.allclose(feats[..., 0], z)
    assert torch.equal(feats[..., 1], torch.sign(torch.tensor(raw)))
    assert torch.allclose(feats[..., 2], torch.tensor(np.abs(raw) / rms), atol=1e-6)
    assert torch.allclose(feats[..., 1] * feats[..., 2] * policy.fc_rms, torch.tensor(raw), atol=1e-5)   # exact split
    assert policy.edge_inputs(feats) is feats   # precomputed features pass through


def test_default_features_are_the_v3_policy(fc21):
    """No edge_features key = ['z']: same parameter shapes as before (old checkpoints load), and the scaler buffers are
    not part of the state dict."""
    edge_list, _ = fc21
    old = make_policy(edge_list)
    explicit = make_policy(edge_list, ['z'])
    assert old.edge_features == ['z']
    assert {k: v.shape for k, v in old.state_dict().items()} == {k: v.shape for k, v in explicit.state_dict().items()}
    assert old.edge_head[0].in_features == 2 * 16 + 1 + old.actor.context_dim
    new = make_policy(edge_list, FEATURES)
    assert new.edge_head[0].in_features == 2 * 16 + 3 + new.actor.context_dim
    assert not any('edge_mean' in k or 'edge_scale' in k or 'fc_rms' in k for k in new.state_dict())
    explicit.load_state_dict(old.state_dict())   # a v3 checkpoint loads into a ['z'] policy
    with pytest.raises(ValueError):
        ActorCritic({**POLICY_CFG, 'edge_features': ['z', 'abs']}, 21, 3, torch.tensor(edge_list), n_steps=20)
    with pytest.raises(ValueError):
        make_policy(edge_list, ['z', 'magnitude'])


def test_precomputed_features_give_same_outputs(fc21):
    edge_list, X = fc21
    policy = make_policy(edge_list, FEATURES)
    z, demo = torch.tensor(X), torch.randn(len(X), 3)
    mask = torch.ones(len(X), len(edge_list), dtype=torch.bool)
    mask[:, ::3] = False
    logits, stop = policy.policy_logits(z, mask, 4, demo)
    logits2, stop2 = policy.policy_logits(policy.edge_inputs(z), mask, 4, demo)
    assert torch.allclose(logits, logits2) and torch.allclose(stop, stop2)
    assert torch.allclose(policy.value(z, mask, 4, demo), policy.value(policy.edge_inputs(z), mask, 4, demo))
    assert (logits[~mask] == NEG).all()


def test_freeze_stop_is_constant_and_gets_no_gradient(fc21):
    edge_list, X = fc21
    policy = make_policy(edge_list, FEATURES)
    z, demo = torch.tensor(X), torch.randn(len(X), 3)
    mask = torch.ones(len(X), len(edge_list), dtype=torch.bool)
    policy.freeze_stop = True
    _, stop_logit = policy.policy_logits(z, mask, 0, demo)
    assert torch.allclose(torch.sigmoid(stop_logit), torch.full((len(X),), 0.05))
    stop = torch.tensor([True, False] * (len(X) // 2))
    order = torch.arange(10).repeat(len(X), 1)
    lp, ent, v = policy.evaluate_actions(z, mask, torch.zeros(len(X), dtype=torch.long), demo, stop, order)
    (lp.sum() + ent.sum() + v.sum()).backward()
    assert all(p.grad is None for p in policy.stop_head.parameters())
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in policy.edge_head.parameters())
    policy.zero_grad()
    policy.freeze_stop = False
    lp, ent, v = policy.evaluate_actions(z, mask, torch.zeros(len(X), dtype=torch.long), demo, stop, order)
    lp.sum().backward()
    assert all(p.grad is not None for p in policy.stop_head.parameters())


# ---- Greedy STOP rules (rl.greedy_stop) and fixed keep (rl.fixed_keep), 2026-12-07 ----
def constant_stop_policy(edge_list, p, **kwargs):
    """Policy whose STOP probability is exactly p everywhere."""
    torch.manual_seed(0)
    policy = ActorCritic(POLICY_CFG, 21, 3, torch.tensor(edge_list), n_steps=20, **kwargs)
    with torch.no_grad():
        policy.stop_head[-1].weight.zero_()
        policy.stop_head[-1].bias.fill_(math.log(p / (1 - p)))
    return policy


def test_greedy_stop_rules(fc21):
    """Constant p_stop = 0.2: threshold (p >= 0.5) never stops; median stops at the first t with
    P(stopped by t) = 1 − 0.8^(t+1) >= 0.5, i.e. t = 3. With p = 0.7 both rules stop at step 0."""
    edge_list, X = fc21
    edge_vals, demo = torch.tensor(X), torch.randn(len(X), 3)
    B, E = len(X), len(edge_list)
    mask = torch.ones(B, E, dtype=torch.bool)
    policy = constant_stop_policy(edge_list, 0.2)
    for rule, expect in (('threshold', [False] * 6), ('median', [False, False, False, True, True, True])):
        log_surv = torch.zeros(B)
        for t, want in enumerate(expect):
            stop, order, log_surv = policy.greedy_action(edge_vals, mask, t, demo, 10, log_surv, rule)
            assert (stop == want).all(), (rule, t)
            assert order.shape == (B, 10)
    policy = constant_stop_policy(edge_list, 0.7)
    for rule in ('threshold', 'median'):
        assert policy.greedy_action(edge_vals, mask, 0, demo, 10, torch.zeros(B), rule)[0].all()
    with pytest.raises(ValueError):
        policy.greedy_action(edge_vals, mask, 0, demo, 10, torch.zeros(B), 'mode')


def test_threshold_rule_is_the_old_greedy_act(policy_setup):
    """greedy_action('threshold') = act(greedy=True) (the v1-v4 greedy action), so old results reproduce."""
    policy, edge_vals, demo, E = policy_setup
    mask = torch.ones(len(edge_vals), E, dtype=torch.bool)
    mask[:, :30] = False
    with torch.no_grad():   # p_stop varies across subjects, around 0.5
        policy.stop_head[-1].weight.normal_(0, 1.0)
        policy.stop_head[-1].bias.zero_()
        policy.stop_head[-1].bias -= policy.policy_logits(edge_vals, mask, 3, demo)[1].median()
    stop, order, _, _ = policy.act(edge_vals, mask, 3, demo, 10, greedy=True, with_value=False)
    stop2, order2, _ = policy.greedy_action(edge_vals, mask, 3, demo, 10, torch.zeros(len(edge_vals)))
    assert 0 < stop.sum() < len(stop)
    assert torch.equal(stop, stop2) and torch.equal(order, order2)


def test_fixed_keep_forces_stop(fc21):
    """fixed_stop_step = 4: STOP never before step 4 and always at it (sampled and greedy, both rules), STOP log-probs
    and H(STOP) are exactly 0, act and evaluate agree, and the STOP head gets no gradient."""
    edge_list, X = fc21
    edge_vals, demo = torch.tensor(X), torch.randn(len(X), 3)
    B, E = len(X), len(edge_list)
    policy = constant_stop_policy(edge_list, 0.9, fixed_stop_step=4)   # the STOP head would stop at once
    mask = torch.ones(B, E, dtype=torch.bool)
    g = torch.Generator().manual_seed(0)
    for t, want in ((0, False), (3, False), (4, True)):
        stop, order, logp, _ = policy.act(edge_vals, mask, t, demo, 10, generator=g)
        assert (stop == want).all(), t
        for rule in ('threshold', 'median'):
            assert (policy.greedy_action(edge_vals, mask, t, demo, 10, torch.zeros(B), rule)[0] == want).all()
        tt = torch.full((B,), t)
        lp, ent, _ = policy.evaluate_actions(edge_vals, mask, tt, demo, stop, order)
        assert torch.allclose(lp, logp, atol=1e-5)
        if want:
            assert (lp == 0).all() and (ent == 0).all()   # no choice at the forced STOP
        else:   # log π = removal log-prob only (log(1 − p_stop) = 0), entropy = removal entropy only
            logits, _ = policy.policy_logits(edge_vals, mask, t, demo)
            assert torch.allclose(lp, removal_log_prob(logits, order, mask), atol=1e-5)
            assert torch.allclose(ent, removal_entropy(logits, mask), atol=1e-5)
    t = torch.tensor([2, 4] * (B // 2))
    stop = t >= 4
    order = sample_removal(policy.policy_logits(edge_vals, mask, t, demo)[0], 10)
    lp, ent, v = policy.evaluate_actions(edge_vals, mask, t, demo, stop, order)
    (lp.sum() + ent.sum() + v.sum()).backward()
    assert all(p.grad is None or (p.grad == 0).all() for p in policy.stop_head.parameters())
    assert policy.edge_head[0].weight.grad.abs().sum() > 0
    for bad in (0, 20, 25):
        with pytest.raises(ValueError):
            ActorCritic(POLICY_CFG, 21, 3, torch.tensor(edge_list), n_steps=20, fixed_stop_step=bad)


def test_fixed_keep_config():
    from rl.setup import agent_variant, fixed_stop_step, greedy_stop_rule
    assert fixed_stop_step({'n_steps': 20}) is None
    assert [fixed_stop_step({'n_steps': 20, 'fixed_keep': k}) for k in (0.8, 0.6, 0.4, 0.95)] == [4, 8, 12, 1]
    for bad in (0.0, 1.0, 0.83):
        with pytest.raises(ValueError):
            fixed_stop_step({'n_steps': 20, 'fixed_keep': bad})
    assert greedy_stop_rule({}) == 'threshold' and greedy_stop_rule({'greedy_stop': 'median'}) == 'median'
    with pytest.raises(ValueError):
        greedy_stop_rule({'greedy_stop': 'mode'})
    assert agent_variant({'rl': {'variant': 'median'}}) == 'median'
    assert agent_variant({'rl': {'variant': 'median', 'agent_variant': 'main'}}) is None
    assert agent_variant({'rl': {'variant': 'x', 'agent_variant': 's1'}}) == 's1'
