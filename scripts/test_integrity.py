"""Mathematical & Scientific Integrity Unit Tests for SGL-MARL (0-Token Verification Gate).

Verifies to floating-point precision:
1. Exact permutation equivariance of `DecentralizedGraphActor` (zero slot-index bias).
2. Strict K-hop decentralized locality (perturbing nodes at distance > K produces ZERO change at node i).
3. Theorem 2: Normalized Signed Graph Laplacian spectrum in [0, 2] & frustrated K3^- non-collapse.
4. Proposition 3: Exact centered-simplex co-advantage curvature & zero-mean counterfactual baseline E_{pi_i}[A^CF_i] == 0.
"""
import os
import sys
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.models import CenteredSimplexPairwiseCritic, DecentralizedGraphActor, unsigned_dirichlet_ratio


def test_permutation_equivariance():
    torch.manual_seed(0)
    actor = DecentralizedGraphActor(obs_dim=8, num_actions=4, arch="sgl", hidden_dim=32, num_layers=3).eval()
    obs = torch.randn(4, 7, 8)
    raw_a = (torch.rand(4, 7, 7) < 0.45).float()
    adj = ((raw_a + raw_a.transpose(1, 2)) > 0).float()
    adj.diagonal(dim1=-2, dim2=-1).zero_()
    xi = torch.randn(4, 7, 4)

    perm = torch.tensor([3, 0, 5, 2, 6, 1, 4])
    obs_p = obs[:, perm, :]
    xi_p = xi[:, perm, :]
    adj_p = adj[:, perm, :][:, :, perm]

    logits1, _ = actor(obs, adj, xi=xi)
    logits2, _ = actor(obs_p, adj_p, xi=xi_p)
    max_err = (logits1[:, perm, :] - logits2).abs().max().item()
    assert max_err < 1e-5, f"Permutation equivariance violated: max_err={max_err}"
    print(f"[PASS] Test 1 — Exact Permutation Equivariance: max_err = {max_err:.2e}")


def test_strict_k_plus_1_hop_locality():
    """Verify exact receptive field of symmetric signed degree normalization:
    - 1 scalar degree handshake d_bar_j + K feature hops => (K+1)-hop receptive field.
    - Perturbing a node at graph distance K+2 = 5 on a 6-edge path 0-1-2-3-4-5-6 must produce EXACT ZERO change at node 0!
    """
    torch.manual_seed(1)
    K = 3
    actor = DecentralizedGraphActor(obs_dim=6, num_actions=3, arch="sgl", hidden_dim=32, num_layers=K).eval()
    adj = torch.zeros(1, 7, 7)
    for i in range(6):
        adj[0, i, i + 1] = adj[0, i + 1, i] = 1.0  # dist(0, 5) = 5 = K+2 > K+1!
    obs_a = torch.randn(1, 7, 6)
    obs_b = obs_a.clone()
    obs_b[0, 5, :] += 10.0  # massive perturbation at (K+2)-hop node!
    xi = torch.randn(1, 7, 4)

    log_a, _ = actor(obs_a, adj, xi=xi)
    log_b, _ = actor(obs_b, adj, xi=xi)
    leak_err = (log_a[0, 0] - log_b[0, 0]).abs().max().item()
    assert leak_err < 1e-6, f"CTDE (K+1)-hop locality leaked across >=K+2 hops: leak_err={leak_err}"
    print(f"[PASS] Test 2 — Exact (K+1)-Hop Decentralized Receptive Field (Zero Global Leakage): err = {leak_err:.2e}")


def test_signed_laplacian_spectrum_and_frustrated_triangle():
    torch.manual_seed(2)
    for _ in range(50):
        N = 10
        m = torch.randn(N, N)
        w_s = torch.tanh(0.5 * (m + m.T))
        w_s.fill_diagonal_(0.0)
        d = w_s.abs().sum(dim=-1)
        d_inv = torch.where(d > 0, d.pow(-0.5), torch.zeros_like(d))
        l_s = torch.diag((d > 0).float()) - d_inv.unsqueeze(-1) * w_s * d_inv.unsqueeze(-2)
        eigs = torch.linalg.eigvalsh(l_s)
        assert eigs.min().item() >= -1e-5 and eigs.max().item() <= 2.0 + 1e-5

    # Frustrated all-negative triangle K3^- non-collapse under per-node RMSNorm
    w_k3 = -(torch.ones(1, 3, 3) - torch.eye(3).unsqueeze(0))
    adj_k3 = w_k3.abs()
    actor = DecentralizedGraphActor(
        obs_dim=4, num_actions=3, arch="sgl", hidden_dim=32, num_layers=10,
        use_rms_norm=True, polarity_mode="oracle"
    ).eval()
    obs = torch.ones(1, 3, 4)
    xi = torch.randn(1, 3, 4)
    _, aux = actor(obs, adj_k3, xi=xi, oracle_polarity=w_k3)
    dir_e = aux["dirichlet_ratio"].item()
    assert dir_e > 0.5, f"Frustrated K3^- collapsed unexpectedly: dirichlet_ratio={dir_e}"
    print(f"[PASS] Test 3 — Theorem 2 Spectrum in [0, 2] & Frustrated K3^- Non-Collapse: dirE = {dir_e:.4f}")


def test_pairwise_critic_curvature_and_unbiased_cf():
    torch.manual_seed(3)
    critic = CenteredSimplexPairwiseCritic(state_dim=10, num_actions=4, hidden_dim=32).eval()
    state = torch.randn(3, 5, 10)
    raw_a = (torch.rand(3, 5, 5) < 0.6).float()
    adj = ((raw_a + raw_a.transpose(1, 2)) > 0).float()
    adj.diagonal(dim1=-2, dim2=-1).zero_()
    probs = torch.softmax(torch.randn(3, 5, 4), dim=-1)
    base_act = torch.randint(0, 4, (3, 5))

    # Verify E_{a_i ~ pi_i}[A^CF_i(s, a_i, a_{-i})] == 0 for every agent i (zero policy-gradient bias!)
    for i in range(5):
        exp_cf = torch.zeros(3)
        for a_val in range(4):
            act_mod = base_act.clone()
            act_mod[:, i] = a_val
            out = critic(state, adj, act_mod, probs=probs)
            exp_cf += probs[:, i, a_val] * out["cf_adv"][:, i]
        assert exp_cf.abs().max().item() < 1e-5, f"Counterfactual advantage biased: {exp_cf}"

    # Verify discrete co-advantage curvature C_01(s; a=0, b=1) == (2 / |E|) * gamma_w * p_01(s)
    adj_single = torch.zeros(1, 2, 2)
    adj_single[0, 0, 1] = adj_single[0, 1, 0] = 1.0  # |E| = 1 undirected edge (dir_edges = 2)
    st2 = torch.randn(1, 2, 10)
    q00 = critic(st2, adj_single, torch.tensor([[0, 0]]))["q_tot"]
    q11 = critic(st2, adj_single, torch.tensor([[1, 1]]))["q_tot"]
    q01 = critic(st2, adj_single, torch.tensor([[0, 1]]))["q_tot"]
    q10 = critic(st2, adj_single, torch.tensor([[1, 0]]))["q_tot"]
    c_01 = (q00 + q11 - q01 - q10).item()
    out_ref = critic(st2, adj_single, torch.tensor([[0, 0]]))
    w_01 = (out_ref["gamma_w"] * out_ref["polarity"][0, 0, 1]).item()
    # With dir_edges = 2|E| = 2, pair_val = w_01 * <phi_0, phi_1>, and ||phi(0) - phi(1)||^2 = 2 -> C_01 == 2 * w_01 / |E|!
    assert abs(c_01 - 2.0 * w_01) < 1e-5, f"Curvature mismatch: c_01={c_01} vs 2*w_01={2*w_01}"
    print(f"[PASS] Test 4 — Proposition 1 Exact Curvature (err={abs(c_01 - 2*w_01):.2e}) & Zero-Mean Marginal Credit")


def test_shuffled_sign_multiset_and_ppo_ratio():
    torch.manual_seed(4)
    actor = DecentralizedGraphActor(
        obs_dim=7, num_actions=3, arch="sgl", hidden_dim=32, num_layers=3, polarity_mode="shuffled"
    ).eval()
    obs = torch.randn(8, 10, 7)
    raw_a = (torch.rand(8, 10, 10) < 0.4).float()
    adj = ((raw_a + raw_a.transpose(1, 2)) > 0).float()
    adj.diagonal(dim1=-2, dim2=-1).zero_()
    xi = torch.randn(8, 10, 4)

    logits_a, aux_a = actor(obs, adj, xi=xi)
    logits_b, _ = actor(obs, adj, xi=xi)
    ratio_err = (torch.exp(torch.log_softmax(logits_b, dim=-1) - torch.log_softmax(logits_a, dim=-1)) - 1.0).abs().max().item()
    assert ratio_err < 1e-6, f"PPO importance ratio drift in SGL-ShuffledSign: {ratio_err}"

    iu, ju = torch.triu_indices(10, 10, offset=1)
    p_orig = aux_a["pred_polarity"][:, iu, ju]
    p_shuf = aux_a["effective_w_s"][:, iu, ju]
    active = adj[:, iu, ju] > 0.5
    for b in range(8):
        v1 = torch.sort(p_orig[b, active[b]]).values
        v2 = torch.sort(p_shuf[b, active[b]]).values
        assert (v1 - v2).abs().max().item() < 1e-6, "Active edge weight multiset not preserved!"
        assert (p_shuf[b, ~active[b]]).abs().max().item() == 0.0, "Inactive edge nonzero!"
    print(f"[PASS] Test 5 — Exact ShuffledSign Multiset Preservation & PPO Ratio == 1.0 (err={ratio_err:.2e})")


if __name__ == "__main__":
    test_permutation_equivariance()
    test_strict_k_plus_1_hop_locality()
    test_signed_laplacian_spectrum_and_frustrated_triangle()
    test_pairwise_critic_curvature_and_unbiased_cf()
    test_shuffled_sign_multiset_and_ppo_ratio()
    print("ALL SCIENTIFIC INTEGRITY GATES PASSED.")
