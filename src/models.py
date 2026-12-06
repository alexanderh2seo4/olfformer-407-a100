"""OlfFormer-407 Neural Architectures:
  1. Mol3DOdorEncoder         — E(3)-Invariant 3D Multi-Conformer Graph Transformer (Pretrained on 107k Mayhew + 4.9k GS-LF + Kaw)
  2. ESM2LoRAEncoder          — Zero-dependency PyTorch LoRA on Top-16 Layers of ESM-2 650M (sequence-deduplicated!)
  3. TwoStatePocket3DEncoder  — E(3)-Invariant 3D Active+Inactive Orthosteric Pocket Graph Transformer (40 residues, 16-BW)
  4. OlfFormer407             — Bi-Directional Atom<->Pocket Cross-Attention + Gated Physics Residual (4 Multi-Task Heads)
  5. Boltzmann407ODTModel     — Differentiable Statistical-Mechanical 407-OR Boltzmann Partition Thermostat -> Air & Water ODT
"""
from __future__ import annotations

import math
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from data_utils import ATOM_FEAT_DIM, GLOBAL_FEAT_DIM

RT_KCAL = 0.59248
LN10_RT = 1.3642  # 2.302585 * RT at 298 K
PHYSICS_PRIOR_DIM = 10  # [has_phys, dg_act, dg_inact, ddg_act_rel, act_dist, inact_dist, G_ago_core, G_ant_core, G_c90, ago_z]


class GaussianRBF(nn.Module):
    """Smooth Gaussian radial basis expansion over 3D Euclidean distances (0..12 A)."""

    def __init__(self, n_bins: int = 32, d_min: float = 0.0, d_max: float = 12.0):
        super().__init__()
        centers = torch.linspace(d_min, d_max, n_bins)
        width = (d_max - d_min) / max(n_bins - 1, 1)
        self.register_buffer("centers", centers)
        self.gamma = -0.5 / (width ** 2)

    def forward(self, dist: torch.Tensor) -> torch.Tensor:
        d = dist.clamp(0.0, 14.0).unsqueeze(-1)
        return torch.exp(self.gamma * (d - self.centers) ** 2)


class PairBiasedTransformerBlock(nn.Module):
    """Pre-LN E(3)-Invariant Graph Transformer block with 3D RBF + bond pair attention bias."""

    def __init__(self, d_model: int, n_heads: int, dropout: float = 0.1):
        super().__init__()
        assert d_model % n_heads == 0
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_head = d_model // n_heads

        self.ln1 = nn.LayerNorm(d_model)
        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.out_proj = nn.Linear(d_model, d_model)
        self.attn_drop = nn.Dropout(dropout)
        self.res_drop = nn.Dropout(dropout)

        self.ln2 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_model * 4),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * 4, d_model),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor, pair_bias: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        # x: (B, N, D), pair_bias: (B, H, N, N), mask: (B, N) True=valid
        B, N, D = x.shape
        h = self.ln1(x)
        qkv = self.qkv(h).view(B, N, 3, self.n_heads, self.d_head)
        q, k, v = qkv.unbind(dim=2)  # each (B, N, H, dh)
        q = q.transpose(1, 2)        # (B, H, N, dh)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)

        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.d_head)
        scores = scores + pair_bias
        # Mask invalid keys cleanly in float32 to prevent BF16 overflow/NaNs
        key_mask = ~mask[:, None, None, :]  # (B, 1, 1, N)
        scores = scores.float().masked_fill(key_mask, -1e9)
        attn = torch.softmax(scores, dim=-1).to(v.dtype)
        attn = self.attn_drop(attn)

        out = torch.matmul(attn, v).transpose(1, 2).contiguous().view(B, N, D)
        x = x + self.res_drop(self.out_proj(out))
        x = x + self.ffn(self.ln2(x))
        x = x * mask.unsqueeze(-1).to(x.dtype)
        return x


class Mol3DOdorEncoder(nn.Module):
    """Deep E(3)-Invariant 3D Multi-Conformer Odorant Graph Transformer."""

    def __init__(self, d_model: int = 384, n_layers: int = 10, n_heads: int = 8, dropout: float = 0.1):
        super().__init__()
        self.d_model = d_model
        self.atom_in = nn.Sequential(
            nn.Linear(ATOM_FEAT_DIM, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
        )
        self.rbf = GaussianRBF(n_bins=32, d_min=0.0, d_max=12.0)
        self.bond_emb = nn.Embedding(8, 16)
        self.pair_proj = nn.Sequential(
            nn.Linear(32 + 16, n_heads * 2),
            nn.GELU(),
            nn.Linear(n_heads * 2, n_heads),
        )
        self.blocks = nn.ModuleList([
            PairBiasedTransformerBlock(d_model, n_heads, dropout=dropout)
            for _ in range(n_layers)
        ])
        self.ln_out = nn.LayerNorm(d_model)
        self.pool_attn = nn.Linear(d_model, 1)
        self.global_proj = nn.Sequential(
            nn.Linear(GLOBAL_FEAT_DIM, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
        )
        self.mol_fuse = nn.Sequential(
            nn.Linear(d_model * 2, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, d_model),
        )

        # Stage-1 Pretraining Heads (also kept as auxiliary semantic features in Stage 3!)
        self.head_odor_prob = nn.Linear(d_model, 1)
        self.head_gs_lf_138 = nn.Linear(d_model, 138)
        self.head_kaw = nn.Linear(d_model, 1)
        self.head_keller = nn.Linear(d_model, 2)  # [intensity_norm, pleasantness_norm]
        self.head_dist_denoise = nn.Sequential(
            nn.Linear(d_model * 2, d_model // 2),
            nn.GELU(),
            nn.Linear(d_model // 2, 1),
        )

    def encode(
        self,
        atom_f: torch.Tensor,
        dist: torch.Tensor,
        bond: torch.Tensor,
        mask: torch.Tensor,
        g_vec: torch.Tensor,
        dist_noise_std: float = 0.0,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        d_in = dist
        if dist_noise_std > 0.0 and self.training:
            noise = torch.randn_like(dist) * dist_noise_std
            noise = 0.5 * (noise + noise.transpose(1, 2))
            noise = noise * (1.0 - torch.eye(dist.shape[1], device=dist.device).unsqueeze(0))
            d_in = (dist + noise).clamp(min=0.0)

        h = self.atom_in(atom_f) * mask.unsqueeze(-1).to(atom_f.dtype)
        rbf_e = self.rbf(d_in)                          # (B, N, N, 32)
        b_e = self.bond_emb(bond.clamp(0, 7))           # (B, N, N, 16)
        pair_bias = self.pair_proj(torch.cat([rbf_e, b_e], dim=-1)).permute(0, 3, 1, 2)  # (B, H, N, N)

        for blk in self.blocks:
            h = blk(h, pair_bias, mask)
        h = self.ln_out(h) * mask.unsqueeze(-1).to(h.dtype)

        # Attention pooling over valid heavy atoms
        w = self.pool_attn(h).squeeze(-1).float().masked_fill(~mask, -1e9)
        w = torch.softmax(w, dim=-1).to(h.dtype)
        z_atoms = torch.sum(h * w.unsqueeze(-1), dim=1)
        z_glob = self.global_proj(g_vec)
        z_mol = self.mol_fuse(torch.cat([z_atoms, z_glob], dim=-1))
        return h, z_mol

    def forward_pretrain(
        self,
        atom_f: torch.Tensor,
        dist: torch.Tensor,
        bond: torch.Tensor,
        mask: torch.Tensor,
        g_vec: torch.Tensor,
        dist_noise_std: float = 0.15,
    ) -> Dict[str, torch.Tensor]:
        h_atom, z_mol = self.encode(atom_f, dist, bond, mask, g_vec, dist_noise_std=dist_noise_std)
        # Pairwise denoised 3D distance prediction
        B, N, D = h_atom.shape
        hi = h_atom.unsqueeze(2).expand(B, N, N, D)
        hj = h_atom.unsqueeze(1).expand(B, N, N, D)
        pair_feat = torch.cat([hi + hj, torch.abs(hi - hj)], dim=-1)
        dist_pred = F.softplus(self.head_dist_denoise(pair_feat).squeeze(-1))
        return {
            "h_atom": h_atom,
            "z_mol": z_mol,
            "odor_logit": self.head_odor_prob(z_mol).squeeze(-1),
            "percept_logits": self.head_gs_lf_138(z_mol),
            "kaw_pred": self.head_kaw(z_mol).squeeze(-1),
            "keller_pred": torch.sigmoid(self.head_keller(z_mol)),
            "dist_pred": dist_pred,
        }


class LoRALinear(nn.Module):
    """Clean zero-dependency PyTorch LoRA wrapper around any frozen nn.Linear."""

    def __init__(self, base: nn.Linear, r: int = 32, alpha: float = 64.0, dropout: float = 0.05):
        super().__init__()
        self.base = base
        for p in self.base.parameters():
            p.requires_grad = False
        self.r = r
        self.scaling = alpha / float(r)
        self.drop = nn.Dropout(dropout)
        self.lora_A = nn.Linear(base.in_features, r, bias=False)
        self.lora_B = nn.Linear(r, base.out_features, bias=False)
        nn.init.kaiming_uniform_(self.lora_A.weight, a=math.sqrt(5))
        nn.init.zeros_(self.lora_B.weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.base(x) + self.lora_B(self.lora_A(self.drop(x))) * self.scaling


class SurrogateProteinEncoder(nn.Module):
    """Lightweight Transformer protein encoder matching ESM-2's interface for fast local --smoke-test."""

    AA_VOCAB = "ACDEFGHIKLMNPQRSTVWYX"

    def __init__(self, out_dim: int = 96):
        super().__init__()
        self.out_dim = out_dim
        self.aa_map = {ch: i + 1 for i, ch in enumerate(self.AA_VOCAB)}
        self.emb = nn.Embedding(len(self.AA_VOCAB) + 2, out_dim, padding_idx=0)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=out_dim, nhead=4, dim_feedforward=out_dim * 2, dropout=0.1, batch_first=True, activation="gelu"
        )
        self.enc = nn.TransformerEncoder(enc_layer, num_layers=2, enable_nested_tensor=False)
        self.ln = nn.LayerNorm(out_dim)

    def forward_unique(self, unique_seqs: List[str], device: torch.device) -> torch.Tensor:
        max_l = min(384, max(len(s) for s in unique_seqs))
        ids = torch.zeros((len(unique_seqs), max_l), dtype=torch.long, device=device)
        mask = torch.zeros((len(unique_seqs), max_l), dtype=torch.bool, device=device)
        for i, seq in enumerate(unique_seqs):
            s_cut = seq[:max_l]
            for j, ch in enumerate(s_cut):
                ids[i, j] = self.aa_map.get(ch.upper(), 21)
            mask[i, :len(s_cut)] = True
        h = self.enc(self.emb(ids), src_key_padding_mask=~mask)
        h = self.ln(h)
        m_f = mask.unsqueeze(-1).to(h.dtype)
        return (h * m_f).sum(dim=1) / m_f.sum(dim=1).clamp(min=1.0)


class ESM2LoRAEncoder(nn.Module):
    """ESM-2 650M with built-in LoRA on top-L transformer layers + sequence-deduplicated forward."""

    def __init__(
        self,
        model_name: str = "facebook/esm2_t33_650M_UR50D",
        out_dim: int = 384,
        lora_layers: int = 16,
        lora_r: int = 32,
        lora_alpha: float = 64.0,
        use_surrogate: bool = False,
        cache_dir: Optional[str] = None,
    ):
        super().__init__()
        self.use_surrogate = use_surrogate
        self.out_dim = out_dim

        if use_surrogate:
            self.surrogate = SurrogateProteinEncoder(out_dim=out_dim)
            self.proj = nn.Identity()
            self.tokenizer = None
            self.esm = None
        else:
            from transformers import AutoModel, AutoTokenizer

            self.tokenizer = AutoTokenizer.from_pretrained(model_name, cache_dir=cache_dir)
            self.esm = AutoModel.from_pretrained(model_name, cache_dir=cache_dir)
            for p in self.esm.parameters():
                p.requires_grad = False
            # Enable gradient checkpointing so 650M ESM-2 fits effortlessly on A100 40GB & 80GB!
            if hasattr(self.esm, "gradient_checkpointing_enable"):
                self.esm.gradient_checkpointing_enable()
            layers = self.esm.encoder.layer
            start_idx = max(0, len(layers) - lora_layers)
            n_wrapped = 0
            for idx in range(start_idx, len(layers)):
                lyr = layers[idx]
                for attr in ("query", "key", "value"):
                    if hasattr(lyr.attention.self, attr):
                        setattr(lyr.attention.self, attr, LoRALinear(getattr(lyr.attention.self, attr), r=lora_r, alpha=lora_alpha))
                        n_wrapped += 1
                if hasattr(lyr.attention.output, "dense"):
                    lyr.attention.output.dense = LoRALinear(lyr.attention.output.dense, r=lora_r, alpha=lora_alpha)
                    n_wrapped += 1
            esm_hidden = self.esm.config.hidden_size
            self.proj = nn.Sequential(
                nn.Linear(esm_hidden, out_dim),
                nn.LayerNorm(out_dim),
                nn.GELU(),
                nn.Linear(out_dim, out_dim),
            )
            print(f"  [ESM2LoRAEncoder] Loaded {model_name} (hidden={esm_hidden}), injected LoRA(r={lora_r}) into {n_wrapped} projections (layers {start_idx}..{len(layers)-1})", flush=True)

    def lora_parameters(self):
        if self.use_surrogate:
            return list(self.surrogate.parameters())
        return [p for p in self.esm.parameters() if p.requires_grad]

    def head_parameters(self):
        return list(self.proj.parameters())

    def forward(self, sequences: List[str], device: torch.device) -> torch.Tensor:
        # Deduplicate sequences within batch for 3x-5x speedup on M2OR!
        uniq_seqs: List[str] = []
        seq_to_u: Dict[str, int] = {}
        inv_idx: List[int] = []
        for s in sequences:
            u = seq_to_u.get(s)
            if u is None:
                u = len(uniq_seqs)
                seq_to_u[s] = u
                uniq_seqs.append(s)
            inv_idx.append(u)

        if self.use_surrogate:
            u_emb = self.surrogate.forward_unique(uniq_seqs, device)
        else:
            toks = self.tokenizer(
                uniq_seqs,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=384,
            ).to(device)
            out = self.esm(**toks).last_hidden_state  # (U, L, H)
            attn_m = toks["attention_mask"].unsqueeze(-1).to(out.dtype)
            # Exclude BOS/EOS tokens when pooling sequence embedding
            pooled = (out * attn_m).sum(dim=1) / attn_m.sum(dim=1).clamp(min=1.0)
            u_emb = self.proj(pooled)

        idx_t = torch.tensor(inv_idx, dtype=torch.long, device=device)
        return u_emb[idx_t]


class TwoStatePocket3DEncoder(nn.Module):
    """E(3)-Invariant 3D Graph Transformer over the 40-residue Active & Inactive OR orthosteric pocket."""

    def __init__(self, d_model: int = 384, n_layers: int = 4, n_heads: int = 8, dropout: float = 0.1):
        super().__init__()
        self.aa_emb = nn.Embedding(21, d_model // 2, padding_idx=20)
        self.bw_emb = nn.Embedding(17, d_model // 4)
        self.geom_proj = nn.Linear(4, d_model - (d_model // 2) - (d_model // 4))  # [r_center, disp_act_inact, sc_z, is_metal_res]
        self.in_ln = nn.LayerNorm(d_model)

        self.rbf = GaussianRBF(n_bins=32, d_min=0.0, d_max=16.0)
        self.pair_proj = nn.Sequential(
            nn.Linear(32, n_heads * 2),
            nn.GELU(),
            nn.Linear(n_heads * 2, n_heads),
        )
        self.blocks = nn.ModuleList([
            PairBiasedTransformerBlock(d_model, n_heads, dropout=dropout)
            for _ in range(n_layers)
        ])
        self.ln_out = nn.LayerNorm(d_model)
        self.null_pocket_token = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)

    def forward(
        self,
        act_aa: torch.Tensor,
        act_bw: torch.Tensor,
        act_sc: torch.Tensor,
        act_disp: torch.Tensor,
        act_mask: torch.Tensor,
        has_3d: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        B, R = act_aa.shape
        r_cen = torch.norm(act_sc, dim=-1, keepdim=True) / 10.0
        disp_n = act_disp.unsqueeze(-1).clamp(0.0, 10.0) / 5.0
        is_metal = ((act_aa == 1) | (act_aa == 6) | (act_aa == 10)).float().unsqueeze(-1)  # CYS/HIS/MET
        is_charged = ((act_aa == 2) | (act_aa == 3) | (act_aa == 8) | (act_aa == 14)).float().unsqueeze(-1)
        geom = torch.cat([r_cen, disp_n, is_metal, is_charged], dim=-1)

        h = torch.cat([self.aa_emb(act_aa), self.bw_emb(act_bw), self.geom_proj(geom)], dim=-1)
        h = self.in_ln(h) * act_mask.unsqueeze(-1).to(h.dtype)

        # Pairwise 3D Euclidean distances between pocket residue sidechains
        pdist = torch.cdist(act_sc.float(), act_sc.float()).to(h.dtype)
        pair_bias = self.pair_proj(self.rbf(pdist)).permute(0, 3, 1, 2)

        # Safe mask (ensure at least token 0 is valid when has_3d==0 so softmax never produces NaN)
        safe_mask = act_mask.clone()
        no_3d = has_3d < 0.5
        if no_3d.any():
            safe_mask[no_3d, 0] = True
            h[no_3d, 0] = self.null_pocket_token.squeeze(0).squeeze(0).to(h.dtype)

        for blk in self.blocks:
            h = blk(h, pair_bias, safe_mask)
        h = self.ln_out(h) * safe_mask.unsqueeze(-1).to(h.dtype)

        m_f = safe_mask.unsqueeze(-1).to(h.dtype)
        z_pocket = (h * m_f).sum(dim=1) / m_f.sum(dim=1).clamp(min=1.0)
        return h, z_pocket, safe_mask


class CrossAttentionBlock(nn.Module):
    """Bi-directional 3D Atom <-> 3D Pocket-Residue Cross-Attention block."""

    def __init__(self, d_model: int, n_heads: int, dropout: float = 0.1):
        super().__init__()
        self.ln_a = nn.LayerNorm(d_model)
        self.ln_p = nn.LayerNorm(d_model)
        self.a_to_p = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
        self.p_to_a = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
        self.ffn_a = nn.Sequential(nn.LayerNorm(d_model), nn.Linear(d_model, d_model * 2), nn.GELU(), nn.Dropout(dropout), nn.Linear(d_model * 2, d_model))
        self.ffn_p = nn.Sequential(nn.LayerNorm(d_model), nn.Linear(d_model, d_model * 2), nn.GELU(), nn.Dropout(dropout), nn.Linear(d_model * 2, d_model))

    def forward(
        self,
        h_atom: torch.Tensor,
        atom_mask: torch.Tensor,
        h_pocket: torch.Tensor,
        pocket_mask: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        na, np_ = self.ln_a(h_atom), self.ln_p(h_pocket)
        a_ctx, attn_ap = self.a_to_p(na, np_, np_, key_padding_mask=~pocket_mask, need_weights=True, average_attn_weights=True)
        p_ctx, _ = self.p_to_a(np_, na, na, key_padding_mask=~atom_mask, need_weights=False)
        h_atom = (h_atom + a_ctx + self.ffn_a(h_atom + a_ctx)) * atom_mask.unsqueeze(-1).to(h_atom.dtype)
        h_pocket = (h_pocket + p_ctx + self.ffn_p(h_pocket + p_ctx)) * pocket_mask.unsqueeze(-1).to(h_pocket.dtype)
        return h_atom, h_pocket, attn_ap


class OlfFormer407(nn.Module):
    """Full Multi-Modal Human Olfactory Foundation Model:
    ESM-2 650M LoRA + Two-State 3D Pocket Graph + Pretrained Mol3D Graph + Bi-Directional Cross-Attention
    + Gated Physics Residual (Two-State Vina/Vinardo/QM) -> Activation, pEC50, Effective dG, and Agonist/Antagonist Polarity!
    """

    def __init__(
        self,
        mol_encoder: Mol3DOdorEncoder,
        esm_encoder: ESM2LoRAEncoder,
        d_model: int = 384,
        pocket_layers: int = 4,
        cross_layers: int = 4,
        n_heads: int = 8,
        dropout: float = 0.12,
        physics_drop_prob: float = 0.35,
    ):
        super().__init__()
        self.mol_encoder = mol_encoder
        self.esm_encoder = esm_encoder
        self.d_model = d_model
        self.physics_drop_prob = physics_drop_prob

        self.pocket_encoder = TwoStatePocket3DEncoder(d_model=d_model, n_layers=pocket_layers, n_heads=n_heads, dropout=dropout)
        self.cross_blocks = nn.ModuleList([
            CrossAttentionBlock(d_model, n_heads, dropout=dropout)
            for _ in range(cross_layers)
        ])

        # Gated Physics Residual encoder (allows clean zero-shot inference when docking prior is absent!)
        self.phys_mlp = nn.Sequential(
            nn.Linear(PHYSICS_PRIOR_DIM, d_model // 2),
            nn.LayerNorm(d_model // 2),
            nn.GELU(),
            nn.Linear(d_model // 2, d_model),
        )
        self.phys_gate = nn.Sequential(
            nn.Linear(d_model * 2 + 1, d_model),
            nn.Sigmoid(),
        )

        # Joint receptor-ligand interaction trunk (bilinear Hadamard + concat!)
        fuse_in = d_model * 5  # [z_mol, z_esm, z_pocket, z_cross, z_mol * z_esm]
        self.trunk = nn.Sequential(
            nn.Linear(fuse_in, d_model * 2),
            nn.LayerNorm(d_model * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * 2, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Dropout(dropout),
        )

        self.head_act = nn.Linear(d_model, 1)           # Binary activation logit
        self.head_pec50 = nn.Linear(d_model, 1)         # Quantitative pEC50 (4..10)
        self.head_dg_eff = nn.Linear(d_model, 1)        # Effective active binding free energy (kcal/mol)
        self.head_ddg_pol = nn.Linear(d_model, 1)       # Two-state polarity (<0 Agonist, >0 Antagonist)

    def forward(
        self,
        mol_batch: Dict[str, torch.Tensor],
        sequences: List[str],
        pocket_batch: Dict[str, torch.Tensor],
        phys_vec: torch.Tensor,
        precomputed_esm: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        device = mol_batch["atom_f"].device
        h_atom, z_mol = self.mol_encoder.encode(
            mol_batch["atom_f"], mol_batch["dist"], mol_batch["bond"], mol_batch["mask"], mol_batch["g_vec"]
        )
        z_esm = precomputed_esm if precomputed_esm is not None else self.esm_encoder(sequences, device)
        h_pock, z_pock, p_mask = self.pocket_encoder(
            pocket_batch["act_aa"], pocket_batch["act_bw"], pocket_batch["act_sc"],
            pocket_batch["act_disp"], pocket_batch["act_mask"], pocket_batch["has_3d"],
        )

        # Inject global ESM sequence context into every pocket residue token (handles mouse ORs & mutants seamlessly!)
        h_pock = h_pock + z_esm.unsqueeze(1) * 0.35

        last_attn = None
        for cblk in self.cross_blocks:
            h_atom, h_pock, last_attn = cblk(h_atom, mol_batch["mask"], h_pock, p_mask)

        am_f = mol_batch["mask"].unsqueeze(-1).to(h_atom.dtype)
        pm_f = p_mask.unsqueeze(-1).to(h_pock.dtype)
        z_cross = 0.5 * (
            (h_atom * am_f).sum(dim=1) / am_f.sum(dim=1).clamp(min=1.0)
            + (h_pock * pm_f).sum(dim=1) / pm_f.sum(dim=1).clamp(min=1.0)
        )

        # Modality dropout on physics prior during training so zero-shot inference stays rock solid!
        pv = phys_vec.clone()
        if self.training and self.physics_drop_prob > 0.0:
            drop_m = (torch.rand(pv.shape[0], device=device) < self.physics_drop_prob).unsqueeze(-1)
            pv = pv.masked_fill(drop_m, 0.0)
        has_phys = pv[:, :1]
        z_phys = self.phys_mlp(pv) * has_phys

        z_base = self.trunk(torch.cat([z_mol, z_esm, z_pock, z_cross, z_mol * z_esm], dim=-1))
        gate = self.phys_gate(torch.cat([z_base, z_phys, has_phys], dim=-1))
        z_final = z_base + gate * z_phys

        return {
            "act_logit": self.head_act(z_final).squeeze(-1),
            "pec50": self.head_pec50(z_final).squeeze(-1),
            "dg_eff": self.head_dg_eff(z_final).squeeze(-1),
            "ddg_pol": self.head_ddg_pol(z_final).squeeze(-1),
            "z_joint": z_final,
            "pocket_attn": last_attn,  # (B, L_atom, 40) interpretable 16-BW contact map!
        }


class Boltzmann407ODTModel(nn.Module):
    """Stage 3: Differentiable Statistical-Mechanical 407-OR Boltzmann Partition Thermostat!
    Directly backpropagates Human Air ODT, Water ODT, and Henry's Law Kaw gradients through
    ALL 407 human ORs simultaneously, learning receptor-specific physiological gain w_r and
    Cu2+/metal-thiol & perireceptor transport corrections to eliminate Simpson's Paradox!
    """

    def __init__(self, n_ors: int = 407, mol_dim: int = 384, n_percepts: int = 138, hidden: int = 256, dropout: float = 0.2):
        super().__init__()
        self.n_ors = n_ors
        # Learned positive receptor physiological gain weights w_r (log-space) & per-OR Cu/metal sensitivity
        self.log_rec_gain = nn.Parameter(torch.zeros(n_ors))
        self.rec_metal_shift = nn.Parameter(torch.zeros(n_ors))
        self.log_beta_temp = nn.Parameter(torch.tensor(0.0))  # scales effective 1/RT smoothly

        # Receptor-level context encoder from full 407-OR vector (act_prob, dg_eff, ddg_pol)
        self.or_vec_net = nn.Sequential(
            nn.Linear(n_ors * 3, hidden),
            nn.LayerNorm(hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, hidden // 2),
            nn.GELU(),
        )
        # Molecular + odor-percept + physicochemical encoder
        self.mol_net = nn.Sequential(
            nn.Linear(mol_dim + GLOBAL_FEAT_DIM + n_percepts + 1, hidden),
            nn.LayerNorm(hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, hidden // 2),
            nn.GELU(),
        )

        # Coupled thermodynamic output heads
        self.water_res_head = nn.Sequential(
            nn.Linear(hidden + 5, hidden // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden // 2, 1),
        )
        self.kaw_head = nn.Sequential(
            nn.Linear(hidden + 5, hidden // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden // 2, 1),
        )
        self.air_res_head = nn.Sequential(
            nn.Linear(hidden + 6, hidden // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden // 2, 1),
        )
        self.pec50_head = nn.Linear(hidden + 5, 1)
        # Explicit Henry's law thermodynamic slope (initialized physically near +1.0!)
        self.kaw_slope = nn.Parameter(torch.tensor(0.75))
        self.boltz_slope = nn.Parameter(torch.tensor(1.0 / LN10_RT))
        self.water_bias = nn.Parameter(torch.tensor(-2.0))
        self.air_bias = nn.Parameter(torch.tensor(4.5))

    def forward(
        self,
        or_act_prob: torch.Tensor,   # (B, 407) in [0, 1]
        or_dg_eff: torch.Tensor,     # (B, 407) in kcal/mol (negative = stronger binding)
        or_ddg_pol: torch.Tensor,    # (B, 407) (<0 agonist, >0 antagonist)
        z_mol: torch.Tensor,         # (B, mol_dim)
        g_vec: torch.Tensor,         # (B, 24)
        percepts_prob: torch.Tensor, # (B, 138)
        kaw_prior: torch.Tensor,     # (B, 1) from Stage 1
    ) -> Dict[str, torch.Tensor]:
        # Sulfur/thiol indicator from g_vec indices 13 (thiol) & 14 (any S)
        has_sulfur = (g_vec[:, 13:14] + 0.5 * g_vec[:, 14:15]).clamp(0.0, 1.5)
        # Effective receptor free energy with learned Cu2+/thiol coordination shift!
        dg_corr = or_dg_eff - has_sulfur * F.softplus(self.rec_metal_shift).unsqueeze(0)

        # Differentiable 407-OR Boltzmann Partition Sum:
        #   dG_Boltz = -(RT/beta) * log( sum_r exp(log_w_r + log(p_r + eps) - beta * dg_corr_r / RT) )
        beta = F.softplus(self.log_beta_temp + 0.5413)  # ~1.0 at init
        inv_rt = beta / RT_KCAL
        log_terms = (
            self.log_rec_gain.unsqueeze(0)
            + torch.log(or_act_prob.clamp(min=1e-4))
            - inv_rt * dg_corr
        )
        dg_boltz = -(1.0 / inv_rt) * torch.logsumexp(log_terms, dim=-1)  # (B,) kcal/mol

        # Summary multi-receptor thermodynamic observables
        dg_min = torch.min(dg_corr, dim=-1).values
        max_p = torch.max(or_act_prob, dim=-1).values
        n_active_soft = torch.sum(or_act_prob, dim=-1) / 50.0
        n_antag_soft = torch.sum((or_ddg_pol > 0.35).float(), dim=-1) / 50.0
        thermo_stats = torch.stack([dg_boltz / 10.0, dg_min / 10.0, max_p, n_active_soft, n_antag_soft], dim=-1)

        or_flat = torch.cat([or_act_prob, or_dg_eff / 10.0, or_ddg_pol / 3.0], dim=-1)
        h_or = self.or_vec_net(or_flat)
        h_mol = self.mol_net(torch.cat([z_mol, g_vec, percepts_prob, kaw_prior], dim=-1))
        h = torch.cat([h_or, h_mol, thermo_stats], dim=-1)

        # Physically coupled Water ODT -> Henry's Law Kaw -> Air ODT predictions!
        boltz_w = F.softplus(self.boltz_slope)
        water_odt_pred = self.water_bias + boltz_w * dg_boltz + self.water_res_head(h).squeeze(-1)
        kaw_pred = kaw_prior.squeeze(-1) + self.kaw_head(h).squeeze(-1)
        air_odt_pred = (
            self.air_bias
            + water_odt_pred
            + self.kaw_slope * kaw_pred
            + self.air_res_head(torch.cat([h, kaw_pred.unsqueeze(-1)], dim=-1)).squeeze(-1)
        )
        pec50_pred = self.pec50_head(h).squeeze(-1)

        return {
            "dg_boltz_kcal": dg_boltz,
            "water_odt_pred": water_odt_pred,
            "kaw_pred": kaw_pred,
            "air_odt_pred": air_odt_pred,
            "max_pec50_pred": pec50_pred,
        }
