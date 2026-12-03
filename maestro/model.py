"""MAESTRO architecture: Neural Graph ODE module, Pathway-Guided Sparse Expert
Router and Dynamic Synergistic Integrator."""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class NeuralGraphODE(nn.Module):
    """Neural Graph ODE module (GraphODE): Euler steps over the PPI Laplacian,
    driven by the two drug embeddings as external forces."""

    def __init__(self, gene_dim, drug_dim, cfg):
        super().__init__()
        self.ode_steps = cfg.get('graph_ode_steps', 4)
        self.register_buffer('delta_t', torch.tensor(cfg.get('graph_ode_delta_t', 0.1), dtype=torch.float32))
        
        self.forget_limit = cfg.get('ode_forget_gate_limit', 0.2) 
        self.jitter_std = cfg.get('graph_ode_jitter_std', 0.0)
        proj_hidden = cfg.get('graph_ode_hidden', 192) 
        
        self.drug_force_proj = nn.Sequential(
            nn.Linear(drug_dim, proj_hidden),
            nn.GELU(),
            nn.Dropout(cfg.get('dropout_rate', 0.1)),
            nn.Linear(proj_hidden, gene_dim),
            nn.LayerNorm(gene_dim)
        )

        self.tau_proj = nn.Linear(1, 1)
        self.W_diff = nn.Linear(1, 1, bias=False)

        gate_hidden = cfg.get('ode_gate_hidden', 128)
        self.cell_state_gate = nn.Sequential(
            nn.Linear(gene_dim, gate_hidden),
            nn.GELU(),
            nn.Linear(gate_hidden, gene_dim),
            nn.Sigmoid()
        )
        
        self.force_scale = nn.Parameter(torch.tensor(cfg.get('drug_force_scale', 0.09)))
        
    def forward(self, expr, d1_feat, d2_feat, laplacian, return_details=False):
        base_force_1 = self.drug_force_proj(d1_feat)
        base_force_2 = self.drug_force_proj(d2_feat)
        
        h_t = expr 
        expr_trajectory = [h_t] if return_details else None
        
        for _ in range(self.ode_steps):
            if getattr(laplacian, "is_sparse", False):
                diff_signal = -torch.sparse.mm(laplacian, h_t.T).T
            else:
                diff_signal = -torch.matmul(h_t, laplacian.T)
            
            diff_unsqueezed = diff_signal.unsqueeze(-1)
            h_unsqueezed = h_t.unsqueeze(-1)
            
            in_signal = self.W_diff(diff_unsqueezed)
            
            forget_rate = torch.sigmoid(self.tau_proj(h_unsqueezed)) * self.forget_limit
            
            dynamic_sensitivity = self.cell_state_gate(h_t)
            active_force_1 = base_force_1 * dynamic_sensitivity * self.force_scale
            active_force_2 = base_force_2 * dynamic_sensitivity * self.force_scale
            total_active_force = active_force_1 + active_force_2
            
            diff_update = torch.tanh(in_signal)
            update = -h_t.unsqueeze(-1) * forget_rate + diff_update + total_active_force.unsqueeze(-1)

            current_delta_t = self.delta_t
            if self.training and self.jitter_std > 0:
                time_noise = 1.0 + torch.randn(1, device=h_t.device) * self.jitter_std
                current_delta_t = current_delta_t * time_noise

            h_t = h_t + current_delta_t * update.squeeze(-1)
            
            h_t = F.relu(h_t) 
            
            if return_details:
                expr_trajectory.append(h_t)
        
        if return_details:
            return h_t, expr_trajectory
        return h_t
    
    
class DynamicSynergisticIntegrator(nn.Module):
    """Dynamic Synergistic Integrator (PDRouter): recurrent ODE over the linear
    and synergy terms, gated against the pathway-context attention branch."""

    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        hidden_dim = cfg['latent_dim']
        dropout = cfg.get('dropout_rate', 0.1)
        
        self.ode_steps = cfg.get('pd_ode_steps', 3)
        self.register_buffer('delta_t', torch.tensor(cfg.get('pd_delta_t', 0.1), dtype=torch.float32))
        self.recurrent_map = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim)
        )
        self.tau_proj = nn.Linear(hidden_dim, 1)
        self.lnn_norm = nn.LayerNorm(hidden_dim)
        
        self.ctx_norm = nn.LayerNorm(hidden_dim)
        self.ctx_proj = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim)
        )
        
        self.bypass_attn = nn.MultiheadAttention(
            embed_dim=hidden_dim, 
            num_heads=cfg.get('pd_bypass_heads', 4), 
            dropout=dropout, 
            batch_first=True
        )
        self.bypass_norm = nn.LayerNorm(hidden_dim)
        
        self.gate = nn.Sequential(
            nn.Linear(hidden_dim * 3, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, 2) 
        )

        self.forget_limit = cfg.get('ode_forget_gate_limit', 0.5)
        self.gate_temp = cfg.get('pd_gate_temperature', 0.5)
        self.stimulus_weight = nn.Parameter(torch.tensor(cfg.get('pd_stimulus_init', 0.1)))

    def forward(self, linear_term, synergy_term, pathway_context_seq=None, return_details=False):
        h_t = synergy_term 
        h_trajectory = [h_t] if return_details else None
        
        for _ in range(self.ode_steps):
            forget_rate = torch.sigmoid(self.tau_proj(h_t)) * self.forget_limit 
            in_signal = self.recurrent_map(h_t) + self.stimulus_weight * linear_term 
            update = -h_t * forget_rate + torch.tanh(in_signal)
            h_t = h_t + self.delta_t * update
            
            if return_details:
                h_trajectory.append(h_t)
                
        feedback_feat = self.lnn_norm(h_t)
        
        bypass_attn_weights = None
        if pathway_context_seq is not None:
            query = feedback_feat.unsqueeze(1) 
            normed_ctx = self.ctx_norm(pathway_context_seq)
            aligned_ctx = self.ctx_proj(normed_ctx)
            
            bypass_out, bypass_attn_weights = self.bypass_attn(query=query, key=aligned_ctx, value=aligned_ctx)
            bypass_feat = self.bypass_norm(bypass_out.squeeze(1))
        else:
            bypass_feat = feedback_feat 
            
        concat_all = torch.cat([feedback_feat, bypass_feat, synergy_term], dim=-1)
        gate_logits = self.gate(concat_all)
        gate_weights = torch.softmax(gate_logits / self.gate_temp, dim=-1)
        
        pd_out = gate_weights[:, 0:1] * feedback_feat + gate_weights[:, 1:2] * bypass_feat
        
        if return_details:
            return pd_out, bypass_attn_weights, gate_weights, h_trajectory
        return pd_out

class CrossAttentionFusion(nn.Module):
    def __init__(self, embed_dim, num_heads=4, dropout=0.1):
        super().__init__()
        self.multihead_attn = nn.MultiheadAttention(embed_dim, num_heads, dropout=dropout, batch_first=True)
        self.norm1 = nn.LayerNorm(embed_dim)
        
        self.ffn = nn.Sequential(
            nn.Linear(embed_dim, embed_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(embed_dim, embed_dim)
        )
        self.norm2 = nn.LayerNorm(embed_dim)

    def forward(self, drug_query, gene_kv, return_attn=False):
        attn_out, attn_weights = self.multihead_attn(query=drug_query, key=gene_kv, value=gene_kv)
        x = self.norm1(drug_query + attn_out)
        ffn_out = self.ffn(x)
        out = self.norm2(x + ffn_out)
        
        if return_attn:
            return out.squeeze(1), attn_weights
        return out.squeeze(1)

class PathwayGuidedExpertRouter(nn.Module):
    """Pathway-Guided Sparse Expert Router: top-k pathway experts selected from
    the drug embedding and the pathway context, with a load-balancing term."""

    def __init__(self, num_pathways, latent_dim, top_k=12, temperature=2.0, dropout=0.1, routing_noise_std=0.0):
        super().__init__()
        self.num_pathways = num_pathways
        self.latent_dim = latent_dim
        self.top_k = top_k
        self.temperature = nn.Parameter(torch.tensor(temperature, dtype=torch.float32))
        self.routing_noise_std = routing_noise_std
        
        self.pathway_embeds = nn.Parameter(torch.randn(num_pathways, latent_dim))
        nn.init.trunc_normal_(self.pathway_embeds, std=0.02)
        
        self.expr_context_proj = nn.Sequential(
            nn.Linear(num_pathways, latent_dim),
            nn.LayerNorm(latent_dim),
            nn.GELU()
        )
        
        self.router_net = nn.Sequential(
            nn.Linear(latent_dim * 2, latent_dim),
            nn.LayerNorm(latent_dim),
            nn.GELU(),
            nn.Linear(latent_dim, num_pathways)
        )
        self.cross_attn = CrossAttentionFusion(embed_dim=latent_dim, num_heads=4, dropout=dropout)
        
    def get_load_balancing_loss(self, route_logits, top_k_indices):
        num_pathways = route_logits.size(-1)
        mask = F.one_hot(top_k_indices, num_classes=num_pathways).float()
        expert_frequency = mask.sum(dim=1).mean(dim=0) / self.top_k
        temp = self.temperature.clamp(min=0.1, max=10.0)
        routing_probs = F.softmax(route_logits / temp, dim=-1)
        expert_routing_prob = routing_probs.mean(dim=0)
        balance_loss = torch.sum(expert_frequency * expert_routing_prob) * num_pathways
        return balance_loss

    def get_adaptive_moe_regularization(
        self,
        route_logits,
        top_k_indices,
        routing_weights,
        cfg,
    ):
        eps = 1e-8
        num_pathways = route_logits.size(-1)
        raw_balance_loss = self.get_load_balancing_loss(route_logits, top_k_indices)

        temp = self.temperature.clamp(min=0.1, max=10.0)
        route_probs = F.softmax(route_logits / temp, dim=-1)

        route_entropy = -(route_probs * (route_probs + eps).log()).sum(dim=-1)
        effective_experts = torch.exp(route_entropy).mean()
        effective_ratio = effective_experts / float(num_pathways)

        high_ratio = cfg.get('moe_balance_high_ratio', 0.80)
        mid_ratio = cfg.get('moe_balance_mid_ratio', 0.60)
        high_scale = cfg.get('moe_balance_high_scale', 0.05)
        mid_scale = cfg.get('moe_balance_mid_scale', 0.20)

        if bool(cfg.get('moe_adaptive_balance', True)):
            if effective_ratio.item() > high_ratio:
                balance_scale = route_logits.new_tensor(high_scale)
            elif effective_ratio.item() > mid_ratio:
                balance_scale = route_logits.new_tensor(mid_scale)
            else:
                balance_scale = route_logits.new_tensor(1.0)
        else:
            balance_scale = route_logits.new_tensor(1.0)

        topk_entropy = -(routing_weights * (routing_weights + eps).log()).sum(dim=-1).mean()
        topk_conf = routing_weights.max(dim=-1).values.mean()

        target_entropy = cfg.get('moe_topk_entropy_target', 0.62)
        entropy_penalty = F.relu(topk_entropy - target_entropy).pow(2)
        entropy_weight = cfg.get('moe_topk_entropy_weight', 0.0)

        adaptive_loss = balance_scale * raw_balance_loss + entropy_weight * entropy_penalty

        stats = {
            'raw_balance_loss': raw_balance_loss.detach(),
            'adaptive_balance_loss': adaptive_loss.detach(),
            'balance_scale': balance_scale.detach(),
            'effective_experts': effective_experts.detach(),
            'effective_ratio': effective_ratio.detach(),
            'topk_entropy_train': topk_entropy.detach(),
            'topk_conf_train': topk_conf.detach(),
            'topk_entropy_penalty': entropy_penalty.detach(),
        }
        return adaptive_loss, stats

    def forward(self, expr_pathway_act, drug_query, return_details=False):
        batch_size = expr_pathway_act.size(0)
        patient_pathways = self.pathway_embeds.unsqueeze(0) * expr_pathway_act.unsqueeze(-1)

        expr_context = self.expr_context_proj(expr_pathway_act)
        routing_context = torch.cat([drug_query, expr_context], dim=-1)
        
        route_logits = self.router_net(routing_context)
        
        if self.training and self.routing_noise_std > 0:
            noise = torch.randn_like(route_logits) * self.routing_noise_std
            noisy_logits = route_logits + noise
        else:
            noisy_logits = route_logits

        top_k_logits_noisy, top_k_indices = torch.topk(noisy_logits, self.top_k, dim=-1) 
        
        real_top_k_logits = route_logits.gather(dim=-1, index=top_k_indices)
        temp = self.temperature.clamp(min=0.1, max=10.0)
        routing_weights = F.softmax(real_top_k_logits / temp, dim=-1)
        
        batch_indices = torch.arange(batch_size, device=drug_query.device).unsqueeze(1).expand(-1, self.top_k)
        selected_pathways = patient_pathways[batch_indices, top_k_indices, :] 
        
        weighted_pathways = selected_pathways * routing_weights.unsqueeze(-1)
        
        if return_details:
            moe_out, _ = self.cross_attn(drug_query.unsqueeze(1), weighted_pathways, return_attn=True)
            return moe_out, weighted_pathways, top_k_indices, routing_weights, route_logits
        else:
            moe_out = self.cross_attn(drug_query.unsqueeze(1), weighted_pathways)
            return moe_out, weighted_pathways, top_k_indices, routing_weights, route_logits
        

class MAESTRO(nn.Module):
    """Drug-conditioned latent cellular state model for combination synergy."""

    def __init__(self, pathway_mask=None, ppi_laplacian=None, pathway_names=None, cfg=None):
        super().__init__()
        self.cfg = cfg
        self.use_graph_ode = self.cfg.get('use_graph_ode', True)
        self.use_recon = self.cfg.get('use_reconstruction', True)
        self.use_pathway = self.cfg.get('use_pathway', True) 
        self.recon_stop_grad = self.cfg.get('recon_stop_gradient', False)
        self.pathway_names = pathway_names
        self.latest_moe_stats = {}
        
        if self.use_pathway:
            if pathway_mask is None:
                raise ValueError("Pathway-Guided Sparse Expert Router requires a pathway mask")
            mask_sum = pathway_mask.sum(dim=1, keepdim=True).clamp(min=1.0)
            self.register_buffer('norm_pathway_mask', pathway_mask / mask_sum)
            num_pathways = pathway_mask.shape[0]

            self.moe_top_k = self.cfg.get('moe_top_k', 12) 
            self.pathway_moe = PathwayGuidedExpertRouter(
                num_pathways, 
                self.cfg['latent_dim'], 
                top_k=self.moe_top_k,
                temperature=self.cfg.get('temperature', 2.0),
                dropout=self.cfg.get('dropout_rate', 0.1),
                routing_noise_std=self.cfg.get('moe_routing_noise_std', 0.0) 
            )
            recon_in_dim = num_pathways
        else:
            self.gene_proj = nn.Sequential(
                nn.Linear(self.cfg['gene_dim'], self.cfg['latent_dim']),
                nn.LayerNorm(self.cfg['latent_dim']),
                nn.GELU(),
                nn.Dropout(self.cfg.get('dropout_rate', 0.1))
            )
            self.mlp_fusion = nn.Sequential(
                nn.Linear(self.cfg['latent_dim'] * 2, self.cfg['latent_dim']),
                nn.LayerNorm(self.cfg['latent_dim']),
                nn.GELU(),
                nn.Dropout(self.cfg.get('dropout_rate', 0.1)),
                nn.Linear(self.cfg['latent_dim'], self.cfg['latent_dim'])
            )
            recon_in_dim = self.cfg['latent_dim']

        if self.use_graph_ode:
            if ppi_laplacian is None:
                raise ValueError("Neural Graph ODE requires a PPI Laplacian")
            self.register_buffer('ppi_laplacian', ppi_laplacian)
            self.graph_ode = NeuralGraphODE(
                gene_dim=self.cfg['gene_dim'], 
                drug_dim=self.cfg['latent_dim'], 
                cfg=self.cfg
            )
            self.ode_alpha_raw = nn.Parameter(torch.tensor(-2.1972))

        self.drug_enc = nn.Sequential(
            nn.Linear(self.cfg['fp_dim'], self.cfg['fp_hidden']),
            nn.BatchNorm1d(self.cfg['fp_hidden']),
            nn.GELU(),
            nn.Dropout(self.cfg['dropout_rate']),
            nn.Linear(self.cfg['fp_hidden'], self.cfg['latent_dim'])
        )
        
        if self.use_recon:
            self.recon_proj = nn.Sequential(
                nn.Linear(recon_in_dim, self.cfg['latent_dim']),
                nn.BatchNorm1d(self.cfg['latent_dim']),
                nn.GELU()
            )
            decoder_hidden = self.cfg.get('decoder_hidden_dim', 512)
            self.gene_decoder = nn.Sequential(
                nn.Linear(self.cfg['latent_dim'], decoder_hidden),
                nn.BatchNorm1d(decoder_hidden),
                nn.LeakyReLU(0.1),
                nn.Dropout(self.cfg['dropout_rate']),
                nn.Linear(decoder_hidden, self.cfg['gene_dim'])
            )
        else:
            self.gene_decoder = None

        self.use_pd_router = self.cfg.get('use_pd_router', True)
        if self.use_pd_router:
            self.pd_router = DynamicSynergisticIntegrator(self.cfg)
            cls_in_dim = self.cfg['latent_dim'] 
        else:
            self.pd_router = None
            cls_in_dim = self.cfg['latent_dim'] * 2

        self.bottleneck_dim = self.cfg.get('bottleneck_dim', 128) 
        self.bottleneck = nn.Sequential(
            nn.Linear(cls_in_dim, self.bottleneck_dim),
            nn.LayerNorm(self.bottleneck_dim),
            nn.GELU(),
            nn.Dropout(self.cfg.get('dropout_rate', 0.3))
        )

        self.head = nn.Sequential(
            nn.Linear(self.bottleneck_dim, self.bottleneck_dim // 2),
            nn.BatchNorm1d(self.bottleneck_dim // 2),
            nn.SiLU(),
            nn.Dropout(self.cfg.get('dropout_rate', 0.3)),
            nn.Linear(self.bottleneck_dim // 2, 1)
        )

    def forward(self, expr, fp1, fp2, mixup_lam=1.0, mixup_index=None, return_interpret=False):
        if self.cfg.get('ablate_cell_all', False):
            expr = torch.zeros_like(expr)

        d1_emb = self.drug_enc(fp1)
        d2_emb = self.drug_enc(fp2)
        mask = None

        if mixup_index is not None and mixup_lam < 1.0:
            d1_emb = mixup_lam * d1_emb + (1.0 - mixup_lam) * d1_emb[mixup_index]
            d2_emb = mixup_lam * d2_emb + (1.0 - mixup_lam) * d2_emb[mixup_index]

        if self.training:
            noise_std = self.cfg.get('input_noise_std', 0.0)
            if noise_std > 0:
                expr = expr + torch.randn_like(expr) * noise_std
            
            gene_dropout_p = self.cfg.get('gene_dropout', 0.0)
            if gene_dropout_p > 0:
                mask = (torch.rand_like(expr) > gene_dropout_p).float()
                expr = expr * mask / (1.0 - gene_dropout_p)

            drug_dropout_p = self.cfg.get('dropout_rate', 0.3)
            d1_route_query = F.dropout(d1_emb, p=drug_dropout_p, training=True)
            d2_route_query = F.dropout(d2_emb, p=drug_dropout_p, training=True)
        else:
            d1_route_query = d1_emb
            d2_route_query = d2_emb

        # 2. Graph ODE Diffusion
        expr_trajectory = []
        alpha = torch.zeros((), device=expr.device, dtype=expr.dtype)
        if self.use_graph_ode:
            if return_interpret:
                evolved_expr, expr_trajectory = self.graph_ode(expr, d1_emb, d2_emb, self.ppi_laplacian, return_details=True)
            else:
                evolved_expr = self.graph_ode(expr, d1_emb, d2_emb, self.ppi_laplacian, return_details=False)
            graph_ode_delta = evolved_expr - expr 
            
            alpha = torch.sigmoid(self.ode_alpha_raw).to(dtype=expr.dtype)
            final_expr = expr + alpha * graph_ode_delta
        else:
            final_expr = expr
            graph_ode_delta = torch.zeros_like(expr)
            
        recon_expr = None
        recon_noise_std = self.cfg.get('recon_latent_noise_std', 0.0)
        
        if self.use_pathway:
            raw_pathway_act = F.linear(final_expr, self.norm_pathway_mask) 
            
            if self.use_recon and self.gene_decoder is not None:
                latent_in = raw_pathway_act.detach() if self.recon_stop_grad else raw_pathway_act
                if self.training and recon_noise_std > 0:
                    latent_in = latent_in + torch.randn_like(latent_in) * recon_noise_std
                recon_latent = self.recon_proj(latent_in)
                recon_expr = self.gene_decoder(recon_latent)
                
            if return_interpret:
                g1_feat, d1_pathways, d1_indices, d1_weights, r1_logits = self.pathway_moe(raw_pathway_act, d1_route_query, return_details=True)
                g2_feat, d2_pathways, d2_indices, d2_weights, r2_logits = self.pathway_moe(raw_pathway_act, d2_route_query, return_details=True)
            else:
                g1_feat, d1_pathways, d1_indices, d1_weights, r1_logits = self.pathway_moe(raw_pathway_act, d1_route_query, return_details=False)
                g2_feat, d2_pathways, d2_indices, d2_weights, r2_logits = self.pathway_moe(raw_pathway_act, d2_route_query, return_details=False)

            if self.training:
                combined_logits = torch.cat([r1_logits, r2_logits], dim=0)
                combined_indices = torch.cat([d1_indices, d2_indices], dim=0)
                combined_weights = torch.cat([d1_weights, d2_weights], dim=0)
                balance_loss, moe_stats = self.pathway_moe.get_adaptive_moe_regularization(
                    combined_logits, combined_indices, combined_weights, self.cfg
                )
                self.latest_moe_stats = moe_stats
            else:
                balance_loss = torch.tensor(0.0, device=expr.device)
                self.latest_moe_stats = {}
                
            moe_context_seq = torch.cat([d1_pathways, d2_pathways], dim=1) 
            
        else:
            gene_emb = self.gene_proj(final_expr)
            
            if self.use_recon and self.gene_decoder is not None:
                latent_in = gene_emb.detach() if self.recon_stop_grad else gene_emb
                if self.training and recon_noise_std > 0:
                    latent_in = latent_in + torch.randn_like(latent_in) * recon_noise_std
                recon_latent = self.recon_proj(latent_in)
                recon_expr = self.gene_decoder(recon_latent)
                
            g1_feat = self.mlp_fusion(torch.cat([gene_emb, d1_route_query], dim=-1))
            g2_feat = self.mlp_fusion(torch.cat([gene_emb, d2_route_query], dim=-1))
            
            balance_loss = torch.tensor(0.0, device=expr.device)
            moe_context_seq = gene_emb.unsqueeze(1).expand(-1, 4, -1)
            
            d1_indices = d2_indices = torch.zeros((expr.size(0), 1), device=expr.device)
            d1_weights = d2_weights = torch.zeros((expr.size(0), 1), device=expr.device)
            r1_logits = r2_logits = None
            self.latest_moe_stats = {}

        linear_term = g1_feat + g2_feat 
        synergy_term = g1_feat * g2_feat 
        
        bypass_attn_weights = None
        gate_weights = None
        h_trajectory = []
        pd_path_lengths = None
        pd_net_disps = None
        pd_straightness = None

        if self.use_pd_router:
            need_traj = self.training or return_interpret
            if need_traj:
                pd_feat, bypass_attn_weights, gate_weights, h_trajectory = self.pd_router(
                    linear_term, synergy_term, moe_context_seq, return_details=True
                )
                if len(h_trajectory) >= 2:
                    traj_stack = torch.stack(h_trajectory, dim=1)
                    diffs = torch.diff(traj_stack, dim=1)
                    pd_path_lengths = torch.norm(diffs, p=2, dim=-1).sum(dim=1)
                    pd_net_disps = torch.norm(traj_stack[:, -1, :] - traj_stack[:, 0, :], p=2, dim=-1)
                    pd_straightness = pd_net_disps / (pd_path_lengths + 1e-8)
                    
            else:
                pd_feat = self.pd_router(linear_term, synergy_term, moe_context_seq, return_details=False)
            
            final_in_raw = pd_feat
        else:
            final_in_raw = torch.cat([g1_feat, g2_feat], dim=-1)

        latent_fusion = self.bottleneck(final_in_raw)
        logits = self.head(latent_fusion)
    
        if not return_interpret:
            return logits.squeeze(-1), recon_expr, mask, balance_loss, latent_fusion
        
        if self.use_pathway and r1_logits is not None and r2_logits is not None:
            route_temp = self.pathway_moe.temperature.clamp(min=0.1, max=10.0)
            p1 = F.softmax(r1_logits / route_temp, dim=-1)
            p2 = F.softmax(r2_logits / route_temp, dim=-1)
            route_entropy_d1 = -(p1 * (p1 + 1e-8).log()).sum(dim=-1)
            route_entropy_d2 = -(p2 * (p2 + 1e-8).log()).sum(dim=-1)
            effective_experts_d1 = torch.exp(route_entropy_d1)
            effective_experts_d2 = torch.exp(route_entropy_d2)
            top1_prob_d1 = p1.max(dim=-1).values
            top1_prob_d2 = p2.max(dim=-1).values

            eps = 1e-8
            topk_conf_d1 = d1_weights.max(dim=-1).values
            topk_conf_d2 = d2_weights.max(dim=-1).values
            topk_entropy_d1 = -(d1_weights * (d1_weights + eps).log()).sum(dim=-1)
            topk_entropy_d2 = -(d2_weights * (d2_weights + eps).log()).sum(dim=-1)

            if d1_weights.size(-1) > 1:
                d1_sorted_w = torch.sort(d1_weights, dim=-1, descending=True).values
                d2_sorted_w = torch.sort(d2_weights, dim=-1, descending=True).values
                topk_weight_gap_d1 = d1_sorted_w[:, 0] - d1_sorted_w[:, 1]
                topk_weight_gap_d2 = d2_sorted_w[:, 0] - d2_sorted_w[:, 1]

                d1_sel_logits = r1_logits.gather(dim=-1, index=d1_indices.long())
                d2_sel_logits = r2_logits.gather(dim=-1, index=d2_indices.long())
                d1_sorted_logits = torch.sort(d1_sel_logits, dim=-1, descending=True).values
                d2_sorted_logits = torch.sort(d2_sel_logits, dim=-1, descending=True).values
                topk_logit_margin_d1 = d1_sorted_logits[:, 0] - d1_sorted_logits[:, 1]
                topk_logit_margin_d2 = d2_sorted_logits[:, 0] - d2_sorted_logits[:, 1]
            else:
                topk_weight_gap_d1 = torch.zeros_like(topk_conf_d1)
                topk_weight_gap_d2 = torch.zeros_like(topk_conf_d2)
                topk_logit_margin_d1 = torch.zeros_like(topk_conf_d1)
                topk_logit_margin_d2 = torch.zeros_like(topk_conf_d2)
        else:
            route_temp = None
            route_entropy_d1 = route_entropy_d2 = None
            effective_experts_d1 = effective_experts_d2 = None
            top1_prob_d1 = top1_prob_d2 = None
            topk_conf_d1 = topk_conf_d2 = None
            topk_entropy_d1 = topk_entropy_d2 = None
            topk_weight_gap_d1 = topk_weight_gap_d2 = None
            topk_logit_margin_d1 = topk_logit_margin_d2 = None

        graph_delta_norm = torch.norm(graph_ode_delta.float(), p=2, dim=-1)
        effective_graph_delta = alpha * graph_ode_delta
        expr_norm = torch.norm(expr.float(), p=2, dim=-1)
        effective_delta_norm = torch.norm(effective_graph_delta.float(), p=2, dim=-1)

        interpret_dict = {
            'd1_indices': d1_indices.detach().cpu().to(torch.int32).numpy(),
            'd1_weights': d1_weights.detach().cpu().to(torch.float32).numpy(),
            'd2_indices': d2_indices.detach().cpu().to(torch.int32).numpy(),
            'd2_weights': d2_weights.detach().cpu().to(torch.float32).numpy(),
            'bypass_attn': bypass_attn_weights.detach().cpu().to(torch.float32).numpy() if bypass_attn_weights is not None else None,
            'h_trajectory': [h.detach().cpu().to(torch.float32).numpy() for h in h_trajectory] if len(h_trajectory) > 0 else [],
            'expr_trajectory': [e.detach().cpu().to(torch.float32).numpy() for e in expr_trajectory] if len(expr_trajectory) > 0 else [],
            'gate_weights': gate_weights.detach().cpu().to(torch.float32).numpy() if gate_weights is not None else None,
            'latent_fusion': latent_fusion.detach().cpu().to(torch.float32).numpy(),
            'graph_ode_delta': graph_ode_delta.detach().cpu().to(torch.float32).numpy(),
            'graph_delta_norm': graph_delta_norm.detach().cpu().to(torch.float32).numpy(),
            'ode_alpha': alpha.detach().expand(expr.size(0)).cpu().to(torch.float32).numpy(),
            'route_temperature': route_temp.detach().expand(expr.size(0)).cpu().to(torch.float32).numpy() if route_temp is not None else None,
            'route_entropy_d1': route_entropy_d1.detach().cpu().to(torch.float32).numpy() if route_entropy_d1 is not None else None,
            'route_entropy_d2': route_entropy_d2.detach().cpu().to(torch.float32).numpy() if route_entropy_d2 is not None else None,
            'effective_experts_d1': effective_experts_d1.detach().cpu().to(torch.float32).numpy() if effective_experts_d1 is not None else None,
            'effective_experts_d2': effective_experts_d2.detach().cpu().to(torch.float32).numpy() if effective_experts_d2 is not None else None,
            'top1_prob_d1': top1_prob_d1.detach().cpu().to(torch.float32).numpy() if top1_prob_d1 is not None else None,
            'top1_prob_d2': top1_prob_d2.detach().cpu().to(torch.float32).numpy() if top1_prob_d2 is not None else None,
            'topk_conf_d1': topk_conf_d1.detach().cpu().to(torch.float32).numpy() if topk_conf_d1 is not None else None,
            'topk_conf_d2': topk_conf_d2.detach().cpu().to(torch.float32).numpy() if topk_conf_d2 is not None else None,
            'topk_entropy_d1': topk_entropy_d1.detach().cpu().to(torch.float32).numpy() if topk_entropy_d1 is not None else None,
            'topk_entropy_d2': topk_entropy_d2.detach().cpu().to(torch.float32).numpy() if topk_entropy_d2 is not None else None,
            'topk_weight_gap_d1': topk_weight_gap_d1.detach().cpu().to(torch.float32).numpy() if topk_weight_gap_d1 is not None else None,
            'topk_weight_gap_d2': topk_weight_gap_d2.detach().cpu().to(torch.float32).numpy() if topk_weight_gap_d2 is not None else None,
            'topk_logit_margin_d1': topk_logit_margin_d1.detach().cpu().to(torch.float32).numpy() if topk_logit_margin_d1 is not None else None,
            'topk_logit_margin_d2': topk_logit_margin_d2.detach().cpu().to(torch.float32).numpy() if topk_logit_margin_d2 is not None else None,
            'pd_path_length': pd_path_lengths.detach().cpu().to(torch.float32).numpy() if pd_path_lengths is not None else None,
            'pd_net_disp': pd_net_disps.detach().cpu().to(torch.float32).numpy() if pd_net_disps is not None else None,
            'pd_straightness': pd_straightness.detach().cpu().to(torch.float32).numpy() if pd_straightness is not None else None,
            'graph_delta_norm_effective': effective_delta_norm.detach().cpu().to(torch.float32).numpy(),
            'graph_delta_ratio': (effective_delta_norm / (expr_norm + 1e-8)).detach().cpu().to(torch.float32).numpy(),

        }
        return logits.squeeze(-1), recon_expr, mask, balance_loss, latent_fusion, interpret_dict
    