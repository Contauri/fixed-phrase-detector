#!/usr/bin/env python3
"""UnifiedMweV4: Single-pass shared encoder (SVD-128 factorized embeddings, L4 early-exit split, dual heads, QAT INT4)."""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoConfig, AutoModel
from transformers.models.modernbert.modeling_modernbert import (
    create_bidirectional_mask,
    create_bidirectional_sliding_window_mask,
)

SEQ_LEN = 64
MAX_WORDS = 48
MAX_CANDS = 16
STRUCT_FEAT_DIM = 15
EMB_RANK = 0

TIER_TO_IDX = {
    "idiomatic": 0,
    "functional": 1,
    "phrasal_verb": 2,
    "separable_verb": 3,
    "reflexive_verb": 4,
    "other_phrase": 5,
    "llm_core": 6,
    "corpus_lemmatized": 6,
    "unseen": 6,
}


def build_struct_feats_v4(
    tier: str,
    is_disc: bool,
    is_clause_final: bool,
    gap_len: int,
    span_len: int,
    idiom_ratio: float,
    is_basic_motion: bool,
    is_slot_or_refl: bool,
    is_contained_in_longer_hit: bool,
) -> list[float]:
    feats = [
        1.0 if is_disc else 0.0,
        1.0 if is_clause_final else 0.0,
        min(max(gap_len, 0), 10) / 10.0,
        min(max(span_len, 0), 6) / 6.0,
        min(max(float(idiom_ratio), 0.0), 1.0),
        1.0 if is_basic_motion else 0.0,
        1.0 if is_slot_or_refl else 0.0,
    ]
    onehot = [0.0] * 7
    onehot[TIER_TO_IDX.get(tier, 5)] = 1.0
    feats.extend(onehot)
    feats.append(1.0 if is_contained_in_longer_hit else 0.0)
    return feats


def fake_quant_sym_int4_channelwise(w: torch.Tensor) -> torch.Tensor:
    """Symmetric channelwise INT4 weight fake quantization (qmin=-8, qmax=7) with STE."""
    max_abs = w.abs().amax(dim=-1, keepdim=True).clamp(min=1e-8)
    scale = max_abs / 7.0
    q = torch.round(w / scale).clamp(-8.0, 7.0)
    dq = q * scale
    return w + (dq - w).detach()


def fake_quant_sym_int8_channelwise(w: torch.Tensor) -> torch.Tensor:
    """Symmetric channelwise INT8 weight fake quantization (qmin=-128, qmax=127) with STE."""
    max_abs = w.abs().amax(dim=-1, keepdim=True).clamp(min=1e-8)
    scale = max_abs / 127.0
    q = torch.round(w / scale).clamp(-128.0, 127.0)
    dq = q * scale
    return w + (dq - w).detach()


def fake_quant_sym_int4_blockwise32(w: torch.Tensor) -> torch.Tensor:
    """Symmetric blockwise-32 INT4 weight fake quantization on last dim with STE."""
    orig_shape = w.shape
    last = orig_shape[-1]
    if last % 32 != 0:
        return fake_quant_sym_int4_channelwise(w)
    wb = w.reshape(*orig_shape[:-1], last // 32, 32)
    max_abs = wb.abs().amax(dim=-1, keepdim=True).clamp(min=1e-8)
    scale = max_abs / 7.0
    q = torch.round(wb / scale).clamp(-8.0, 7.0)
    dq = (q * scale).reshape(orig_shape)
    return w + (dq - w).detach()


class QatLinearWrapper(nn.Module):
    """Wraps an nn.Linear with toggleable symmetric channelwise INT4/INT8 STE fake quantization."""

    def __init__(self, inner: nn.Linear, num_bits: int = 8) -> None:
        super().__init__()
        self.weight = inner.weight
        self.bias = inner.bias
        self.in_features = inner.in_features
        self.out_features = inner.out_features
        self.num_bits = num_bits
        self.qat_enabled = False

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.qat_enabled:
            if self.num_bits == 4:
                w = fake_quant_sym_int4_channelwise(self.weight)
            elif self.num_bits == 8:
                w = fake_quant_sym_int8_channelwise(self.weight)
            else:
                raise ValueError(f"Unsupported QAT num_bits={self.num_bits}")
        else:
            w = self.weight
        return F.linear(x, w, self.bias)


def wrap_backbone_layers_for_qat(module: nn.Module, enabled: bool = False, num_bits: int = 8) -> int:
    count = 0
    for name, child in list(module.named_children()):
        if isinstance(child, QatLinearWrapper):
            child.qat_enabled = enabled
            child.num_bits = num_bits
            count += 1
        elif isinstance(child, nn.Linear):
            w = QatLinearWrapper(child, num_bits=num_bits)
            w.qat_enabled = enabled
            setattr(module, name, w)
            count += 1
        else:
            count += wrap_backbone_layers_for_qat(child, enabled=enabled, num_bits=num_bits)
    return count


def set_qat_mode(model: UnifiedMweV4, enabled: bool, linear_bits: int = 8) -> None:
    model.qat_emb_enabled = enabled
    for layer in model.backbone.layers:
        wrap_backbone_layers_for_qat(layer, enabled=enabled, num_bits=linear_bits)
    wrap_backbone_layers_for_qat(model.head_L4, enabled=enabled, num_bits=linear_bits)
    wrap_backbone_layers_for_qat(model.head_L12, enabled=enabled, num_bits=linear_bits)


def build_clean_masks(config, hidden_states: torch.Tensor, attention_mask: torch.Tensor, export_mode: bool = False):
    if export_mode:
        # Pure tensor-op bidirectional masks for reliable litert_torch lowering
        # attention_mask: [B, L] (1=valid, 0=pad)
        seq_len = hidden_states.size(1)
        dtype = hidden_states.dtype
        min_val = -1e4 if dtype == torch.float16 else -1e9
        valid = attention_mask.to(dtype=dtype)
        # Key mask [B, 1, 1, L]: 0 for valid, min_val for pad
        key_mask = (1.0 - valid).unsqueeze(1).unsqueeze(2) * min_val
        full_mask = key_mask.expand(-1, 1, seq_len, -1)
        # Sliding window mask: local_attention window size (total window = config.local_attention)
        half_w = int(getattr(config, "local_attention", 128)) // 2
        pos = torch.arange(seq_len, device=hidden_states.device)
        dist = (pos.unsqueeze(0) - pos.unsqueeze(1)).abs()
        win_block = (dist > half_w).to(dtype=dtype).unsqueeze(0).unsqueeze(0) * min_val
        sliding_mask = full_mask + win_block
        return {"full_attention": full_mask, "sliding_attention": sliding_mask}

    mask_kwargs = {
        "config": config,
        "inputs_embeds": hidden_states,
        "attention_mask": attention_mask,
    }
    return {
        "full_attention": create_bidirectional_mask(**mask_kwargs),
        "sliding_attention": create_bidirectional_sliding_window_mask(**mask_kwargs),
    }


class MweDualHead(nn.Module):
    """Open-vocab token/pair head + parallel multi-span Stage 1 verifier head."""

    def __init__(self, hidden_size: int = 384, pair_dim: int = 128, max_dist: int = 15, dropout: float = 0.15) -> None:
        super().__init__()
        self.hidden_size = hidden_size
        self.pair_dim = pair_dim
        self.max_dist = max_dist
        self.dropout = nn.Dropout(dropout)

        # Open-vocab head (exact v41 design)
        self.token_head = nn.Linear(hidden_size, 2)  # [fixed_phrase, proper_name]
        self.q_proj = nn.Linear(hidden_size, pair_dim)
        self.k_proj = nn.Linear(hidden_size, pair_dim)
        self.dist_emb = nn.Embedding(max_dist + 1, 1)
        pos_w = torch.arange(MAX_WORDS, dtype=torch.long)
        self.register_buffer("dist_idx_buf", (pos_w.unsqueeze(0) - pos_w.unsqueeze(1)).abs().clamp(max=max_dist), persistent=False)
        self.register_buffer("eye_w_buf", torch.eye(MAX_WORDS, dtype=torch.float32).unsqueeze(0).unsqueeze(0), persistent=False)

        # Multi-span verifier interaction projection:
        # [h_start * h_end (384), graph_scalars (5), cand_struct (15)] -> 404 -> 64
        self.interact_proj = nn.Linear(hidden_size + 5 + STRUCT_FEAT_DIM, 64)
        # [h_cls (384), h_span (384), h_ctx (384), h_span - h_ctx (384), interact (64)] -> 1600
        self.ver_head = nn.Sequential(
            nn.Linear(4 * hidden_size + 64, 256),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(256, 1),
        )

    def forward(
        self,
        sub_h: torch.Tensor,            # [B, L, H]
        word_pool_matrix: torch.Tensor, # [B, W, L]
        word_valid: torch.Tensor,       # [B, W]
        cand_mean_mask: torch.Tensor,   # [B, K, W]
        cand_start_mask: torch.Tensor,  # [B, K, W]
        cand_end_mask: torch.Tensor,    # [B, K, W]
        cand_ctx_mask: torch.Tensor,    # [B, K, W]
        cand_tok_bin: torch.Tensor,     # [B, K, W] (1 if word in candidate else 0)
        cand_struct: torch.Tensor,      # [B, K, 15]
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        B, K, W = cand_tok_bin.shape
        word_h = torch.bmm(word_pool_matrix, sub_h)  # [B, W, H]
        word_h_d = self.dropout(word_h)

        # 1) Open-vocab logits
        tok_logits = self.token_head(word_h_d)  # [B, W, 2]
        q = self.q_proj(word_h_d)
        k = self.k_proj(word_h_d)
        scale = 1.0 / (2.0 * math.sqrt(self.pair_dim))
        qk = torch.bmm(q, k.transpose(1, 2))
        sym_logits = (qk + qk.transpose(1, 2)) * scale
        dist = self.dist_idx_buf[:W, :W]
        dist_bias = self.dist_emb(dist).squeeze(-1).unsqueeze(0)
        pair_logits = sym_logits + dist_bias  # [B, W, W]

        # 2) Differentiable open-vocab graph scalars per candidate [B, K, 5]
        ft_probs = torch.sigmoid(tok_logits[:, :, 0])        # [B, W]
        p_probs = torch.sigmoid(pair_logits)                 # [B, W, W]
        cand_cnt = cand_tok_bin.sum(dim=-1).clamp(min=1.0)   # [B, K]

        mean_tok = torch.bmm(cand_tok_bin, ft_probs.unsqueeze(-1)).squeeze(-1) / cand_cnt
        tok_in = ft_probs.unsqueeze(1).expand(-1, K, -1)
        min_tok = (tok_in + (1.0 - cand_tok_bin) * 2.0).amin(dim=-1).clamp(0.0, 1.0)

        # Pair masks [B, K, W, W]: in-span distinct pairs & cross-boundary pairs
        in_i = cand_tok_bin.unsqueeze(3)                     # [B, K, W, 1]
        in_j = cand_tok_bin.unsqueeze(2)                     # [B, K, 1, W]
        eye = self.eye_w_buf[:, :, :W, :W].to(dtype=cand_tok_bin.dtype)
        in_pair_mask = in_i * in_j * (1.0 - eye)
        in_pair_cnt = in_pair_mask.sum(dim=(-1, -2)).clamp(min=1.0)
        pp_exp = p_probs.unsqueeze(1)                        # [B, 1, W, W]
        mean_in_pair = (pp_exp * in_pair_mask).sum(dim=(-1, -2)) / in_pair_cnt
        min_in_pair = (pp_exp + (1.0 - in_pair_mask) * 2.0).amin(dim=(-1, -2)).clamp(0.0, 1.0)

        out_j = (1.0 - cand_tok_bin) * word_valid.unsqueeze(1)
        out_pair_mask = in_i * out_j.unsqueeze(2)
        max_out_pair = (pp_exp * out_pair_mask).amax(dim=(-1, -2))

        graph_5 = torch.stack([mean_tok, min_tok, mean_in_pair, min_in_pair, max_out_pair], dim=-1)  # [B, K, 5]

        # 3) Parallel multi-span verifier pooling
        h_span = torch.bmm(cand_mean_mask, word_h)   # [B, K, H]
        h_start = torch.bmm(cand_start_mask, word_h) # [B, K, H]
        h_end = torch.bmm(cand_end_mask, word_h)     # [B, K, H]
        h_ctx = torch.bmm(cand_ctx_mask, word_h)     # [B, K, H]
        h_cls = sub_h[:, 0:1, :].expand(-1, K, -1)   # [B, K, H]

        interact_in = torch.cat([h_start * h_end, graph_5, cand_struct], dim=-1)  # [B, K, 404]
        interact = F.gelu(self.interact_proj(interact_in))                        # [B, K, 64]
        feat = torch.cat([h_cls, h_span, h_ctx, h_span - h_ctx, interact], dim=-1) # [B, K, 1600]
        cand_logits = self.ver_head(self.dropout(feat)).squeeze(-1)               # [B, K]

        return tok_logits, pair_logits, cand_logits


class UnifiedMweV4(nn.Module):
    def __init__(
        self,
        model_id: str,
        keep_ids: list[int],
        num_layers: int = 12,
        exit_layer: int = 4,
        emb_rank: int = EMB_RANK,
        unk_orig_id: int = 0,
        attn_impl: str = "eager",
        dropout: float = 0.15,
        local_files_only: bool = True,
        init_svd: bool = True,
        export_mode: bool = False,
    ) -> None:
        super().__init__()
        self.model_id = model_id
        self.num_layers = num_layers
        self.exit_layer = exit_layer
        self.emb_rank = emb_rank
        self.export_mode = export_mode
        self.qat_emb_enabled = False

        cfg = AutoConfig.from_pretrained(model_id, local_files_only=local_files_only)
        try:
            backbone = AutoModel.from_pretrained(model_id, config=cfg, attn_implementation=attn_impl, local_files_only=local_files_only)
        except Exception:
            backbone = AutoModel.from_pretrained(model_id, config=cfg, attn_implementation="eager", local_files_only=local_files_only)

        backbone.layers = nn.ModuleList(list(backbone.layers)[:num_layers])
        backbone.config.num_hidden_layers = num_layers
        if hasattr(backbone.config, "layer_types") and backbone.config.layer_types:
            backbone.config.layer_types = backbone.config.layer_types[:num_layers]

        old_emb = backbone.get_input_embeddings()
        orig_vocab, hidden_size = old_emb.weight.shape
        self.orig_vocab_size = orig_vocab
        self.pruned_vocab_size = len(keep_ids)
        self.hidden_size = hidden_size

        keep_tensor = torch.tensor(keep_ids, dtype=torch.long)
        pad_idx = keep_ids.index(old_emb.padding_idx) if old_emb.padding_idx in keep_ids else None
        if emb_rank > 0:
            self.emb_low = nn.Embedding(self.pruned_vocab_size, emb_rank, padding_idx=pad_idx)
            self.emb_proj = nn.Linear(emb_rank, hidden_size, bias=False)
            self.emb_table = None
            if init_svd:
                with torch.no_grad():
                    W = old_emb.weight.detach().index_select(0, keep_tensor).float()
                    U, S, Vh = torch.linalg.svd(W, full_matrices=False)
                    sqrt_s = torch.sqrt(S[:emb_rank])
                    self.emb_low.weight.copy_(U[:, :emb_rank] * sqrt_s.unsqueeze(0))
                    self.emb_proj.weight.copy_((sqrt_s.unsqueeze(1) * Vh[:emb_rank, :]).t())
        else:
            self.emb_table = nn.Embedding(self.pruned_vocab_size, hidden_size, padding_idx=pad_idx)
            self.emb_low = None
            self.emb_proj = None
            if init_svd:
                with torch.no_grad():
                    self.emb_table.weight.copy_(old_emb.weight.detach().index_select(0, keep_tensor))

        # Replace unused huge embedding matrix with 1-row dummy so checkpoints and TFLite stay tiny!
        backbone.set_input_embeddings(nn.Embedding(1, hidden_size))

        fallback_idx = keep_ids.index(unk_orig_id) if unk_orig_id in keep_ids else 0
        orig_to_pruned = torch.full((orig_vocab,), fallback_idx, dtype=torch.long)
        orig_to_pruned[keep_tensor] = torch.arange(self.pruned_vocab_size, dtype=torch.long)
        self.register_buffer("orig_to_pruned", orig_to_pruned, persistent=True)

        self.backbone = backbone
        # Exit LayerNorm mirrors final_norm structure (no bias in ModernBERT RMSNorm/LayerNorm)
        self.exit_norm = nn.LayerNorm(hidden_size, eps=getattr(backbone.config, "norm_eps", 1e-5), bias=getattr(backbone.config, "norm_bias", False))
        with torch.no_grad():
            if hasattr(backbone.final_norm, "weight"):
                self.exit_norm.weight.copy_(backbone.final_norm.weight)

        self.head_L4 = MweDualHead(hidden_size=hidden_size, dropout=dropout)
        self.head_L12 = MweDualHead(hidden_size=hidden_size, dropout=dropout)
        # Precomputed constant buffers to avoid STABLEHLO_IOTA op during LiteRT export
        self.register_buffer("pos_seq", torch.arange(SEQ_LEN, dtype=torch.long).unsqueeze(0), persistent=False)
        pos_f = torch.arange(SEQ_LEN, dtype=torch.long)
        half_w = int(getattr(backbone.config, "local_attention", 128)) // 2
        self.register_buffer("sliding_block", ((pos_f.unsqueeze(0) - pos_f.unsqueeze(1)).abs() > half_w).to(torch.float32).unsqueeze(0).unsqueeze(0), persistent=False)

    def _compute_rotary(self, hidden_states: torch.Tensor, layer_types: list[str]) -> dict:
        seq_len = hidden_states.size(1)
        pos_ids = self.pos_seq[:, :seq_len] if seq_len <= self.pos_seq.size(1) else torch.arange(seq_len, device=hidden_states.device).unsqueeze(0)
        pe = {}
        for lt in set(layer_types):
            pe[lt] = self.backbone.rotary_emb(hidden_states, pos_ids, lt)
        return pe

    def _build_masks(self, hidden_states: torch.Tensor, attention_mask: torch.Tensor):
        if self.export_mode:
            seq_len = hidden_states.size(1)
            dtype = hidden_states.dtype
            min_val = -1e4 if dtype == torch.float16 else -1e9
            valid = attention_mask.to(dtype=dtype)
            key_mask = (1.0 - valid).unsqueeze(1).unsqueeze(2) * min_val
            full_mask = key_mask.expand(-1, 1, seq_len, -1)
            win_block = self.sliding_block[:, :, :seq_len, :seq_len].to(dtype=dtype) * min_val
            return {"full_attention": full_mask, "sliding_attention": full_mask + win_block}
        return build_clean_masks(self.backbone.config, hidden_states, attention_mask, export_mode=False)

    def forward_L0_L4_from_embeds(self, inputs_embeds: torch.Tensor, attention_mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        hidden_states = self.backbone.embeddings(inputs_embeds=inputs_embeds)

        layers_lo = list(self.backbone.layers)[: self.exit_layer]
        mask_map = self._build_masks(hidden_states, attention_mask)
        pos_emb = self._compute_rotary(hidden_states, [l.attention_type for l in layers_lo])
        for layer in layers_lo:
            hidden_states = layer(
                hidden_states,
                attention_mask=mask_map[layer.attention_type],
                position_embeddings=pos_emb[layer.attention_type],
            )
        return hidden_states, self.exit_norm(hidden_states)

    def forward_L0_L4(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        pruned_ids = self.orig_to_pruned[input_ids.clamp(0, self.orig_vocab_size - 1)]
        if self.emb_rank > 0:
            if self.qat_emb_enabled:
                w_q = fake_quant_sym_int4_blockwise32(self.emb_low.weight)
                low = F.embedding(pruned_ids, w_q, padding_idx=self.emb_low.padding_idx)
            else:
                low = self.emb_low(pruned_ids)
            inputs_embeds = self.emb_proj(low)
        else:
            if self.qat_emb_enabled:
                w_q = fake_quant_sym_int4_blockwise32(self.emb_table.weight)
                inputs_embeds = F.embedding(pruned_ids, w_q, padding_idx=self.emb_table.padding_idx)
            else:
                inputs_embeds = self.emb_table(pruned_ids)
        return self.forward_L0_L4_from_embeds(inputs_embeds, attention_mask)

    def forward_L4_L12(self, h_L4: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        hidden_states = h_L4
        layers_hi = list(self.backbone.layers)[self.exit_layer :]
        mask_map = self._build_masks(hidden_states, attention_mask)
        pos_emb = self._compute_rotary(hidden_states, [l.attention_type for l in layers_hi])
        for layer in layers_hi:
            hidden_states = layer(
                hidden_states,
                attention_mask=mask_map[layer.attention_type],
                position_embeddings=pos_emb[layer.attention_type],
            )
        return self.backbone.final_norm(hidden_states)

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        word_pool_matrix: torch.Tensor,
        word_valid: torch.Tensor,
        cand_mean_mask: torch.Tensor,
        cand_start_mask: torch.Tensor,
        cand_end_mask: torch.Tensor,
        cand_ctx_mask: torch.Tensor,
        cand_tok_bin: torch.Tensor,
        cand_struct: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        h_L4, sub_h_L4 = self.forward_L0_L4(input_ids, attention_mask)
        sub_h_L12 = self.forward_L4_L12(h_L4, attention_mask)
        tok4, pair4, cand4 = self.head_L4(sub_h_L4, word_pool_matrix, word_valid, cand_mean_mask, cand_start_mask, cand_end_mask, cand_ctx_mask, cand_tok_bin, cand_struct)
        tok12, pair12, cand12 = self.head_L12(sub_h_L12, word_pool_matrix, word_valid, cand_mean_mask, cand_start_mask, cand_end_mask, cand_ctx_mask, cand_tok_bin, cand_struct)
        return {
            "tok_4": tok4, "pair_4": pair4, "cand_4": cand4,
            "tok_12": tok12, "pair_12": pair12, "cand_12": cand12,
        }


class ExportL0L4(nn.Module):
    """Standalone LiteRT wrapper for L0..L4 + Exit Head."""

    def __init__(self, core: UnifiedMweV4) -> None:
        super().__init__()
        self.core = core

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        word_pool_matrix: torch.Tensor,
        word_valid: torch.Tensor,
        cand_mean_mask: torch.Tensor,
        cand_start_mask: torch.Tensor,
        cand_end_mask: torch.Tensor,
        cand_ctx_mask: torch.Tensor,
        cand_tok_bin: torch.Tensor,
        cand_struct: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        h_L4, sub_h_L4 = self.core.forward_L0_L4(input_ids, attention_mask)
        tok4, pair4, cand4 = self.core.head_L4(
            sub_h_L4, word_pool_matrix, word_valid, cand_mean_mask, cand_start_mask, cand_end_mask, cand_ctx_mask, cand_tok_bin, cand_struct
        )
        return h_L4, tok4, pair4, cand4


class ExportL0L4NoEmb(nn.Module):
    """Standalone LiteRT wrapper for L0..L4 + Exit Head taking pre-embedded inputs."""

    def __init__(self, core: UnifiedMweV4) -> None:
        super().__init__()
        self.core = core

    def forward(
        self,
        inputs_embeds: torch.Tensor,
        attention_mask: torch.Tensor,
        word_pool_matrix: torch.Tensor,
        word_valid: torch.Tensor,
        cand_mean_mask: torch.Tensor,
        cand_start_mask: torch.Tensor,
        cand_end_mask: torch.Tensor,
        cand_ctx_mask: torch.Tensor,
        cand_tok_bin: torch.Tensor,
        cand_struct: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        h_L4, sub_h_L4 = self.core.forward_L0_L4_from_embeds(inputs_embeds, attention_mask)
        tok4, pair4, cand4 = self.core.head_L4(
            sub_h_L4, word_pool_matrix, word_valid, cand_mean_mask, cand_start_mask, cand_end_mask, cand_ctx_mask, cand_tok_bin, cand_struct
        )
        return h_L4, tok4, pair4, cand4


class ExportL4L12(nn.Module):
    """Standalone LiteRT wrapper for L4..L12 + Final Head."""

    def __init__(self, core: UnifiedMweV4) -> None:
        super().__init__()
        self.core = core

    def forward(
        self,
        h_L4: torch.Tensor,
        attention_mask: torch.Tensor,
        word_pool_matrix: torch.Tensor,
        word_valid: torch.Tensor,
        cand_mean_mask: torch.Tensor,
        cand_start_mask: torch.Tensor,
        cand_end_mask: torch.Tensor,
        cand_ctx_mask: torch.Tensor,
        cand_tok_bin: torch.Tensor,
        cand_struct: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        sub_h_L12 = self.core.forward_L4_L12(h_L4, attention_mask)
        tok12, pair12, cand12 = self.core.head_L12(
            sub_h_L12, word_pool_matrix, word_valid, cand_mean_mask, cand_start_mask, cand_end_mask, cand_ctx_mask, cand_tok_bin, cand_struct
        )
        return tok12, pair12, cand12
