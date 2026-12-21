"""Pruned mmBERT-small word-level + symmetric pair MWE tagger."""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModel


class PrunedMmBertMwe(nn.Module):
    def __init__(
        self,
        model_id: str,
        keep_ids: list[int],
        unk_orig_id: int = 0,
        pair_dim: int = 128,
        max_dist: int = 15,
        attn_impl: str = "sdpa",
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.model_id = model_id
        self.pair_dim = pair_dim
        self.max_dist = max_dist

        try:
            backbone = AutoModel.from_pretrained(model_id, attn_implementation=attn_impl)
        except Exception:
            backbone = AutoModel.from_pretrained(model_id, attn_implementation="eager")

        old_emb = backbone.get_input_embeddings()
        orig_vocab, hidden_size = old_emb.weight.shape
        self.orig_vocab_size = orig_vocab
        self.pruned_vocab_size = len(keep_ids)
        self.hidden_size = hidden_size

        keep_tensor = torch.tensor(keep_ids, dtype=torch.long)
        new_emb = nn.Embedding(
            self.pruned_vocab_size,
            hidden_size,
            padding_idx=keep_ids.index(old_emb.padding_idx)
            if old_emb.padding_idx in keep_ids
            else None,
        )
        with torch.no_grad():
            new_emb.weight.copy_(old_emb.weight.index_select(0, keep_tensor))
        backbone.set_input_embeddings(new_emb)

        fallback_idx = keep_ids.index(unk_orig_id) if unk_orig_id in keep_ids else 0
        orig_to_pruned = torch.full((orig_vocab,), fallback_idx, dtype=torch.long)
        orig_to_pruned[keep_tensor] = torch.arange(self.pruned_vocab_size, dtype=torch.long)
        self.register_buffer("orig_to_pruned", orig_to_pruned, persistent=True)

        self.backbone = backbone
        self.dropout = nn.Dropout(dropout)
        self.token_head = nn.Linear(hidden_size, 2)  # [fixed_phrase, proper_name]
        self.q_proj = nn.Linear(hidden_size, pair_dim)
        self.k_proj = nn.Linear(hidden_size, pair_dim)
        self.dist_emb = nn.Embedding(max_dist + 1, 1)

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        word_pool_matrix: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        # Map original tokenizer IDs into the pruned 12-language embedding table.
        pruned_ids = self.orig_to_pruned[input_ids.clamp(0, self.orig_vocab_size - 1)]
        outputs = self.backbone(input_ids=pruned_ids, attention_mask=attention_mask)
        sub_h = outputs.last_hidden_state  # [B, L, H]

        # Average subword hidden states into surface-word representations [B, W, H].
        word_h = torch.bmm(word_pool_matrix, sub_h)
        word_h = self.dropout(word_h)

        tok_logits = self.token_head(word_h)  # [B, W, 2]

        q = self.q_proj(word_h)  # [B, W, D]
        k = self.k_proj(word_h)  # [B, W, D]
        scale = 1.0 / (2.0 * math.sqrt(self.pair_dim))
        qk = torch.bmm(q, k.transpose(1, 2))
        sym_logits = (qk + qk.transpose(1, 2)) * scale

        w_len = word_h.size(1)
        pos = torch.arange(w_len, device=word_h.device)
        dist = (pos.unsqueeze(0) - pos.unsqueeze(1)).abs().clamp(max=self.max_dist)
        dist_bias = self.dist_emb(dist).squeeze(-1).unsqueeze(0)  # [1, W, W]
        pair_logits = sym_logits + dist_bias
        return tok_logits, pair_logits


def compute_loss(
    tok_logits: torch.Tensor,
    pair_logits: torch.Tensor,
    fixed_tok_target: torch.Tensor,
    fixed_tok_weight: torch.Tensor,
    name_tok_target: torch.Tensor,
    name_tok_weight: torch.Tensor,
    pair_target: torch.Tensor,
    pair_weight: torch.Tensor,
    fixed_pos_weight: float = 2.0,
    pair_pos_weight: float = 4.0,
    name_loss_scale: float = 0.25,
    label_smoothing: float = 0.0,
    example_neg_weight: torch.Tensor | None = None,
    inter_phrase_neg_weight: float = 4.0,
) -> tuple[torch.Tensor, dict[str, float]]:
    if label_smoothing > 0.0:
        ls = label_smoothing
        ft_t = fixed_tok_target * (1.0 - ls) + 0.5 * ls
        pt_t = pair_target * (1.0 - ls) + 0.5 * ls
        nt_t = name_tok_target * (1.0 - ls) + 0.5 * ls
    else:
        ft_t = fixed_tok_target
        pt_t = pair_target
        nt_t = name_tok_target

    if example_neg_weight is not None:
        neg_w_tok = example_neg_weight.unsqueeze(1)
        eff_tok_w = fixed_tok_weight * torch.where(fixed_tok_target > 0.5, torch.ones_like(fixed_tok_target), neg_w_tok)
        neg_w_pair = example_neg_weight.unsqueeze(1).unsqueeze(2)
        eff_pair_neg_w = pair_weight * torch.where(pair_target > 0.5, torch.ones_like(pair_target), neg_w_pair)
    else:
        eff_tok_w = fixed_tok_weight
        eff_pair_neg_w = pair_weight

    # Up-weight negative pairs linking two tokens that belong to different positive fixed phrases.
    # Masked 1/3 pairs keep weight 0.0 because multiplication preserves zero.
    if inter_phrase_neg_weight != 1.0:
        both_fixed = (fixed_tok_target > 0.5).unsqueeze(2) & (fixed_tok_target > 0.5).unsqueeze(1)
        inter_phrase_neg = both_fixed & (pair_target < 0.5)
        eff_pair_neg_w = eff_pair_neg_w * torch.where(
            inter_phrase_neg,
            torch.full_like(eff_pair_neg_w, inter_phrase_neg_weight),
            torch.ones_like(eff_pair_neg_w),
        )

    # Fixed-phrase token loss (channel 0)
    fixed_logits = tok_logits[:, :, 0]
    pw_tok = torch.tensor(fixed_pos_weight, device=fixed_logits.device)
    tok_bce = F.binary_cross_entropy_with_logits(
        fixed_logits, ft_t, reduction="none", pos_weight=pw_tok
    )
    tok_denom = eff_tok_w.sum().clamp(min=1.0)
    tok_loss = (tok_bce * eff_tok_w).sum() / tok_denom

    # Symmetric upper-triangle pair loss
    w_len = pair_logits.size(1)
    triu = torch.triu(
        torch.ones((w_len, w_len), dtype=torch.bool, device=pair_logits.device), diagonal=1
    ).unsqueeze(0)
    eff_pair_w = eff_pair_neg_w * triu.float()
    pw_pair = torch.tensor(pair_pos_weight, device=pair_logits.device)
    pair_bce = F.binary_cross_entropy_with_logits(
        pair_logits, pt_t, reduction="none", pos_weight=pw_pair
    )
    pair_denom = eff_pair_w.sum().clamp(min=1.0)
    pair_loss = (pair_bce * eff_pair_w).sum() / pair_denom

    # Auxiliary proper-name token loss (channel 1), only where has_name_labels is True
    name_logits = tok_logits[:, :, 1]
    name_bce = F.binary_cross_entropy_with_logits(
        name_logits, nt_t, reduction="none"
    )
    name_denom = name_tok_weight.sum()
    if name_denom.item() > 0:
        name_loss = (name_bce * name_tok_weight).sum() / name_denom
    else:
        name_loss = torch.zeros((), device=name_logits.device)

    total = tok_loss + pair_loss + name_loss_scale * name_loss
    return total, {
        "tok": float(tok_loss.detach().cpu().item()),
        "pair": float(pair_loss.detach().cpu().item()),
        "name": float(name_loss.detach().cpu().item()),
        "total": float(total.detach().cpu().item()),
    }


def decode_fixed_phrases(
    tok_probs: list[float],
    pair_probs: list[list[float]],
    token_ids: list[int],
    tok_thresh: float = 0.5,
    pair_thresh: float = 0.5,
    max_len: int = 8,
) -> list[tuple[int, ...]]:
    n = len(tok_probs)
    if n < 2:
        return []
    soft_thresh = tok_thresh * 0.8
    edges: list[tuple[float, int, int]] = []
    for i in range(n):
        if tok_probs[i] < soft_thresh:
            continue
        for j in range(i + 1, n):
            if tok_probs[j] < soft_thresh:
                continue
            if tok_probs[i] < tok_thresh and tok_probs[j] < tok_thresh:
                continue
            p_ij = pair_probs[i][j]
            if p_ij >= pair_thresh:
                edges.append((p_ij, i, j))
    if not edges:
        return []

    # Average/min-linkage agglomerative merging adding strongest edges first.
    # Prevents a single spurious cross-edge from gluing two separate phrases into one blob.
    edges.sort(key=lambda x: x[0], reverse=True)
    parent = list(range(n))
    members: dict[int, list[int]] = {idx: [idx] for idx in range(n)}
    min_cross_thresh = pair_thresh * 0.70

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for _, i, j in edges:
        ri, rj = find(i), find(j)
        if ri == rj:
            continue
        group_a = members[ri]
        group_b = members[rj]
        if len(group_a) + len(group_b) > max_len:
            continue
        cross_probs = [
            pair_probs[a][b] if a < b else pair_probs[b][a]
            for a in group_a
            for b in group_b
        ]
        if min(cross_probs) < min_cross_thresh:
            continue
        if (sum(cross_probs) / len(cross_probs)) < pair_thresh:
            continue
        parent[rj] = ri
        group_a.extend(group_b)
        del members[rj]

    out = [
        tuple(sorted(token_ids[idx] for idx in grp))
        for grp in members.values()
        if len(grp) >= 2
    ]
    out.sort()
    return out
