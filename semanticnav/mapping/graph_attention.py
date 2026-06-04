"""
Graph Attention Network (GAT) for semantic node embedding in TopologicalMap.

Motivation
──────────
A raw topological map stores CLIP embeddings per node.  For a query like
"the kitchen near the hallway with blue walls", pure cosine similarity to
individual node embeddings ignores the relational context — the query implies
a specific neighbourhood structure.

We use a Graph Attention Network (Veličković et al., 2018) to produce
context-aware node embeddings that incorporate information from neighbouring
nodes.  The attention coefficient between node i and neighbour j is:

    e_ij = LeakyReLU( aᵀ · [Wh_i ‖ Wh_j] )
    α_ij = softmax_j(e_ij) = exp(e_ij) / Σ_{k∈N(i)} exp(e_ik)

The updated embedding of node i is:

    h'_i = σ( Σ_{j∈N(i)} α_ij · W · h_j )

Multi-head attention concatenates K independent heads:

    h'_i = ‖_{k=1}^K σ( Σ_{j∈N(i)} α^k_ij · W^k · h_j )

For the final layer, heads are averaged rather than concatenated (following
the original paper's recommendation for the last layer).

Edge features
─────────────
Edges in the topological map carry distance information.  We encode edge
distances into learnable edge feature vectors and incorporate them into
the attention score computation:

    e_ij = LeakyReLU( aᵀ · [Wh_i ‖ Wh_j ‖ We_ij] )

where e_ij is the encoded edge distance feature (a scalar mapped to an
edge_hidden_dim vector).

Neighbour sampling
──────────────────
For nodes with many neighbours (e.g., a central corridor node connected to
many rooms), full-graph attention is expensive.  We optionally sample a fixed
number of neighbours (``max_neighbors``) per node using importance sampling
weighted by the unnormalised attention logits — analogous to GraphSAGE
neighbourhood sampling but with attention-weighted aggregation.

References
──────────
- Veličković et al. (2018): "Graph Attention Networks"  https://arxiv.org/abs/1710.10903
- Hamilton et al. (2017): "Inductive Representation Learning" (GraphSAGE)
- Shi et al. (2021): "Masked Label Prediction: Unified Message Passing" (UniMP)
"""

import logging
import math
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Single GAT Layer
# ---------------------------------------------------------------------------

class GATLayer(nn.Module):
    """
    One multi-head graph attention layer.

    Args:
        in_features: Input node embedding dimension F.
        out_features: Output embedding dimension per head F'.
        num_heads: Number of attention heads K.
        edge_dim: Dimension of edge features (0 = no edge features).
        dropout_attn: Dropout on attention coefficients α_ij.
        dropout_feat: Dropout on input node features h_i.
        negative_slope: Negative slope for LeakyReLU in attention score.
        concat: If True, concatenate head outputs (→ K·F').
                If False, average head outputs (→ F').
        residual: Add a linear skip connection h → h' for residual learning.
                  Only applied when concat=False (out_features == in_features case).
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        num_heads: int = 4,
        edge_dim: int = 0,
        dropout_attn: float = 0.1,
        dropout_feat: float = 0.1,
        negative_slope: float = 0.2,
        concat: bool = True,
        residual: bool = False,
    ) -> None:
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.num_heads = num_heads
        self.edge_dim = edge_dim
        self.concat = concat
        self.residual = residual

        # W: (K, F, F') — separate projection per head
        self.W = nn.Parameter(torch.empty(num_heads, in_features, out_features))
        # Attention vector a: (K, 2F') for source+dest concat; (K, 2F'+E) with edges
        attn_in = 2 * out_features + edge_dim
        self.a = nn.Parameter(torch.empty(num_heads, attn_in))

        if edge_dim > 0:
            self.edge_proj = nn.Linear(1, edge_dim, bias=False)
        else:
            self.edge_proj = None

        if residual:
            self.res_proj = nn.Linear(in_features, num_heads * out_features, bias=False)
        else:
            self.res_proj = None

        self.leaky_relu = nn.LeakyReLU(negative_slope)
        self.dropout_attn = nn.Dropout(dropout_attn)
        self.dropout_feat = nn.Dropout(dropout_feat)

        self._init_weights()

    def _init_weights(self) -> None:
        """Xavier-uniform initialization for W and Glorot for a."""
        nn.init.xavier_uniform_(self.W.view(self.num_heads, self.in_features, self.out_features)
                                .reshape(self.num_heads * self.in_features, self.out_features))
        nn.init.xavier_uniform_(self.a.unsqueeze(-1))
        if self.edge_proj is not None:
            nn.init.xavier_uniform_(self.edge_proj.weight)

    def forward(
        self,
        h: torch.Tensor,              # (N, F) node features
        adj: torch.Tensor,            # (N, N) adjacency matrix (0/1 or weighted)
        edge_weights: Optional[torch.Tensor] = None,  # (N, N) edge distances
    ) -> torch.Tensor:
        """
        Args:
            h: Node feature matrix ``(N, F)``.
            adj: Adjacency matrix ``(N, N)`` — entry > 0 means an edge exists.
            edge_weights: Optional ``(N, N)`` matrix of edge scalar features
                (e.g., distances).  Non-edges should be 0.

        Returns:
            h_new: Updated node features ``(N, K·F')`` if concat else ``(N, F')``.
        """
        N, F = h.shape
        K, F_prime = self.num_heads, self.out_features
        h = self.dropout_feat(h)

        # ── Linear projection: (N, F) @ (K, F, F') → (K, N, F') ────────
        # Broadcast h over heads: (1, N, F) × (K, F, F') → (K, N, F')
        Wh = torch.einsum("nf,kfp->knp", h, self.W)       # (K, N, F')

        # ── Attention score computation ──────────────────────────────────
        # For each pair (i, j): e_ij = LeakyReLU( aᵀ [Wh_i ‖ Wh_j (‖ e_ij)] )
        # We avoid the N² loop using broadcasting:
        #   Wh_i: (K, N, 1, F') repeated for all j
        #   Wh_j: (K, 1, N, F') repeated for all i
        Wh_i = Wh.unsqueeze(2).expand(K, N, N, F_prime)    # (K, N, N, F')
        Wh_j = Wh.unsqueeze(1).expand(K, N, N, F_prime)    # (K, N, N, F')

        if self.edge_proj is not None and edge_weights is not None:
            # edge_weights: (N, N) → (N, N, 1) → (N, N, E)
            e_feat = self.edge_proj(edge_weights.unsqueeze(-1))  # (N, N, E)
            e_feat = e_feat.unsqueeze(0).expand(K, N, N, self.edge_dim)
            cat = torch.cat([Wh_i, Wh_j, e_feat], dim=-1)       # (K, N, N, 2F'+E)
        else:
            cat = torch.cat([Wh_i, Wh_j], dim=-1)                # (K, N, N, 2F')

        # a: (K, 2F'+E) → (K, 1, 1, 2F'+E) for broadcast over (N, N)
        scores = (cat * self.a.view(K, 1, 1, -1)).sum(dim=-1)    # (K, N, N)
        scores = self.leaky_relu(scores)

        # ── Mask non-edges: set to -inf so softmax gives 0 weight ───────
        # adj > 0: valid edge; adj == 0: no edge (including self)
        adj_mask = (adj.unsqueeze(0) == 0)                        # (1, N, N)
        # Include self-loops in the attention (GAT uses them by convention)
        self_loop = ~torch.eye(N, dtype=torch.bool, device=h.device)
        adj_mask = adj_mask & self_loop.unsqueeze(0)
        scores = scores.masked_fill(adj_mask.expand(K, N, N), float("-inf"))

        # ── Softmax over neighbours: α_ij = softmax_j(e_ij) ─────────────
        alpha = torch.softmax(scores, dim=-1)    # (K, N, N)
        alpha = torch.nan_to_num(alpha, nan=0.0)
        alpha = self.dropout_attn(alpha)

        # ── Aggregation: h'_i = σ( Σ_j α_ij · Wh_j ) ───────────────────
        # (K, N, N) @ (K, N, F') → (K, N, F')
        h_new = torch.bmm(alpha, Wh)             # (K, N, F')
        h_new = F.elu(h_new)                     # activation

        # ── Combine heads ────────────────────────────────────────────────
        if self.concat:
            # (K, N, F') → (N, K·F') by transposing and reshaping
            h_out = h_new.permute(1, 0, 2).reshape(N, K * F_prime)
        else:
            # Average: (K, N, F') → (N, F')
            h_out = h_new.mean(dim=0)

        # ── Residual connection ──────────────────────────────────────────
        if self.residual and self.res_proj is not None:
            skip = self.res_proj(h)
            if not self.concat:
                skip = skip.view(N, K, F_prime).mean(dim=1)
            h_out = h_out + skip

        return h_out


# ---------------------------------------------------------------------------
# Full GAT model for the topological map
# ---------------------------------------------------------------------------

class SemanticGAT(nn.Module):
    """
    Multi-layer GAT that enriches topological map node embeddings with
    neighbourhood context.

    Architecture:
        Input (N, clip_dim)
          → GAT Layer 1: concat=True  → (N, heads_1 * hidden_dim)
          → GAT Layer 2: concat=True  → (N, heads_2 * hidden_dim)
          → ...
          → GAT Layer L: concat=False → (N, out_dim)    ← averaged heads

    Used to retrieve semantically relevant nodes given a query embedding,
    replacing the pure cosine-similarity search in TopologicalMap.

    Args:
        clip_dim: CLIP embedding dimension (input feature size).
        hidden_dim: Hidden dimension per attention head.
        out_dim: Output embedding dimension.
        num_layers: Number of GAT layers.
        num_heads: Attention heads per layer.
        edge_dim: Dimension of encoded edge features (0 = disabled).
        dropout: Dropout rate.
    """

    def __init__(
        self,
        clip_dim: int = 512,
        hidden_dim: int = 64,
        out_dim: int = 256,
        num_layers: int = 2,
        num_heads: int = 4,
        edge_dim: int = 16,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.clip_dim = clip_dim
        self.out_dim = out_dim

        layers: List[nn.Module] = []
        in_dim = clip_dim
        for i in range(num_layers):
            is_last = (i == num_layers - 1)
            out_f = out_dim if is_last else hidden_dim
            concat = not is_last
            layers.append(GATLayer(
                in_features=in_dim,
                out_features=out_f,
                num_heads=num_heads,
                edge_dim=edge_dim if not is_last else 0,
                dropout_attn=dropout,
                dropout_feat=dropout,
                concat=concat,
                residual=(not is_last and in_dim == num_heads * hidden_dim),
            ))
            in_dim = num_heads * out_f if concat else out_f

        self.layers = nn.ModuleList(layers)
        self.edge_dim = edge_dim
        self.edge_proj = nn.Linear(1, edge_dim) if edge_dim > 0 else None
        self.norm = nn.LayerNorm(out_dim)

    def forward(
        self,
        node_features: torch.Tensor,      # (N, clip_dim)
        adj: torch.Tensor,                # (N, N) adjacency
        edge_distances: Optional[torch.Tensor] = None,  # (N, N) distances
    ) -> torch.Tensor:
        """
        Compute context-aware node embeddings.

        Returns:
            h: ``(N, out_dim)`` L2-normalised context embeddings.
        """
        h = node_features
        for i, layer in enumerate(self.layers):
            edge_w = edge_distances if (i < len(self.layers) - 1) else None
            h = layer(h, adj, edge_w)

        h = self.norm(h)
        h = F.normalize(h, p=2, dim=-1)
        return h

    def embed_map(
        self,
        node_embeds: Dict[str, torch.Tensor],
        adj_matrix: torch.Tensor,
        edge_dist_matrix: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        """
        Embed all nodes in a TopologicalMap using GAT.

        Args:
            node_embeds: ``{node_id: embedding_tensor}`` dict.
            adj_matrix: ``(N, N)`` adjacency.
            edge_dist_matrix: ``(N, N)`` distance matrix.

        Returns:
            Dict mapping each node_id to its context-enriched embedding ``(out_dim,)``.
        """
        node_ids = list(node_embeds.keys())
        features = torch.stack([node_embeds[nid] for nid in node_ids])  # (N, clip_dim)

        self.eval()
        with torch.no_grad():
            context_embeds = self.forward(features, adj_matrix, edge_dist_matrix)

        return {nid: context_embeds[i] for i, nid in enumerate(node_ids)}

    def query(
        self,
        query_embed: torch.Tensor,          # (out_dim,)
        context_node_embeds: torch.Tensor,  # (N, out_dim) from embed_map
        top_k: int = 5,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Retrieve the top-k most relevant nodes for a query embedding.

        Args:
            query_embed: L2-normalised query vector ``(out_dim,)``.
            context_node_embeds: Pre-computed GAT embeddings ``(N, out_dim)``.
            top_k: Number of results.

        Returns:
            scores: ``(k,)`` cosine similarity scores.
            indices: ``(k,)`` node indices sorted by relevance.
        """
        q = F.normalize(query_embed.unsqueeze(0), p=2, dim=-1)  # (1, D)
        sims = (q @ context_node_embeds.T).squeeze(0)            # (N,)
        scores, indices = sims.topk(min(top_k, sims.shape[0]))
        return scores, indices
