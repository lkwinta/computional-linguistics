import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.attention import sdpa_kernel, SDPBackend

# Rotary Positional Embedding (RoPE) function
# Applies a rotation to each pair of dimensions in the input tensor based on position and frequency
# 
# It provides a way to encode positional information into the input tensor without adding explicit positional embeddings.
def apply_rope(x, start_pos = 0, base = 10000.0):
    N, H, T, D = x.shape

    # we divide the vector x into pairs 
    # q = [(q0, q1), (q2, q3), (q4, q5), ..., (q62, q63)]
    #
    positions = torch.arange(
        start_pos, start_pos + T,
        device=x.device,
        dtype=torch.float32
    )

    #
    # We want to "rotate" each pair with the corresponding angle
    # 
    freqs = base ** (
        -torch.arange(
            0, D, 2,
            device=x.device,
            dtype=torch.float32
        ) / D
    )

    angles = positions[:, None] * freqs[None, :]

    cos = angles.cos()[None, None, :, :]
    sin = angles.sin()[None, None, :, :]

    x_even = x[..., ::2]
    x_odd = x[..., 1::2]

    # we apply the rotation formula for vectors in each pair
    # 
    # x' = x * cos(theta) - y * sin(theta)
    # y' = x * sin(theta) + y * cos(theta)
    # 
    rotated = torch.stack(
        (
            x_even * cos - x_odd * sin,
            x_even * sin + x_odd * cos
        ),
        dim=-1
    )

    return rotated.flatten(-2).to(x.dtype)

def attention(q, k, v, dropout_p, type: str):
    if type == "naive":
        scores = q @ k.transpose(-2, -1)
        scores = scores / math.sqrt(q.size(-1))

        mask = torch.triu(
            torch.ones(q.size(-2), k.size(-2), dtype=torch.bool, device=scores.device),
            diagonal=1
        )
        scores = scores.masked_fill(mask, float("-inf"))
        weights = torch.softmax(scores, dim=-1)
        weights = F.dropout(weights, p=dropout_p, training=True)
        return weights @ v
    elif type == "flash":
        with sdpa_kernel(SDPBackend.FLASH_ATTENTION):
            return F.scaled_dot_product_attention(
                q, k, v,
                dropout_p=dropout_p,
                is_causal=True
            )
    else:
        raise ValueError("Unknown attention type")

class MultiHeadAttention(nn.Module):
    def __init__(self, dim, num_heads, dropout=0.1, attn_type="naive"):
        super().__init__()
        assert dim % num_heads == 0

        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.attn_type = attn_type

        self.qkv = nn.Linear(dim, 3 * dim, bias=False)
        self.proj = nn.Linear(dim, dim, bias=False)
        self.attn_dropout_p = dropout
        self.resid_dropout = nn.Dropout(dropout)

    def forward(self, x):
        B, T, C = x.shape

        q, k, v = self.qkv(x).chunk(3, dim=-1)

        q = q.view(B, T, self.num_heads, self.head_dim).transpose(1, 2)
        k = k.view(B, T, self.num_heads, self.head_dim).transpose(1, 2)
        v = v.view(B, T, self.num_heads, self.head_dim).transpose(1, 2)

        q = apply_rope(q)
        k = apply_rope(k)

        out = attention(
            q, k, v,
            dropout_p=self.attn_dropout_p if self.training else 0.0,
            type=self.attn_type
        )

        out = out.transpose(1, 2).contiguous().view(B, T, C)
        return self.resid_dropout(self.proj(out))


class MLP(nn.Module):
    def __init__(self, dim, hidden_dim, dropout=0.1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, dim),
            nn.Dropout(dropout),
        )

    def forward(self, x):
        return self.net(x)


class TransformerBlock(nn.Module):
    def __init__(self, dim, num_heads, ff_hidden_dim, dropout=0.1, attn_type="naive"):
        super().__init__()

        self.norm1 = nn.LayerNorm(dim)
        self.attn = MultiHeadAttention(dim, num_heads, dropout=dropout, attn_type=attn_type)

        self.norm2 = nn.LayerNorm(dim)
        self.mlp = MLP(dim, ff_hidden_dim, dropout=dropout)


    def forward(self, x):
        x = x + self.attn(self.norm1(x))
        x = x + self.mlp(self.norm2(x))
        return x


class LanguageTransformer(nn.Module):
    def __init__(self, 
                 vocab_size, 
                 dim,
                 num_heads, 
                 ff_hidden_dim, 
                 num_layers, 
                 block_size, 
                 weight_tying=True,
                 dropout=0.1,
                 attn_type="naive"):
        super().__init__()

        self.block_size = block_size

        self.token_embedding = nn.Embedding(vocab_size, dim)
        self.embedding_dropout = nn.Dropout(dropout)

        self.blocks = nn.ModuleList()

        for _ in range(num_layers):
            block = TransformerBlock(
                dim, num_heads, ff_hidden_dim, dropout=dropout, attn_type=attn_type
            )
            self.blocks.append(block)

        self.norm = nn.LayerNorm(dim)
        self.lm_head = nn.Linear(dim, vocab_size, bias=False)

        if weight_tying:
            self.lm_head.weight = self.token_embedding.weight

        self.apply(self._init_weights)

    def forward(self, token_ids):
        x = self.token_embedding(token_ids)
        x = self.embedding_dropout(x)

        for block in self.blocks:
            x = block(x)

        x = self.norm(x)
        x = self.lm_head(x)
        return x

    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)

        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
