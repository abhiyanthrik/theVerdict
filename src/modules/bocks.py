import torch
import torch.nn as nn
from .layers import LayerNorm, FeedForward


class CausalAttention(nn.Module):
    def __init__(self, cfg: dict):
        super().__init__()
        assert(cfg["emb_dim"]%cfg["n_heads"]==0), "Embedding Dimension must be divisible by number of Heads"
        self.h_dim = cfg["emb_dim"] // cfg["n_heads"]
        self.emb_dim = cfg["emb_dim"]
        self.n_heads = cfg["n_heads"]
        self.W_query = nn.Linear(cfg["emb_dim"], cfg["emb_dim"], bias=cfg["qkv_bias"])
        self.W_key = nn.Linear(cfg["emb_dim"], cfg["emb_dim"], bias=cfg["qkv_bias"])
        self.W_val = nn.Linear(cfg["emb_dim"], cfg["emb_dim"], bias=cfg["qkv_bias"])
        self.dropout = nn.Dropout(cfg["dropout"])
        self.projection = nn.Linear(cfg["emb_dim"], cfg["emb_dim"])
        mask = torch.triu(torch.ones(cfg["context_len"], cfg["context_len"]), diagonal=1)
        self.register_buffer(
            "mask",
            mask
        )

    def forward(self, x:torch.Tensor):
        b, context_len, emb_dim = x.shape
        queries = self.W_query(x)
        keys = self.W_key(x)
        vals = self.W_val(x)

        queries = queries.view(b, context_len, self.n_heads, self.h_dim).transpose(1, 2)
        keys = keys.view(b, context_len, self.n_heads, self.h_dim).transpose(1, 2)
        vals = vals.view(b, context_len, self.n_heads, self.h_dim).transpose(1, 2)

        attention_scores = queries @ keys.transpose(2, 3)
        attention_scores.masked_fill_(
            self.mask.bool()[:context_len, :context_len], -torch.inf
        )
        attention_weights = torch.softmax(
            attention_scores / keys.shape[-1] ** 0.5,
            dim=-1
        )
        attention_scores = self.dropout(attention_weights)
        context = (attention_scores @ vals).transpose(1, 2).contiguous().view(b, context_len, self.emb_dim)
        return self.projection(context)


class TransformerBlock(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.attention = CausalAttention(cfg)
        self.dropout = nn.Dropout(cfg["dropout"])
        self.ln1 = LayerNorm(cfg["emb_dim"])
        self.ln2 = LayerNorm(cfg["emb_dim"])
        self.ff = FeedForward(cfg["emb_dim"])

    def forward(self, x):
        shortcut = x
        x = self.ln1(x)
        x = self.attention(x)
        x = self.dropout(x)
        x += shortcut
        shortcut = x
        x = self.ln2(x)
        x = self.ff(x)
        x = self.dropout(x)
        x += shortcut
        return x

def causal_unit_test():
    from configs.attention import GPT_CONFIG_124M

    torch.manual_seed(123)
    inputs = torch.randn(8, 1024, 768)
    causal_attention = CausalAttention(GPT_CONFIG_124M)
    outputs = causal_attention(inputs)
    assert (inputs.shape == outputs.shape), "Causal Attention has issues"

def transformer_block_unit_test():
    # todo: write the unit test
    ...

if __name__ == '__main__':
    causal_unit_test()
