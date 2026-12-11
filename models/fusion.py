import torch.nn as nn
import torch
import torch.nn.functional as F
class FeatureFusion(nn.Module):
    def __init__(self):
        super(FeatureFusion, self).__init__()
        self.w1 = nn.Parameter(torch.tensor(1.0))
        self.w2 = nn.Parameter(torch.tensor(0.2))

    def forward(self, cnn_output, vit_output):
        if cnn_output.shape != vit_output.shape:
            raise ValueError("CNN and ViT outputs must have the same shape")

        output = self.w1 * cnn_output + self.w2 * vit_output
        return output

class SimpleCrossAttention(nn.Module):
    def __init__(self, cnn_dim, vit_dim, emb_dim, num_heads, att_dropout=0.0, dropout=0.0):
        super(SimpleCrossAttention, self).__init__()
        self.emb_dim = emb_dim
        self.num_heads = num_heads
        self.scale = emb_dim ** -0.5

        assert emb_dim % num_heads == 0, "emb_dim must be divisible by num_heads"
        self.depth = emb_dim // num_heads
        self.cnn_proj = nn.Linear(cnn_dim, emb_dim)
        self.vit_proj = nn.Linear(vit_dim, emb_dim)
        self.Wq = nn.Linear(emb_dim, emb_dim)
        self.Wk = nn.Linear(emb_dim, emb_dim)
        self.Wv = nn.Linear(emb_dim, emb_dim)
        self.att_dropout = nn.Dropout(att_dropout)
        self.dropout = nn.Dropout(dropout)

    def forward(self, cnn_features, vit_features, pad_mask=None):
        '''
        :param cnn_features: [batch_size, cnn_dim]
        :param vit_features: [batch_size, vit_dim]
        :param pad_mask: [batch_size, seq_len, seq_len] (??)
        :ret
        '''
        b = cnn_features.size(0)  # batch_size

        # ?????????????
        cnn_features = self.cnn_proj(cnn_features)  # [batch_size, emb_dim]
        vit_features = self.vit_proj(vit_features)  # [batch_size, emb_dim]

        # ????????
        Q = self.Wq(cnn_features).view(b, self.num_heads, self.depth)  # [batch_size, num_heads, depth]
        K = self.Wk(vit_features).view(b, self.num_heads, self.depth)  # [batch_size, num_heads, depth]
        V = self.Wv(vit_features).view(b, self.num_heads, self.depth)  # [batch_size, num_heads, depth]

        # ???????
        att_weights = torch.einsum('bid,bjd->bij', Q, K) * self.scale  # [batch_size, num_heads, num_heads]
        if pad_mask is not None:
            pad_mask = pad_mask.unsqueeze(1).repeat(1, self.num_heads, 1, 1)
            att_weights = att_weights.masked_fill(pad_mask, float('-inf'))

        att_weights = F.softmax(att_weights, dim=-1)
        att_weights = self.att_dropout(att_weights)

        # ???????
        out = torch.einsum('bij,bjd->bid', att_weights, V)  # [batch_size, num_heads, depth]
        out = out.view(b, self.emb_dim)  # [batch_size, emb_dim]

        # ??dropout
        out = self.dropout(out)

        return out