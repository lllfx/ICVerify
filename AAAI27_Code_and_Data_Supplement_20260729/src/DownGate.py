"""CMR-Net implementation used by the paper.

The code-to-paper correspondence is intentionally recorded at the operator
level:

* DownSample and MultiScaleCrossAttention implement the CSA hierarchy and
  directional retrieval in main-paper Section 3.3.
* GateAttentionK and AttentionScore implement the shifted-window MRG
  construction in Section 3.4 (source labels eq:cause,
  eq:inwindow-return, and eq:gate).
* BackBone implements the separate temporal/cross-stock refinement in
  Section 3.5.
* DownGate.proj and DownGate.down_mix implement the branch head and late
  linear fusion in Section 3.6 (source label eq:fusion).

These references are documentation only and do not alter the released
checkpoint computation.
"""

import torch as torch
import torch.nn as nn
#from mamba_ssm import Mamba
from base_model import SequenceModel

from torch.nn.modules.linear import Linear
from torch.nn.modules.dropout import Dropout
from torch.nn.modules.normalization import LayerNorm
import math


class DownSample(nn.Module):
    """Build the CSA hierarchy from main-paper Section 3.3.

    Width/stride-two average pooling produces lengths ceil(L / 2**k).  The
    original sequence is retained as branch k=0; coarse sequences are
    references for directional attention, not additive inputs.
    """
    def __init__(self, kernel_size, down_count, in_dim=158):
        super().__init__()
        self.kernel_size = kernel_size
        self.avg = nn.AvgPool1d(kernel_size=kernel_size, stride=kernel_size, ceil_mode=True) # 硬下采样,向上取整
        #self.avg = nn.AvgPool1d(kernel_size=3, stride=2, padding=1)
        #self.avg = ConvDownSample(in_dim=in_dim, kernel_size=3, stride=1)
        self.down_count = down_count # 可调节参数，下采样的次数

    def forward(self, x):
        x = x.permute(0, 2, 1) # B,L,C -> B,C,L

        x_down_lst = []
        x_down = x
        x_down_lst.append(x_down.permute(0, 2, 1))
        for i in range(self.down_count):
            x_down = self.avg(x_down)
            x_down_lst.append(x_down.permute(0, 2, 1))

        return x_down_lst #[ [B, L_, C] *(down_count+1) ] 这里的L_是下采样后的长度，每个都不一样，大概是L, L/2, L/4 ...

# 计算注意力分数    
## 是否可以把x当q，close当k，v，这样可以得到完整的输出，而非只是注意力分数
class AttentionScore(nn.Module):
    """Compute the signed MRG feature gate from main-paper Section 3.4.

    qtrans maps the realized-return time axis and ktrans maps each feature's
    cause trajectory to the shared latent dimension.  Their scaled inner
    product followed by tanh is the implementation of source label eq:gate
    and the learned bilinear statistic in eq:mrg-bilinear.
    """
    def __init__(self, input_dim, d_model):
        super().__init__()

        self.input_dim = input_dim
        self.d_model = d_model

        self.qtrans = nn.Linear(input_dim, d_model, bias=False)
        self.ktrans = nn.Linear(input_dim, d_model, bias=False)


    def forward(self, x, x_close):
        # [B, C, L]
        # Time-to-latent projections q_delta and K_delta (main Sec. 3.4).
        q = self.qtrans(x_close)
        k = self.ktrans(x)

        # Feature-wise signed compatibility, main source label eq:gate.
        atten_score = torch.matmul(q, k.transpose(1, 2)) / torch.sqrt(torch.tensor(self.d_model, dtype=torch.float32))
        #atten_score = torch.nn.functional.softplus(atten_score, beta=1.0)
        #atten_score = torch.softmax(atten_score, dim=-1)
        #atten_score = torch.sigmoid(atten_score)
        atten_score = torch.tanh(atten_score)
        return atten_score #[B, 1, C]
    
# close T+k下的注意力分数
# 计算门控
class GateAttentionK(nn.Module):
    """One causal MRG delay branch.

    For delay delta, features at indices 0:L-delta are paired with
    close-to-close returns over [t, t+delta].  Both endpoints lie inside the
    observation window, matching main-paper source labels eq:cause and
    eq:inwindow-return and Proposition 1 (no look-ahead).
    """
    def __init__(self, seq_len, d_model, delay):
        super().__init__()

        self.seq_len = seq_len #完整长度
        self.d_model = d_model
        self.delay = delay # close+k

        self.input_delay = seq_len - delay

        self.attention_score = AttentionScore(self.input_delay, d_model)


    def forward(self, x, x_close):
        # [B, L, C]
        #x_close = x_close[:, -self.input_delay:, :] # close 选最后的
        # r_delta[t] = close[t + delta] / close[t] - 1; no price after t0.
        x_close = x_close[:, -self.input_delay:, :] / (x_close[:, :self.input_delay, :]+1e-5) -1 # 简单收益率
        #x_close = torch.log(x_close[:, -self.input_delay:, :]+1) - torch.log(x_close[:, :self.input_delay, :]+1) # 对数收益率，记得+1减少x接近0的情况
        #x_close = (x_close-torch.mean(x_close, dim=1, keepdim=True)) / torch.std(x_close, dim=1, keepdim=True) # 时序的不行，会nan，可能输入是一样的？
        # Same-time cross-sectional normalization from main Sec. 3.4.
        x_close = (x_close-torch.mean(x_close, dim=0, keepdim=True)) / (torch.std(x_close, dim=0, keepdim=True)+1e-5) # 截面的还行，但是会掉点（轻微，待检查）
        # X_cause_delta from main source label eq:cause.
        x_delay = x[:, :self.input_delay, :]              # x 选前面的

        # print("x", x)
        # print("x_close", x_close)
        

        atten_score = self.attention_score(x_delay.permute(0, 2, 1), x_close.permute(0, 2, 1)) #[B, 1, C]

        

        # Broadcast g_delta over time: X_bar_delta = X * Broadcast(g_delta).
        x_gated = x * atten_score #+ x # [B, L,C] * [B, 1, C] = [B, L, C]， 自然广播
        # print("atten_score", atten_score)
        # print("x_gated", x_gated)
        return x_gated 
    
class TAttention(nn.Module):
    def __init__(self, d_model, nhead, dropout):
        super().__init__()
        self.d_model = d_model
        self.nhead = nhead
        
        # 使用官方 MultiheadAttention
        # batch_first=True 保证输入输出维度为 [Batch, Seq, Feature]
        self.inner_attn = nn.MultiheadAttention(
            embed_dim=d_model, 
            num_heads=nhead, 
            dropout=dropout, 
            batch_first=True
        )
        
        # 标准的 Transformer 结构配套
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_model), # 通常 FFN 扩充到 4 倍
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, d_model),
            nn.Dropout(dropout)
        )

    def forward(self, x):
        x = self.norm1(x)
        # MultiheadAttention 返回 (output, weights)
        attn_out, _ = self.inner_attn(x, x, x) 
        x = x + attn_out
        
        x = self.norm2(x)
        x = x + self.ffn(x)
        return x
    
class SAttention(nn.Module):
    def __init__(self, d_model, nhead, dropout):
        super().__init__()
        self.d_model = d_model
        self.nhead = nhead
        
        # 使用官方 MultiheadAttention
        self.inner_attn = nn.MultiheadAttention(
            embed_dim=d_model, 
            num_heads=nhead, 
            dropout=dropout, 
            batch_first=True
        )
        
        # 标准的 Transformer 结构配套
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_model), # 通常 FFN 扩充到 4 倍
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, d_model),
            nn.Dropout(dropout)
        )

    def forward(self, x):
        x = x.transpose(0,1)
        x = self.norm1(x)
        # MultiheadAttention 返回 (output, weights)
        attn_out, _ = self.inner_attn(x, x, x) 
        x = x + attn_out
        
        x = self.norm2(x)
        x = x + self.ffn(x)
        x = x.transpose(0,1)
        return x
    

class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=100):
        super(PositionalEncoding, self).__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer("pe", pe)

    def forward(self, x):
        return x + self.pe[:x.shape[1], :]

class MultiScaleCrossAttention(nn.Module):
    """
    Directional CSA retrieval from main-paper Section 3.3.

    Q: original sequence (B, L, D)
    K,V: downsampled sequence (B, L', D)
    Output: aligned to L -> (B, L, D)

    PyTorch MultiheadAttention owns the independent Q/K/V projections and
    computes the scaled-softmax retrieval shown in the CSA equations.  The
    coarse branch is never added to or concatenated with the fine input.
    """
    def __init__(self, d_model, nhead, dropout=0.1):
        super().__init__()
        self.attn = nn.MultiheadAttention(
            embed_dim=d_model,
            num_heads=nhead,
            dropout=dropout,
            batch_first=True
        )
        self.norm = nn.LayerNorm(d_model)

    def forward(self, q, kv):
        # q:  [B, L, D]
        # kv: [B, L', D]
        out, _ = self.attn(q, kv, kv)
        out = self.norm(out) #实验下来几乎没区别
        return out 


class BackBone(nn.Module):
    """Temporal then cross-stock refinement from main-paper Section 3.5."""
    def __init__(self, d_model):
        super().__init__()
        self.d_model = d_model
        self.tAtten = TAttention(self.d_model, 4, 0.1) 
        self.sAtten = SAttention(self.d_model, 4, 0.1)
    
    def forward(self, x): # [B, K, L, D] -> [B, K, L, D]
        B, K, L, D = x.shape
        x = x.view(B * K, L, -1)
        x = self.tAtten(x)
        x = x.view(B, K, L, -1)
        x = x.reshape(B, K * L, -1)     # [B, K*L, D]
        x = self.sAtten(x)             # 只在 (B, C) 上建模
        x = x.view(B, K, L, -1)
        return x


class DownGate(nn.Module):
    """Full CMR-Net graph for main-paper Sections 3.3--3.6."""
    def __init__(self, d_model=256, in_dim=158, seq_len=20, delay_lst=[1,3,5], down_count=2):
        super().__init__()
        self.in_dim = in_dim
        self.out_dim = 1
        self.d_model = d_model
        self.seq_len = seq_len
        self.pred_len = 1
 
        
        # Separate parameters preserve the distinct CSA and MRG semantics
        # described in main-paper Section 3.5.
        self.backbone_down = BackBone(self.d_model)
        self.backbone_gate = BackBone(self.d_model)

        self.embedding = nn.Linear(self.in_dim, self.d_model)

        self.proj = nn.Linear(self.d_model, self.out_dim)
        # self.proj = nn.Sequential(
        #         nn.Linear(self.d_model, self.d_model),
        #         nn.GELU(),
        #         nn.Linear(self.d_model, 1)
        #     )

        # 预测更长的方法，趋势分解或者下采样都可以，可以更换试试
        # 最终还是反应在label指引的问题
        self.down_count = down_count
        self.down_sample = DownSample(2, down_count=self.down_count, in_dim=self.in_dim)

        #self.gate_net = GateAttentionK(self.seq_len, self.d_model, 5)

        self.delay_lst = delay_lst
        self.short_len = self.seq_len
        self.gate_nets = nn.ModuleList([
            GateAttentionK(self.short_len, self.d_model, delay) 
            for delay in self.delay_lst  # 遍历列表中每一个k值，生成对应子模型
        ])

        # Late linear branch fusion, main source label eq:fusion.
        self.down_mix = nn.Linear(self.down_count+1+len(self.delay_lst), 1)

        # self.gates_down = nn.ModuleList([
        #     GateAttentionK(math.ceil(self.short_len / (2 ** i)), self.d_model, delay=2) 
        #     for i in range(self.down_count+1)
        # ])
    

        # 短期

        self.positional_encoding = PositionalEncoding(self.d_model)

        # 下采样cross
        self.down_cross_attn = nn.ModuleList([
            MultiScaleCrossAttention(self.d_model, nhead=4, dropout=0.1)
            for _ in range(self.down_count + 1)
        ])


    def forward(self, x): #[S, L, C]
        #print(x.shape)
        # The first 158 channels are Alpha158.  Close is accessed only below
        # to construct already-realized MRG returns; it is not a predictor
        # channel (main Sections 3.1 and 3.4).
        x_long = x[:, :, :self.in_dim]
        close_batch = x[:, :, -1].unsqueeze(-1)  # [B, L, 1]
        
        # CSA hierarchy and directional fine-query/coarse-reference branches.
        x_down_lst = self.down_sample(x_long)
        close_down_lst = self.down_sample(close_batch)
        x_res = torch.zeros(x_long.shape[0], self.down_count+1+len(self.delay_lst)).to(x_long.device)

        # 原始序列 embedding（作为 Query）
        x_q = self.embedding(x_long)
        x_q = self.positional_encoding(x_q)
        multi_scale_feats = []

        for i, x_down in enumerate(x_down_lst):
            #x_down = self.gates_down[i](x_down, close_down_lst[i])

            # 1. 下采样 embedding
            x_kv = self.embedding(x_down)
            x_kv = self.positional_encoding(x_kv)

            # Main Sec. 3.3: H^(0) queries H^(k) as key/value.
            x_align = self.down_cross_attn[i](x_q, x_kv)   # [B, L, D]

            multi_scale_feats.append(x_align)
        
        x_down = torch.stack(multi_scale_feats, dim=1)  # [B, K, L, D]
        x_down = self.backbone_down(x_down)
        x_down = self.proj(x_down[:, :, -1]).squeeze(-1)  # [B, K]
        x_res[:, 0:self.down_count+1] = x_down


        # MRG branches from main Sec. 3.4; delay hypotheses stay separate.
        x_short = x_long[:, -self.short_len:, :]
        close_batch = close_batch[:, -self.short_len:]
        B, L, C = x_short.shape
        K = len(self.gate_nets)
        start_col = self.down_count + 1
        
        x_gate = torch.stack(
            [gate(x_short, close_batch) for gate in self.gate_nets],
            dim=1
        )  # [B, K, L, C]

        x_gate = x_gate.view(B * K, L, -1)
        x_gate = self.embedding(x_gate)
        x_gate = self.positional_encoding(x_gate)
        x_gate = x_gate.reshape(B, K, L, -1)
        x_gate = self.backbone_gate(x_gate)
        x_gate = self.proj(x_gate[:, :, -1]).squeeze(-1)  # [B, K]
        x_res[:, start_col : start_col + K] = x_gate

        # Main Sec. 3.6: shared branch projections followed by linear fusion.
        x_res = self.down_mix(x_res)
        return x_res.squeeze(-1)
    

class DownGateModel(SequenceModel):
    def __init__(
            self, d_feat, d_model, t_nhead, s_nhead, gate_input_start_index, gate_input_end_index,
            T_dropout_rate, S_dropout_rate, beta, **kwargs,
    ):
        super(DownGateModel, self).__init__(**kwargs)
        self.d_model = d_model
        self.d_feat = d_feat

        self.gate_input_start_index = gate_input_start_index
        self.gate_input_end_index = gate_input_end_index

        self.T_dropout_rate = T_dropout_rate
        self.S_dropout_rate = S_dropout_rate
        self.t_nhead = t_nhead
        self.s_nhead = s_nhead
        self.beta = beta

        self.init_model()

    def init_model(self):
        self.model = DownGate(d_model=self.d_model, in_dim=self.d_feat)
        super(DownGateModel, self).init_model()
