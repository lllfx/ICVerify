import math

import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from layers.lead_estimate import shifted_leader_seq

from easydict import EasyDict
from base_model import SequenceModel


def instance_norm(ts, dim):
    mu = ts.mean(dim, keepdims=True)
    ts = ts - mu
    std = ((ts ** 2).mean(dim, keepdims=True) + 1e-8) ** 0.5
    return ts / std, mu, std


configs = EasyDict({
    "task_name": "long_term_forecast",  # 任务名称
    "channel_independence": 0,
    "decomp_method": "moving_avg",  # 分解方法（移动平均）
    "embed": "timeF",
    "freq": "d",
    "use_norm": 1,
    "moving_avg":5,
    "e_layers": 1,  # 编码器层数
    "d_layers": 1,  # 解码器层数
    "factor": 3,
    "c_out": 158,  # 输出维度
    "d_model": 256,  # 模型维度
    "d_ff": 256,  # 前馈网络维度
    "seq_len": 20,  # 序列长度
    "pred_len": 1,  # 预测长度
    "dropout":0.1,
    "learning_rate": 1e-5,  # 学习率
    "down_sampling_layers": 1,  # 下采样层数
    "down_sampling_method": "avg",  # 下采样方法（平均池化）
    "down_sampling_window": 2,  # 下采样窗口大小
    "activation": "gelu",
    "n_heads": 4,
    "enc_in": 158,
    "distil": False,

    "leader_num": 5,
    "state_num":8,
    "temperature": 1.0,
    "local_rank": -1,
})

class GRU(nn.Module):
    def __init__(self, d_feat=158, d_model=256):
        super().__init__()
        self.in_dim = d_feat
        self.out_dim = 158
        self.dim = d_model
        self.RNN = nn.GRU(self.in_dim, self.dim, batch_first=True, num_layers=2, dropout=0.1)
        self.output = nn.Linear(self.dim, self.out_dim)

    def forward(self, input_sequence):
        '''
            input_sequence:[B, N_DAYS, IN_DIM]
        '''
        self.RNN.flatten_parameters()
        input_sequence = input_sequence[:, :, :self.in_dim]
        hidden, _ = self.RNN(input_sequence)
        out = self.output(hidden)

        return out[:, -configs.pred_len:] #[B,1,158]

class TAttention(nn.Module):
    def __init__(self, d_model=256, nhead=4, dropout=0.1, in_dim=158, out_dim=158):
        super().__init__()
        self.d_model = d_model
        self.nhead = nhead

        self.embedding = nn.Linear(in_dim, d_model)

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
            nn.Dropout(dropout)
        )

        self.proj = nn.Linear(self.d_model, out_dim)


    def forward(self, x):
        x = self.embedding(x)

        x = self.norm1(x)
        # MultiheadAttention 返回 (output, weights)
        attn_out, _ = self.inner_attn(x, x, x)
        x = x + attn_out

        x = self.norm2(x)
        x = x + self.ffn(x)
        x = self.proj(x)
        return x[:, -configs.pred_len:] #[B,1,158]

class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=1000):
        super(PositionalEncoding, self).__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0).transpose(0, 1)
        self.register_buffer("pe", pe)

    def forward(self, x):
        # [T, N, F]
        return x + self.pe[: x.size(0), :]

class Transformer(nn.Module):
    def __init__(self, d_feat=158, d_model=256, nhead=4, num_layers=1, dropout=0.1):
        super(Transformer, self).__init__()
        self.feature_layer = nn.Linear(d_feat, d_model)
        self.pos_encoder = PositionalEncoding(d_model)
        # self.encoder_layer = nn.TransformerEncoderLayer(d_model=d_model, nhead=nhead, dropout=dropout)
        self.transformer_encoder = nn.TransformerEncoder(nn.TransformerEncoderLayer(d_model=d_model, nhead=nhead, dropout=dropout), num_layers=num_layers)
        self.decoder_layer = nn.Linear(d_model, d_feat)
        self.d_feat = d_feat

    def forward(self, src):
        src = src[:,:,:158]
        # src [N, T, F], [512, 60, 6]
        src = self.feature_layer(src)  # [512, 60, 8]

        # src [N, T, F] --> [T, N, F], [60, 512, 8]
        src = src.transpose(1, 0)  # not batch first

        mask = None

        src = self.pos_encoder(src)
        output = self.transformer_encoder(src, mask)  # [60, 512, 8]

        # [T, N, F] --> [N, T*F]
        output = self.decoder_layer(output.transpose(1, 0))  # [512, 20, 1]

        return output[:, -configs.pred_len:]

class LIFT(nn.Module):

    def __init__(self):
        super(LIFT, self).__init__()
        self.backbone = Transformer()
        self.seq_len = configs.seq_len
        self.pred_len = configs.pred_len
        self.channels = configs.enc_in
        self.K = min(configs.leader_num, self.channels)
        self.lead_refiner = LeadRefiner(self.seq_len, self.pred_len, self.channels, self.K,
                                        configs.state_num, temperature=configs.temperature,
                                        distributed=configs.local_rank != -1)

        self.proj = nn.Linear(self.channels, 1)

    def forward(self, x, leader_ids=None, shift=None, r=None, y_hat=None):
        x = x[:,:,:self.channels]
        if y_hat is None:
            y_hat = self.backbone(x)
        else:
            y_hat = y_hat.to(x.device)
        _x = x.permute(0, 2, 1)         # [B, C, L]
        _y_hat = y_hat.permute(0,2,1)   # [B, C, H]
        y_hat_new = self.lead_refiner(_x, _y_hat, leader_ids, shift, r)
        y_hat_new = y_hat_new.permute(0, 2, 1) # [B, H, C]
        y_hat_new = self.proj(y_hat_new) # [B, H, 1]

        return y_hat_new[:, -1, -1]


class LeadRefiner(nn.Module):
    def __init__(self, seq_len, pred_len, C, K, state_num=8, temperature=1.0, distributed=False):
        super().__init__()
        self.seq_len = seq_len
        self.pred_len = pred_len
        self.C = C
        self.K = K
        self.temperature = nn.Parameter(torch.ones(1) * temperature)
        if distributed:
            self.mix_layer = ComplexLinear((self.pred_len // 2 + 1) * 3, self.pred_len // 2 + 1)
        else:
            self.mix_layer = nn.Linear((self.pred_len // 2 + 1) * 3, self.pred_len // 2 + 1, dtype=torch.complex64)
        self.factory = FilterFactory(self.K, self.seq_len, self.C, (self.pred_len // 2 + 1) * (self.K * 2 + 1), state_num)
        self.leaders = None

        """ reduce time cost """
        self.register_buffer('const_indices', torch.arange(seq_len, seq_len + pred_len, dtype=torch.int)
                                          .unsqueeze(0).unsqueeze(0), persistent=False)
        self.register_buffer('const_ones', torch.ones(1, C, 1), persistent=False)

    def forward(self, x, y_hat, leader_ids=None, shift=None, r=None):
        B, C, L = x.shape

        _x, mu, std = instance_norm(x, -1)
        y_hat = (y_hat - mu) / std

        with torch.no_grad():
            seq_shifted, r = shifted_leader_seq(_x, y_hat, self.K, leader_ids, shift, r, const_indices=self.const_indices)
        r = torch.softmax(torch.cat([self.const_ones.expand(B, -1, -1), r.abs()], -1) / self.temperature, -1)
        filters, p = self.factory(x, r[..., 1:])
        filters = filters.view(B, C, -1, seq_shifted.shape[-1] // 2 + 1)
        _y_hat = y_hat
        y_hat_f = torch.fft.rfft(_y_hat)
        seq_shifted_f = torch.fft.rfft(seq_shifted) * filters[:, :, :self.K]
        seq_diff_f = (seq_shifted_f - y_hat_f.unsqueeze(2)) * filters[:, :, self.K:-1]
        y_hat_f = y_hat_f * filters[:, :, -1]
        y_hat = y_hat + torch.fft.irfft(self.mix_layer(torch.cat([seq_shifted_f.sum(2), seq_diff_f.sum(2), y_hat_f], -1)),
                                        n=self.pred_len)
        y_hat = y_hat * std + mu
        return y_hat


class FilterFactory(nn.Module):
    def __init__(self, feat_dim, seq_len, num_channel, out_dim, num_state=1, need_classifier=True):
        super().__init__()
        self.num_state = num_state
        self.need_classifier = need_classifier
        self.feat_dim = feat_dim
        self.seq_len = seq_len
        self.out_dim = out_dim
        if num_state > 1 and need_classifier:
            self.classifier = nn.Linear(seq_len, num_state, bias=False)
            self.basic_state = nn.Parameter(torch.empty(num_channel, num_state))
            self.bias = nn.Parameter(torch.empty(num_state))
            bound = 1 / math.sqrt(seq_len)
            nn.init.uniform_(self.bias, -bound, bound)
            bound = 1 / math.sqrt(num_state)
            nn.init.uniform_(self.basic_state, -bound, bound)

        if self.num_state == 1:
            self.mix_head = nn.Linear(feat_dim, self.out_dim)
        else:
            tmp_linear = nn.Linear(feat_dim, self.out_dim * num_state)
            self.mix_head_w = nn.Parameter(tmp_linear.weight.clone().view(self.out_dim, num_state, feat_dim).permute(1, 2, 0).reshape(num_state, -1))
            self.mix_head_b = nn.Parameter(tmp_linear.bias.clone().view(self.out_dim, num_state).transpose(0, 1))

    def forward(self, lookback_seq, corr_feat, p=None):
        if self.num_state == 1:
            return self.mix_head(corr_feat), None
        B, C = corr_feat.shape[:-1]
        if self.need_classifier:
            p = self.bias + self.basic_state + self.classifier(lookback_seq)
            p = torch.softmax(p, -1).unsqueeze(-2) # [B, C, 1, S]
        weight = (p @ self.mix_head_w).view(B, C, self.feat_dim, self.out_dim)
        bias = (p @ self.mix_head_b).view(B, C, self.out_dim)
        r = (corr_feat.unsqueeze(-2) @ weight).squeeze(-2) + bias
        return r, p


class ComplexLinear(nn.Module):
    def __init__(self, in_features, out_features, bias=True):
        super().__init__()
        weight_complex = torch.empty((out_features, in_features), dtype=torch.complex64)
        nn.init.kaiming_uniform_(weight_complex, a=math.sqrt(5))
        self.weight_real = nn.Parameter(weight_complex.real)
        self.weight_imag = nn.Parameter(weight_complex.imag)
        self.bias = bias
        if bias:
            bias_complex = torch.empty(out_features, dtype=torch.complex64)
            fan_in, _ = nn.init._calculate_fan_in_and_fan_out(weight_complex)
            bound = 1 / math.sqrt(fan_in) if fan_in > 0 else 0
            nn.init.uniform_(bias_complex, -bound, bound)
            self.bias_real = nn.Parameter(bias_complex.real)
            self.bias_imag = nn.Parameter(bias_complex.imag)
        else:
            self.register_parameter('bias_real', None)
            self.register_parameter('bias_imag', None)

    def forward(self, x):
        return F.linear(x, torch.view_as_complex(torch.stack([self.weight_real, self.weight_imag], -1)),
                        torch.view_as_complex(torch.stack([self.bias_real, self.bias_imag], -1)) if self.bias else None)



class LIFTModel(SequenceModel):
    def __init__(
            self, d_feat, d_model, t_nhead, s_nhead, gate_input_start_index, gate_input_end_index,
            T_dropout_rate, S_dropout_rate, beta, **kwargs,
    ):
        super(LIFTModel, self).__init__(**kwargs)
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
        self.model = LIFT()
        super(LIFTModel, self).init_model()