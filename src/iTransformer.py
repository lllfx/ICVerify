import torch
import torch.nn as nn
import torch.nn.functional as F
from layers.Transformer_EncDec import Encoder, EncoderLayer
from layers.SelfAttention_Family import FullAttention, AttentionLayer
from layers.Embed import DataEmbedding_inverted
import numpy as np
from easydict import EasyDict
from base_model import SequenceModel

configs = EasyDict({
    "task_name": "long_term_forecast",  # 任务名称
    "channel_independence": 0,
    "decomp_method": "moving_avg",  # 分解方法（移动平均）
    "embed": "timeF",
    "freq": "d",
    "use_norm": 1,
    "moving_avg":5,
    "e_layers": 2,  # 编码器层数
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

})


class iTransformer(nn.Module):
    """
    Paper link: https://arxiv.org/abs/2310.06625
    """

    def __init__(self, enc_in=158):
        super(iTransformer, self).__init__()
        self.task_name = configs.task_name
        self.seq_len = configs.seq_len
        self.pred_len = configs.pred_len
        # Embedding
        self.enc_embedding = DataEmbedding_inverted(configs.seq_len, configs.d_model, configs.embed, configs.freq,
                                                    configs.dropout)
        # Encoder
        self.encoder = Encoder(
            [
                EncoderLayer(
                    AttentionLayer(
                        FullAttention(False, configs.factor, attention_dropout=configs.dropout,
                                      output_attention=False), configs.d_model, configs.n_heads),
                    configs.d_model,
                    configs.d_ff,
                    dropout=configs.dropout,
                    activation=configs.activation
                ) for l in range(configs.e_layers)
            ],
            norm_layer=torch.nn.LayerNorm(configs.d_model)
        )
        # Decoder
        if self.task_name == 'long_term_forecast' or self.task_name == 'short_term_forecast':
            self.projection = nn.Linear(configs.d_model, configs.pred_len, bias=True)

        self.proj = nn.Sequential(
                nn.Linear(enc_in, configs.d_model),
                nn.GELU(),
                nn.Linear(configs.d_model, 1)
            )

    def forecast(self, x_enc):
        # Normalization from Non-stationary Transformer
        means = x_enc.mean(1, keepdim=True).detach()
        x_enc = x_enc - means
        stdev = torch.sqrt(torch.var(x_enc, dim=1, keepdim=True, unbiased=False) + 1e-5)
        x_enc /= stdev

        _, _, N = x_enc.shape

        # Embedding
        enc_out = self.enc_embedding(x_enc, x_mark=None)
        enc_out, attns = self.encoder(enc_out, attn_mask=None)

        dec_out = self.projection(enc_out).permute(0, 2, 1)[:, :, :N]
        # De-Normalization from Non-stationary Transformer
        dec_out = dec_out * (stdev[:, 0, :].unsqueeze(1).repeat(1, self.pred_len, 1))
        dec_out = dec_out + (means[:, 0, :].unsqueeze(1).repeat(1, self.pred_len, 1))
        dec_out = self.proj(dec_out)
        return dec_out


    def forward(self, x_enc):
        x_enc = x_enc[:, :, :158]
        if self.task_name == 'long_term_forecast' or self.task_name == 'short_term_forecast':
            dec_out = self.forecast(x_enc)
            return dec_out.squeeze(-1).squeeze(-1)
        return None

class iTransformerModel(SequenceModel):
    def __init__(
            self, d_feat, d_model, t_nhead, s_nhead, gate_input_start_index, gate_input_end_index,
            T_dropout_rate, S_dropout_rate, beta, **kwargs,
    ):
        super(iTransformerModel, self).__init__(**kwargs)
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
        self.model = iTransformer()
        super(iTransformerModel, self).init_model()