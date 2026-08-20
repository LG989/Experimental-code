import torch
import torch.nn as nn
import torch.nn.functional as F
import copy
from .iTransformer import Model as iTransformerModel
from .TimesNet import Model as TimesNetModel

class HybridConfigFactory:
    @staticmethod
    def get_configs(base_args):
        trend_config = copy.deepcopy(base_args)
        trend_config.d_model = 512
        trend_config.d_ff = 256
        trend_config.dropout = 0.1
        trend_config.n_heads = 8
        trend_config.e_layers = 2       

        detail_config = copy.deepcopy(base_args)
        detail_config.d_model = 64
        detail_config.d_ff = 128
        detail_config.dropout = 0.2
        detail_config.top_k = 5
        detail_config.e_layers = 1
        
        return trend_config, detail_config

class DynamicWeightAttention(nn.Module):
    def __init__(self, feature_dim):
        super(DynamicWeightAttention, self).__init__()

        self.attention = nn.Sequential(
            nn.Linear(2 * feature_dim, 64),
            nn.ReLU(),
            nn.Linear(64, 2),
            nn.Softmax(dim=-1)
        )
        
    def forward(self, feat1, feat2):

        combined = torch.cat([feat1, feat2], dim=-1)
        return self.attention(combined)

class Model(nn.Module):
    def __init__(self, configs):
        super(Model, self).__init__()
        self.task_name = configs.task_name
        self.seq_len = configs.seq_len
        self.pred_len = configs.pred_len
        self.c_out = configs.c_out if hasattr(configs, 'c_out') else configs.enc_in
        self.features = configs.features

        trend_conf, detail_conf = HybridConfigFactory.get_configs(configs)
        self.itransformer = iTransformerModel(trend_conf)
        self.timesnet = TimesNetModel(detail_conf)

        self.dynamic_attention = DynamicWeightAttention(self.c_out)

        self.aux_loss_weight = 0.07

    def forward(self, x_enc, x_mark_enc, x_dec, x_mark_dec, mask=None, true=None):

        itrans_out = self.itransformer(x_enc, x_mark_enc, x_dec, x_mark_dec, mask)
        times_out = self.timesnet(x_enc, x_mark_enc, x_dec, x_mark_dec, mask)

        if self.features == 'MS' or self.features == 'S':
             if itrans_out.shape[-1] > self.c_out:
                 itrans_out = itrans_out[:, :, -self.c_out:]
             if times_out.shape[-1] > self.c_out:
                 times_out = times_out[:, :, -self.c_out:]

        weights = self.dynamic_attention(itrans_out, times_out)

        output = weights[..., 0:1] * itrans_out + weights[..., 1:2] * times_out

        if self.training and true is not None:
            if self.features == 'MS' and true.shape[-1] > self.c_out:
                 true = true[:, :, -self.c_out:]

            main_loss = F.mse_loss(output, true)

            if self.aux_loss_weight > 0:
                error1 = (itrans_out - true).flatten()
                error2 = (times_out - true).flatten()
                e1_mean = error1 - error1.mean()
                e2_mean = error2 - error2.mean()
                corr = (e1_mean * e2_mean).sum() / (torch.sqrt((e1_mean**2).sum()) * torch.sqrt((e2_mean**2).sum()) + 1e-8)
                complement_loss = torch.sigmoid(corr)
                
                weight_var = torch.var(weights, dim=-1).mean()
                diversity_loss = 1 - torch.sigmoid(weight_var * 5)
                
                total_loss = main_loss + self.aux_loss_weight * (complement_loss + diversity_loss)
                return output, total_loss
            else:
                return output, main_loss
        else:
            return output