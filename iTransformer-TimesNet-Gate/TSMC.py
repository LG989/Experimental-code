import torch
import torch.nn as nn
import torch.nn.functional as F
import copy
from .iTransformer import Model as iTransformerModel
from .TimesNet import Model as TimesNetModel

class SeriesDecomp(nn.Module):
    """
    移动平均分解：将序列分解为 趋势项(Trend) 和 剩余项(Seasonal/Detail)
    """
    def __init__(self, kernel_size):
        super(SeriesDecomp, self).__init__()
        self.kernel_size = kernel_size
        self.avg = nn.AvgPool1d(kernel_size=kernel_size, stride=1, padding=0)

    def forward(self, x):

        front = x[:, 0:1, :].repeat(1, (self.kernel_size - 1) // 2, 1)
        end = x[:, -1:, :].repeat(1, (self.kernel_size - 1) // 2, 1)
        x_pad = torch.cat([front, x, end], dim=1)
        x_trend = self.avg(x_pad.permute(0, 2, 1)).permute(0, 2, 1)
        x_seasonal = x - x_trend
        return x_seasonal, x_trend


class SeriesConfigFactory:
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
        detail_config.dropout = 0.1
        detail_config.top_k = 5
        detail_config.e_layers = 1
        
        return trend_config, detail_config

class Model(nn.Module):
    def __init__(self, configs):
        super(Model, self).__init__()
        self.task_name = configs.task_name
        self.seq_len = configs.seq_len
        self.pred_len = configs.pred_len
        self.c_out = configs.c_out if hasattr(configs, 'c_out') else configs.enc_in
        self.features = configs.features
        self.decomposition = SeriesDecomp(kernel_size=25)
        trend_conf, detail_conf = SeriesConfigFactory.get_configs(configs)
        self.trend_model = iTransformerModel(trend_conf)
        self.detail_model = TimesNetModel(detail_conf)

    def forward(self, x_enc, x_mark_enc, x_dec, x_mark_dec, mask=None, true=None):
        x_seasonal, x_trend = self.decomposition(x_enc)
        trend_pred = self.trend_model(x_trend, x_mark_enc, x_dec, x_mark_dec, mask)
        detail_pred = self.detail_model(x_seasonal, x_mark_enc, x_dec, x_mark_dec, mask)
        if self.features == 'MS' or self.features == 'S':
             if trend_pred.shape[-1] > self.c_out:
                 trend_pred = trend_pred[:, :, -self.c_out:]
             if detail_pred.shape[-1] > self.c_out:
                 detail_pred = detail_pred[:, :, -self.c_out:]

        final_pred = trend_pred + detail_pred

        if self.training and true is not None:
            if self.features == 'MS' and true.shape[-1] > self.c_out:
                 true = true[:, :, -self.c_out:]
            loss = F.mse_loss(final_pred, true)
            return final_pred, loss
        else:
            return final_pred

    def forecast(self, x_enc, x_mark_enc, x_dec, x_mark_dec, true=None):
        if self.training:
            return self.forward(x_enc, x_mark_enc, x_dec, x_mark_dec, true=true)
        else:
            return self.forward(x_enc, x_mark_enc, x_dec, x_mark_dec)
    
    def imputation(self, x_enc, x_mark_enc, x_dec, x_mark_dec, mask, true=None):
        if self.training:
            return self.forward(x_enc, x_mark_enc, x_dec, x_mark_dec, mask, true=true)
        else:
            return self.forward(x_enc, x_mark_enc, x_dec, x_mark_dec, mask)
    
    def anomaly_detection(self, x_enc, true=None):
        if self.training:
            return self.forward(x_enc, None, None, None, true=true)
        else:
            return self.forward(x_enc, None, None, None)
    
    def classification(self, x_enc, x_mark_enc, true=None):
        if self.training:
            return self.forward(x_enc, x_mark_enc, None, None, true=true)
        else:
            return self.forward(x_enc, x_mark_enc, None, None)