import torch
import torch.nn as nn
import torch.nn.functional as F
import copy
from .iTransformer import Model as iTransformerModel
from .TimesNet import Model as TimesNetModel

# ================================================================
# 1. 序列分解模块 (核心组件)
# ================================================================
class SeriesDecomp(nn.Module):
    """
    移动平均分解：将序列分解为 趋势项(Trend) 和 剩余项(Seasonal/Detail)
    """
    def __init__(self, kernel_size):
        super(SeriesDecomp, self).__init__()
        self.kernel_size = kernel_size
        # 填充以保持序列长度不变
        self.avg = nn.AvgPool1d(kernel_size=kernel_size, stride=1, padding=0)

    def forward(self, x):
        """
        x: [Batch, Seq_Len, Channel]
        return: x_trend, x_seasonal
        """
        # 这里的 padding 逻辑是为了让移动平均后的长度和原始长度一致
        front = x[:, 0:1, :].repeat(1, (self.kernel_size - 1) // 2, 1)
        end = x[:, -1:, :].repeat(1, (self.kernel_size - 1) // 2, 1)
        x_pad = torch.cat([front, x, end], dim=1)
        
        # 计算趋势 (Trend)
        x_trend = self.avg(x_pad.permute(0, 2, 1)).permute(0, 2, 1)
        
        # 计算剩余细节 (Seasonal)
        x_seasonal = x - x_trend
        return x_seasonal, x_trend

# ================================================================
# 2. 串联架构工厂 (保持参数差异化)
# ================================================================
class SeriesConfigFactory:
    @staticmethod
    def get_configs(base_args):
        # iTransformer (负责趋势): 大参数，深层
        trend_config = copy.deepcopy(base_args)
        trend_config.d_model = 512
        trend_config.d_ff = 256
        trend_config.dropout = 0.1
        trend_config.n_heads = 8
        trend_config.e_layers = 2       
        
        # TimesNet (负责细节): 专注于高频，参数稍小防过拟合
        detail_config = copy.deepcopy(base_args)
        detail_config.d_model = 64
        detail_config.d_ff = 128
        detail_config.dropout = 0.2
        detail_config.top_k = 5
        detail_config.e_layers = 1
        
        return trend_config, detail_config

# ================================================================
# 3. 串联主模型 (Model)
# ================================================================
class Model(nn.Module):
    def __init__(self, configs):
        super(Model, self).__init__()
        self.task_name = configs.task_name
        self.seq_len = configs.seq_len
        self.pred_len = configs.pred_len
        self.c_out = configs.c_out if hasattr(configs, 'c_out') else configs.enc_in
        self.features = configs.features
        
        # 1. 序列分解器 (窗口大小通常取 25，适合捕捉月度/日度趋势)
        self.decomposition = SeriesDecomp(kernel_size=25)
        
        # 2. 获取两套配置
        trend_conf, detail_conf = SeriesConfigFactory.get_configs(configs)
        
        # 3. 初始化子模型
        # iTransformer 只看趋势
        self.trend_model = iTransformerModel(trend_conf)
        # TimesNet 只看细节
        self.detail_model = TimesNetModel(detail_conf)

    def forward(self, x_enc, x_mark_enc, x_dec, x_mark_dec, mask=None, true=None):
        # ==========================================
        # Step 1: 输入端强制分解 (Input Decomposition)
        # ==========================================
        # x_enc: [Batch, Seq_Len, Channel]
        # x_seasonal: 去掉趋势后的高频波动 (给 TimesNet)
        # x_trend: 平滑的移动平均线 (给 iTransformer)
        x_seasonal, x_trend = self.decomposition(x_enc)
        
        # ==========================================
        # Step 2: 分别预测 (Separate Prediction)
        # ==========================================
        
        # A. 趋势预测 (Trend Prediction) -> iTransformer
        # 注意：这里我们把分解后的 x_trend 传给 iTransformer
        trend_pred = self.trend_model(x_trend, x_mark_enc, x_dec, x_mark_dec, mask)
        
        # B. 细节预测 (Detail Prediction) -> TimesNet
        # 注意：这里把分解后的 x_seasonal 传给 TimesNet
        detail_pred = self.detail_model(x_seasonal, x_mark_enc, x_dec, x_mark_dec, mask)
        
        # ==========================================
        # Step 3: 输出对齐与重构 (Alignment & Reconstruction)
        # ==========================================
        # 强制截取最后一列 (针对 MS 任务)
        if self.features == 'MS' or self.features == 'S':
             if trend_pred.shape[-1] > self.c_out:
                 trend_pred = trend_pred[:, :, -self.c_out:]
             if detail_pred.shape[-1] > self.c_out:
                 detail_pred = detail_pred[:, :, -self.c_out:]
        
        # C. 最终结果 = 趋势预测 + 细节预测
        final_pred = trend_pred + detail_pred
        
        # ==========================================
        # Step 4: 返回结果 (串联结构不需要复杂的 Aux Loss)
        # ==========================================
        # 因为输入已经物理隔离了，它们天然就在干不同的活，不需要 loss 来约束
        if self.training and true is not None:
             # 确保 True Label 维度正确
            if self.features == 'MS' and true.shape[-1] > self.c_out:
                 true = true[:, :, -self.c_out:]
            
            # 直接计算总 MSE 即可
            loss = F.mse_loss(final_pred, true)
            return final_pred, loss
        else:
            return final_pred

    # 保持接口兼容性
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