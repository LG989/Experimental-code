import torch
import torch.nn as nn
import torch.nn.functional as F
import copy
from .iTransformer import Model as iTransformerModel
from .TimesNet import Model as TimesNetModel

class ResidualConfigFactory:
    @staticmethod
    def get_configs(base_args):
        # 1. 主力模型 (iTransformer)
        main_config = copy.deepcopy(base_args)
        main_config.d_model = 512
        main_config.d_ff = 256
        main_config.dropout = 0.05  # 降低 Dropout，让主模型更稳
        main_config.n_heads = 8
        main_config.e_layers = 2       
        
        # 2. 残差模型 (TimesNet)
        res_config = copy.deepcopy(base_args)
        res_config.d_model = 64     # 恢复到 64，给它一点能力
        res_config.d_ff = 128
        res_config.dropout = 0.1
        res_config.top_k = 5
        res_config.e_layers = 1
        
        return main_config, res_config

class Model(nn.Module):
    def __init__(self, configs):
        super(Model, self).__init__()
        self.task_name = configs.task_name
        self.seq_len = configs.seq_len
        self.pred_len = configs.pred_len
        self.c_out = configs.c_out if hasattr(configs, 'c_out') else configs.enc_in
        self.features = configs.features
        
        main_conf, res_conf = ResidualConfigFactory.get_configs(configs)
        
        # 初始化子模型
        self.main_model = iTransformerModel(main_conf)
        self.res_model = TimesNetModel(res_conf)
        
        # ============================================================
        # 🚀 关键改进：可学习的门控系数 (初始化为 0)
        # ============================================================
        # 这里的 0.0 初始化非常关键！
        # 它保证了训练刚开始时，模型表现 = iTransformer (不会崩盘)
        self.res_gate = nn.Parameter(torch.zeros(1)) 

    def forward(self, x_enc, x_mark_enc, x_dec, x_mark_dec, mask=None, true=None):
        # 1. 主模型推理
        main_out = self.main_model(x_enc, x_mark_enc, x_dec, x_mark_dec, mask)
        
        # 2. 残差模型推理
        res_out = self.res_model(x_enc, x_mark_enc, x_dec, x_mark_dec, mask)
        
        # 维度对齐
        if self.features == 'MS' or self.features == 'S':
             if main_out.shape[-1] > self.c_out:
                 main_out = main_out[:, :, -self.c_out:]
             if res_out.shape[-1] > self.c_out:
                 res_out = res_out[:, :, -self.c_out:]
        
        # ============================================================
        # 🚀 门控融合
        # ============================================================
        # Final = Main + (0 -> weight) * Res
        final_out = main_out + self.res_gate * res_out
        
        # ============================================================
        # 训练 Loss 设计 (温和策略)
        # ============================================================
        if self.training and true is not None:
            if self.features == 'MS' and true.shape[-1] > self.c_out:
                 true = true[:, :, -self.c_out:]

            # 1. 最终 Loss (Final vs True)
            loss_final = F.mse_loss(final_out, true)
            
            # 2. 辅助 Loss (Main vs True)
            # 依然保留这个，为了稳住主模型
            # 我们不detach了，允许梯度回传，因为有 gate 保护，不会炸
            loss_main = F.mse_loss(main_out, true)
            
            # 权重：主次分明
            # 0.05 的辅助权重足矣，主要看最终结果
            total_loss = loss_final + 0.05 * loss_main
            
            return final_out, total_loss
        else:
            return final_out

    # 兼容接口
    def forecast(self, x_enc, x_mark_enc, x_dec, x_mark_dec, true=None):
        if self.training:
            return self.forward(x_enc, x_mark_enc, x_dec, x_mark_dec, true=true)
        else:
            return self.forward(x_enc, x_mark_enc, x_dec, x_mark_dec)