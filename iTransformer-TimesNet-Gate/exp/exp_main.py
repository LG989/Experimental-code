import os
import time
import warnings
import inspect
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from torch import optim
from tqdm import tqdm
from .exp_basic import Exp_Basic
from data_provider.data_factory import data_provider
from models import (LSTM, GRU, RNN, Transformer, DLinear, TimesNet, iTransformer,
                    LiNo, MFRS, Informer, TSMixer,VMD_LSTM,VMD_TCN)
from utils.tools import EarlyStopping, adjust_learning_rate, visual, test_params_flop
from utils.metrics import metric

warnings.filterwarnings('ignore')


class Exp_Main(Exp_Basic):
    def __init__(self, args):
        super(Exp_Main, self).__init__(args)
        self.Linear_model_dict = {"LSTM": LSTM, "GRU": GRU, "RNN": RNN}
        self.target_count = len(args.target.split(','))
        print(f"Target Count detected: {self.target_count}")

    def _build_model(self):
        model_dict = {
            'LSTM': LSTM, 'GRU': GRU, 'RNN': RNN,
            'Transformer': Transformer, 'DLinear': DLinear, 'TimesNet': TimesNet,
            'iTransformer': iTransformer, 'MFRS': MFRS, 'Informer': Informer,'VMD_LSTM': VMD_LSTM,'VMD_TCN': VMD_TCN, 'TSMixer': TSMixer,
        }

        if self.args.model not in model_dict:
            try:
                import importlib
                module = importlib.import_module(f'models.{self.args.model}')
                Model = module.Model
            except ImportError:
                raise ValueError(f"Model {self.args.model} not found in models/ directory")
        else:
            Model = model_dict[self.args.model].Model

        model = Model(self.args).float()

        if self.args.use_multi_gpu and self.args.use_gpu:
            model = nn.DataParallel(model, device_ids=self.args.device_ids)
        return model

    def _get_data(self, flag):
        data_set, data_loader = data_provider(self.args, flag)
        return data_set, data_loader

    def _select_optimizer(self):
        return optim.Adam(self.model.parameters(), lr=self.args.learning_rate)

    def _select_criterion(self):
        return nn.MSELoss()

    def _unwrap_model(self):
        return self.model.module if isinstance(self.model, nn.DataParallel) else self.model

    def _supports_true_arg(self):
        """
        自动检查当前模型的 forward 是否支持 true 参数
        """
        core_model = self._unwrap_model()
        try:
            sig = inspect.signature(core_model.forward)
            return 'true' in sig.parameters
        except Exception:
            return False

    def _forward_model(self, batch_x, batch_x_mark, dec_inp, batch_y_mark, true_slice=None):
        """
        统一前向调用：
        - LSTM/GRU/RNN: self.model(batch_x)
        - 其他模型: 自动判断是否支持 true 参数
        """
        if self.args.model in self.Linear_model_dict:
            return self.model(batch_x)

        if true_slice is not None and self._supports_true_arg():
            return self.model(batch_x, batch_x_mark, dec_inp, batch_y_mark, true=true_slice)

        return self.model(batch_x, batch_x_mark, dec_inp, batch_y_mark)

    def _parse_model_output(self, ret):
        """
        统一解析模型输出：
        1. 普通模型: outputs
        2. attention模型: (outputs, attns)
        3. 自定义并联/融合模型: (outputs, internal_loss)

        返回:
            outputs, internal_loss
        其中 internal_loss 若不存在则为 None
        """
        if not isinstance(ret, tuple):
            return ret, None

        # tuple 至少第一个一定视为 outputs
        outputs = ret[0]
        internal_loss = None

        # 如果第二个元素是标量 tensor，则认为是内部 loss
        if len(ret) >= 2 and torch.is_tensor(ret[1]) and ret[1].ndim == 0:
            internal_loss = ret[1]

        return outputs, internal_loss

    def _get_target_slice(self, tensor_3d):
        """
        tensor_3d: [B, T, C]
        返回最后 pred_len 步、目标列部分
        """
        if self.args.features == 'MS':
            f_dim = -1
        else:
            f_dim = -self.target_count
        return tensor_3d[:, -self.args.pred_len:, f_dim:]

    def train(self, setting):
        train_data, train_loader = self._get_data(flag='train')
        vali_data, vali_loader = self._get_data(flag='val')
        test_data, test_loader = self._get_data(flag='test')

        path = os.path.join(self.args.checkpoints, setting)
        if not os.path.exists(path):
            os.makedirs(path)

        train_steps = len(train_loader)
        early_stopping = EarlyStopping(patience=self.args.patience, verbose=True)
        model_optim = self._select_optimizer()
        criterion = self._select_criterion()
        gate_history = []

        if self.args.use_amp:
            scaler = torch.cuda.amp.GradScaler()

        for epoch in range(self.args.train_epochs):
            train_loss = []
            self.model.train()

            with tqdm(total=train_steps, desc=f"Epoch {epoch + 1}/{self.args.train_epochs}", unit='batch') as pbar:
                for i, (batch_x, batch_y, batch_x_mark, batch_y_mark) in enumerate(train_loader):
                    model_optim.zero_grad()

                    batch_x = batch_x.float().to(self.device)
                    batch_y = batch_y.float().to(self.device)
                    batch_x_mark = batch_x_mark.float().to(self.device)
                    batch_y_mark = batch_y_mark.float().to(self.device)

                    dec_inp = torch.zeros_like(batch_y[:, -self.args.pred_len:, :]).float()
                    dec_inp = torch.cat([batch_y[:, :self.args.label_len, :], dec_inp], dim=1).float().to(self.device)

                    true_slice = batch_y[:, -self.args.pred_len:, :]

                    if self.args.use_amp:
                        with torch.cuda.amp.autocast():
                            ret = self._forward_model(
                                batch_x, batch_x_mark, dec_inp, batch_y_mark, true_slice=true_slice
                            )
                            outputs, model_internal_loss = self._parse_model_output(ret)

                            if model_internal_loss is not None:
                                loss = model_internal_loss
                            else:
                                outputs = self._get_target_slice(outputs)
                                batch_y_slice = self._get_target_slice(batch_y)
                                loss = criterion(outputs, batch_y_slice)
                    else:
                        ret = self._forward_model(
                            batch_x, batch_x_mark, dec_inp, batch_y_mark, true_slice=true_slice
                        )
                        outputs, model_internal_loss = self._parse_model_output(ret)

                        if model_internal_loss is not None:
                            loss = model_internal_loss
                        else:
                            outputs = self._get_target_slice(outputs)
                            batch_y_slice = self._get_target_slice(batch_y)
                            loss = criterion(outputs, batch_y_slice)

                    train_loss.append(loss.item())

                    if self.args.use_amp:
                        scaler.scale(loss).backward()
                        scaler.step(model_optim)
                        scaler.update()
                    else:
                        loss.backward()
                        model_optim.step()

                    pbar.set_postfix({'loss': loss.item()})
                    pbar.update(1)

            train_loss = np.average(train_loss)
            vali_loss = self.vali(vali_data, vali_loader, criterion)
            test_loss = self.vali(test_data, test_loader, criterion)

            # ============================================================
            # Record the training trajectory of the learnable gate alpha
            # ============================================================
            core_model = self._unwrap_model()
            if hasattr(core_model, 'res_gate'):
                alpha_value = float(core_model.res_gate.detach().cpu().item())

                gate_history.append({
                    'Epoch': epoch + 1,
                    'Alpha': alpha_value,
                    'Train_Loss': float(train_loss),
                    'Val_Loss': float(vali_loss),
                    'Test_Loss': float(test_loss)
                })

                print(f"Learned gate alpha = {alpha_value:.8f}")

                # Save after every epoch so that the trajectory is retained
                # even if early stopping is triggered.
                gate_df = pd.DataFrame(gate_history)
                gate_df.to_csv(
                    os.path.join(path, 'gate_training_history.csv'),
                    index=False
                )

            print(
                f"Epoch: {epoch + 1}, Steps: {train_steps} | "
                f"Train Loss: {train_loss:.7f} Vali Loss: {vali_loss:.7f} Test Loss: {test_loss:.7f}"
            )

            early_stopping(vali_loss, self.model, path)
            if early_stopping.early_stop:
                print("Early stopping")
                break

            adjust_learning_rate(model_optim, epoch + 1, self.args)

        best_model_path = os.path.join(path, 'checkpoint.pth')
        self.model.load_state_dict(torch.load(best_model_path, map_location=self.device))

        # ============================================================
        # Save the alpha value of the validation-best checkpoint
        # and draw the epoch-wise gate trajectory
        # ============================================================
        core_model = self._unwrap_model()

        if hasattr(core_model, 'res_gate'):
            best_alpha = float(core_model.res_gate.detach().cpu().item())

            print("=" * 60)
            print(f"Best-checkpoint gate alpha = {best_alpha:.8f}")
            print("=" * 60)

            with open(
                os.path.join(path, 'best_gate_alpha.txt'),
                'w',
                encoding='utf-8'
            ) as f:
                f.write(f"{best_alpha:.10f}\n")

        if len(gate_history) > 0:
            gate_df = pd.DataFrame(gate_history)
            gate_csv_path = os.path.join(path, 'gate_training_history.csv')
            gate_df.to_csv(gate_csv_path, index=False)

            # The checkpoint is selected according to validation loss.
            best_idx = gate_df['Val_Loss'].idxmin()
            best_epoch = int(gate_df.loc[best_idx, 'Epoch'])
            best_epoch_alpha = float(gate_df.loc[best_idx, 'Alpha'])

            print(
                f"Best validation epoch = {best_epoch}, "
                f"trajectory alpha = {best_epoch_alpha:.8f}"
            )

            # Draw alpha training trajectory
            plt.figure(figsize=(7, 5))
            plt.plot(
                gate_df['Epoch'],
                gate_df['Alpha'],
                marker='o',
                markersize=4,
                linewidth=1.8,
                label=r'Learned gate $\alpha$'
            )
            plt.axhline(0.0, linestyle='--', linewidth=1.0)
            plt.scatter(
                [best_epoch],
                [best_epoch_alpha],
                s=55,
                zorder=3,
                label='Best validation checkpoint'
            )

            plt.xlabel('Epoch', fontsize=14, fontname='Times New Roman')
            plt.ylabel(r'Learned gate $\alpha$', fontsize=14, fontname='Times New Roman')
            plt.xticks(fontsize=12, fontname='Times New Roman')
            plt.yticks(fontsize=12, fontname='Times New Roman')
            plt.legend(frameon=False, fontsize=11)
            plt.tight_layout()

            gate_fig_path = os.path.join(path, 'gate_training_trajectory.png')
            plt.savefig(gate_fig_path, dpi=600, bbox_inches='tight')
            plt.close()

            print(f"Gate history saved to: {gate_csv_path}")
            print(f"Gate trajectory figure saved to: {gate_fig_path}")

        return self.model

    def vali(self, vali_data, vali_loader, criterion):
        total_loss = []
        self.model.eval()

        with torch.no_grad():
            for i, (batch_x, batch_y, batch_x_mark, batch_y_mark) in enumerate(vali_loader):
                batch_x = batch_x.float().to(self.device)
                batch_y = batch_y.float().to(self.device)
                batch_x_mark = batch_x_mark.float().to(self.device)
                batch_y_mark = batch_y_mark.float().to(self.device)

                dec_inp = torch.zeros_like(batch_y[:, -self.args.pred_len:, :]).float()
                dec_inp = torch.cat([batch_y[:, :self.args.label_len, :], dec_inp], dim=1).float().to(self.device)

                ret = self._forward_model(
                    batch_x, batch_x_mark, dec_inp, batch_y_mark, true_slice=None
                )
                outputs, _ = self._parse_model_output(ret)

                outputs = self._get_target_slice(outputs)
                batch_y_slice = self._get_target_slice(batch_y)

                pred = outputs.detach().cpu()
                true = batch_y_slice.detach().cpu()
                loss = criterion(pred, true)
                total_loss.append(loss.item())

        total_loss = np.average(total_loss)
        self.model.train()
        return total_loss

    def test(self, setting, test=0):
        test_data, test_loader = self._get_data(flag='test')

        if test:
            print('loading model')
            self.model.load_state_dict(torch.load(os.path.join('./checkpoints/' + setting, 'checkpoint.pth')))

        target_names = self.args.target.split(',')
        n_targets = len(target_names)

        preds, trues, inputx = [], [], []

        # Residual-gate diagnostics (available for models that expose them)
        diag_main, diag_res, diag_corr, diag_final = [], [], [], []
        diag_alpha = None
        folder_path = './test_results/' + setting + '/'
        if not os.path.exists(folder_path):
            os.makedirs(folder_path)

        self.model.eval()
        with torch.no_grad():
            for i, (batch_x, batch_y, batch_x_mark, batch_y_mark) in enumerate(test_loader):
                batch_x = batch_x.float().to(self.device)
                batch_y = batch_y.float().to(self.device)
                batch_x_mark = batch_x_mark.float().to(self.device)
                batch_y_mark = batch_y_mark.float().to(self.device)

                dec_inp = torch.zeros_like(batch_y[:, -self.args.pred_len:, :]).float()
                dec_inp = torch.cat([batch_y[:, :self.args.label_len, :], dec_inp], dim=1).float().to(self.device)

                ret = self._forward_model(
                    batch_x, batch_x_mark, dec_inp, batch_y_mark, true_slice=None
                )
                outputs, _ = self._parse_model_output(ret)

                outputs = self._get_target_slice(outputs)
                batch_y_slice = self._get_target_slice(batch_y).to(self.device)

                # ========================================================
                # Collect main / residual / gated correction diagnostics
                # ========================================================
                core_model = self._unwrap_model()
                if (
                    hasattr(core_model, '_diag_main_out')
                    and hasattr(core_model, '_diag_res_out')
                    and hasattr(core_model, '_diag_gated_correction')
                ):
                    d_main = self._get_target_slice(core_model._diag_main_out)
                    d_res = self._get_target_slice(core_model._diag_res_out)
                    d_corr = self._get_target_slice(core_model._diag_gated_correction)

                    diag_main.append(d_main.detach().cpu().numpy())
                    diag_res.append(d_res.detach().cpu().numpy())
                    diag_corr.append(d_corr.detach().cpu().numpy())

                    if hasattr(core_model, '_diag_final_out'):
                        d_final = self._get_target_slice(core_model._diag_final_out)
                    else:
                        d_final = d_main + d_corr
                    diag_final.append(d_final.detach().cpu().numpy())

                    if hasattr(core_model, '_diag_alpha'):
                        diag_alpha = float(core_model._diag_alpha)

                outputs = outputs.detach().cpu().numpy()
                batch_y_slice = batch_y_slice.detach().cpu().numpy()

                preds.append(outputs)
                trues.append(batch_y_slice)
                inputx.append(batch_x.detach().cpu().numpy())

        if self.args.test_flop:
            test_params_flop((batch_x.shape[1], batch_x.shape[2]))
            exit()

        preds = np.array(preds).reshape(-1, preds[0].shape[-2], preds[0].shape[-1])
        trues = np.array(trues).reshape(-1, trues[0].shape[-2], trues[0].shape[-1])

        result_path = './results/' + setting + '/'
        if not os.path.exists(result_path):
            os.makedirs(result_path)

        # ============================================================
        # Export residual-gate diagnostics
        # ============================================================
        if len(diag_main) > 0:
            diag_main_arr = np.array(diag_main).reshape(
                -1, diag_main[0].shape[-2], diag_main[0].shape[-1]
            )
            diag_res_arr = np.array(diag_res).reshape(
                -1, diag_res[0].shape[-2], diag_res[0].shape[-1]
            )
            diag_corr_arr = np.array(diag_corr).reshape(
                -1, diag_corr[0].shape[-2], diag_corr[0].shape[-1]
            )
            diag_final_arr = np.array(diag_final).reshape(
                -1, diag_final[0].shape[-2], diag_final[0].shape[-1]
            )

            # Long-format file: one row per sample / horizon / target
            rows = []
            n_samples, n_steps, n_diag_targets = diag_corr_arr.shape

            for s in range(n_samples):
                for h in range(n_steps):
                    for t in range(n_diag_targets):
                        target_name = (
                            target_names[t]
                            if t < len(target_names)
                            else f"Target_{t}"
                        )
                        rows.append({
                            'Sample': s + 1,
                            'Step': h + 1,
                            'Target': target_name,
                            'Alpha': diag_alpha,
                            'Main_Output': float(diag_main_arr[s, h, t]),
                            'Residual_Output': float(diag_res_arr[s, h, t]),
                            'Gated_Correction': float(diag_corr_arr[s, h, t]),
                            'Abs_Gated_Correction': float(abs(diag_corr_arr[s, h, t])),
                            'Final_Output': float(diag_final_arr[s, h, t]),
                            'True': float(trues[s, h, t])
                        })

            diag_df = pd.DataFrame(rows)
            diag_csv = os.path.join(result_path, 'residual_gate_diagnostics.csv')
            diag_df.to_csv(diag_csv, index=False)

            # Stepwise summary
            summary_rows = []
            for h in range(n_steps):
                for t in range(n_diag_targets):
                    target_name = (
                        target_names[t]
                        if t < len(target_names)
                        else f"Target_{t}"
                    )

                    res_h = diag_res_arr[:, h, t]
                    corr_h = diag_corr_arr[:, h, t]

                    summary_rows.append({
                        'Step': h + 1,
                        'Target': target_name,
                        'Alpha': diag_alpha,
                        'Mean_Residual_Output': float(np.mean(res_h)),
                        'Mean_Abs_Residual_Output': float(np.mean(np.abs(res_h))),
                        'Mean_Gated_Correction': float(np.mean(corr_h)),
                        'Mean_Abs_Gated_Correction': float(np.mean(np.abs(corr_h))),
                        'RMSE_Gated_Correction': float(np.sqrt(np.mean(corr_h ** 2))),
                        'Max_Abs_Gated_Correction': float(np.max(np.abs(corr_h)))
                    })

            summary_df = pd.DataFrame(summary_rows)
            summary_csv = os.path.join(
                result_path, 'residual_gate_stepwise_summary.csv'
            )
            summary_df.to_csv(summary_csv, index=False)

            print("=" * 70)
            print(f"Residual gate alpha: {diag_alpha}")
            print(f"Residual diagnostics saved to: {diag_csv}")
            print(f"Stepwise correction summary saved to: {summary_csv}")
            print("=" * 70)

        mae, mse, rmse, mape, mspe, rse, corr, nd, nrmse = metric(preds, trues)
        print(f'Overall Metrics (Targets Only) - nd:{nd}, nrmse:{nrmse}, mse:{mse}, mae:{mae}, rse:{rse}, mape:{mape}')

        actual_cols = preds.shape[-1]
        for i in range(min(n_targets, actual_cols)):
            t_pred = preds[:, :, i:i+1]
            t_true = trues[:, :, i:i+1]
            t_mae, t_mse, t_rmse, _, _, _, _, _, _ = metric(t_pred, t_true)
            name = target_names[i] if i < len(target_names) else f"Target_{i}"
            print(f'Target {name} - mse:{t_mse:.4f}, mae:{t_mae:.4f}, rmse:{t_rmse:.4f}')

        with open("result.txt", 'a') as f:
            f.write(setting + "  \n")
            f.write(f'Overall - nd:{nd}, nrmse:{nrmse}, mse:{mse}, mae:{mae}, rse:{rse}, mape:{mape}\n\n')

        return mse