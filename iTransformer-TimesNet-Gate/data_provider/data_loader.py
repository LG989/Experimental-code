import os
import pandas as pd
import torch
from torch.utils.data import Dataset
from sklearn.preprocessing import StandardScaler
from utils.timefeatures import time_features
import warnings

class Dataset_Custom(Dataset):
    def __init__(self, root_path, flag='train', size=None,
                 features='S', data_path='ETTh1.csv',
                 target='OT', scale=True, timeenc=0, freq='h', seasonal_patterns=None):
        if size == None:
            self.seq_len = 24 * 4 * 4
            self.label_len = 24 * 4
            self.pred_len = 24 * 4
        else:
            self.seq_len = size[0]
            self.label_len = size[1]
            self.pred_len = size[2]

        assert flag in ['train', 'test', 'val']
        type_map = {'train': 0, 'val': 1, 'test': 2}
        self.set_type = type_map[flag]

        self.features = features
        self.target = target
        self.scale = scale
        self.timeenc = timeenc
        self.freq = freq

        self.root_path = root_path
        self.data_path = data_path
        self.__read_data__()

    def __read_data__(self):
        self.scaler = StandardScaler()
        df_raw = pd.read_csv(os.path.join(self.root_path, self.data_path))

        # Dynamic target handling
        target_list = self.target.split(',') if isinstance(self.target, str) else [self.target]
        
        # Validate targets exist
        if not set(target_list).issubset(df_raw.columns):
            raise ValueError(f"Targets {target_list} not found in dataset columns.")

        # Reorder columns: [Time] + [Features] + [Targets]
        all_cols = list(df_raw.columns)
        time_col = all_cols[0]
        feature_cols = [c for c in all_cols if c not in target_list and c != time_col]
        
        df_raw = df_raw[[time_col] + feature_cols + target_list]
        
        if self.features == 'M' or self.features == 'MS':
            df_data = df_raw[feature_cols + target_list]
        elif self.features == 'S':
            df_data = df_raw[[target_list[0]]]

        num_train = int(len(df_raw) * 0.6)
        num_test = int(len(df_raw) * 0.2)
        num_vali = len(df_raw) - num_train - num_test
        
        border1s = [0, num_train - self.seq_len, len(df_raw) - num_test - self.seq_len]
        border2s = [num_train, num_train + num_vali, len(df_raw)]
        border1 = border1s[self.set_type]
        border2 = border2s[self.set_type]

        if self.scale:
            train_data = df_data[border1s[0]:border2s[0]]
            self.scaler.fit(train_data.values)
            data = self.scaler.transform(df_data.values)
        else:
            data = df_data.values

        df_stamp = df_raw[[time_col]][border1:border2]
        df_stamp[time_col] = pd.to_datetime(df_stamp[time_col])
        
        if self.timeenc == 0:
            df_stamp['month'] = df_stamp[time_col].apply(lambda row: row.month, 1)
            df_stamp['day'] = df_stamp[time_col].apply(lambda row: row.day, 1)
            df_stamp['weekday'] = df_stamp[time_col].apply(lambda row: row.weekday(), 1)
            df_stamp['hour'] = df_stamp[time_col].apply(lambda row: row.hour, 1)
            data_stamp = df_stamp.drop([time_col], axis=1).values
        elif self.timeenc == 1:
            data_stamp = time_features(pd.to_datetime(df_stamp[time_col].values), freq=self.freq)
            data_stamp = data_stamp.transpose(1, 0)

        self.data_x = data[border1:border2]
        self.data_y = data[border1:border2]
        self.data_stamp = data_stamp

    def __getitem__(self, index):
        s_begin = index
        s_end = s_begin + self.seq_len
        r_begin = s_end - self.label_len
        r_end = r_begin + self.label_len + self.pred_len

        seq_x = self.data_x[s_begin:s_end]
        seq_y = self.data_y[r_begin:r_end]
        seq_x_mark = self.data_stamp[s_begin:s_end]
        seq_y_mark = self.data_stamp[r_begin:r_end]

        return seq_x, seq_y, seq_x_mark, seq_y_mark

    def __len__(self):
        return len(self.data_x) - self.seq_len - self.pred_len + 1

    def inverse_transform(self, data):
        return self.scaler.inverse_transform(data)


class Dataset_Pred(Dataset):
    def __init__(self, root_path, flag='pred', size=None,
                 features='S', data_path='ETTh1.csv',
                 target='OT', scale=True, inverse=False, timeenc=0, freq='15min', seasonal_patterns=None, cols=None):
        if size == None:
            self.seq_len = 24 * 4 * 4
            self.label_len = 24 * 4
            self.pred_len = 24 * 4
        else:
            self.seq_len = size[0]
            self.label_len = size[1]
            self.pred_len = size[2]
        
        assert flag in ['pred']

        self.features = features
        self.target = target
        self.scale = scale
        self.inverse = inverse
        self.timeenc = timeenc
        self.freq = freq
        self.cols = cols
        self.root_path = root_path
        self.data_path = data_path
        self.__read_data__()

    def __read_data__(self):
        self.scaler = StandardScaler()
        df_raw = pd.read_csv(os.path.join(self.root_path, self.data_path))
        
        target_list = self.target.split(',') if isinstance(self.target, str) else [self.target]
        all_cols = list(df_raw.columns)
        time_col = all_cols[0]
        feature_cols = [c for c in all_cols if c not in target_list and c != time_col]

        if self.cols:
            cols = [c for c in self.cols if c not in target_list]
        else:
            cols = feature_cols
            
        # Reorder to ensure targets are at the end
        df_raw = df_raw[[time_col] + cols + target_list]
        
        border1 = len(df_raw) - self.seq_len
        border2 = len(df_raw)

        if self.features == 'M' or self.features == 'MS':
            df_data = df_raw[cols + target_list]
        elif self.features == 'S':
            df_data = df_raw[[target_list[0]]]
            
        if self.scale:
            self.scaler.fit(df_data.values)
            data = self.scaler.transform(df_data.values)
        else:
            data = df_data.values

        tmp_stamp = df_raw[[time_col]][border1:border2]
        tmp_stamp[time_col] = pd.to_datetime(tmp_stamp[time_col])
        pred_dates = pd.date_range(tmp_stamp[time_col].values[-1], periods=self.pred_len + 1, freq=self.freq)

        df_stamp = pd.DataFrame(columns=[time_col])
        df_stamp[time_col] = list(tmp_stamp[time_col].values) + list(pred_dates[1:])
        
        if self.timeenc == 0:
            df_stamp['month'] = df_stamp[time_col].apply(lambda row: row.month, 1)
            df_stamp['day'] = df_stamp[time_col].apply(lambda row: row.day, 1)
            df_stamp['weekday'] = df_stamp[time_col].apply(lambda row: row.weekday(), 1)
            df_stamp['hour'] = df_stamp[time_col].apply(lambda row: row.hour, 1)
            df_stamp['minute'] = df_stamp[time_col].apply(lambda row: row.minute, 1)
            df_stamp['minute'] = df_stamp.minute.map(lambda x: x // 15)
            data_stamp = df_stamp.drop([time_col], axis=1).values
        elif self.timeenc == 1:
            data_stamp = time_features(pd.to_datetime(df_stamp[time_col].values), freq=self.freq)
            data_stamp = data_stamp.transpose(1, 0)

        self.data_x = data[border1:border2]
        self.data_y = df_data.values[border1:border2] if self.inverse else data[border1:border2]
        self.data_stamp = data_stamp

    def __getitem__(self, index):
        s_begin = index
        s_end = s_begin + self.seq_len
        r_begin = s_end - self.label_len
        r_end = r_begin + self.label_len + self.pred_len

        seq_x = self.data_x[s_begin:s_end]
        seq_y = self.data_y[r_begin:r_begin + self.label_len]
        seq_x_mark = self.data_stamp[s_begin:s_end]
        seq_y_mark = self.data_stamp[r_begin:r_end]

        return seq_x, seq_y, seq_x_mark, seq_y_mark

    def __len__(self):
        return len(self.data_x) - self.seq_len + 1

    def inverse_transform(self, data):
        return self.scaler.inverse_transform(data)