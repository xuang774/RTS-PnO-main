import os
import warnings

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from torch.utils.data import Dataset, DataLoader

#目前到2025年之前到数据来训练 0.15的validation set

def load_forecasting_dataset(configs, split, shuffle, interval_override=None):
    dataset = ForecastingDataset(
        os.path.join(configs.root_path, configs.data_path),
        [configs.seq_len, configs.label_len, configs.pred_len],
        configs.interval if interval_override is None else interval_override,
        split,
        task_type=configs.task_type,
        univariate=configs.univariate,
        date_col=configs.date_col,
        standardize=configs.standardize,
        enc_freq=configs.enc_freq,
    )
    loader = DataLoader(
        dataset,
        batch_size=configs.batch_size,
        shuffle=shuffle,
        num_workers=configs.num_workers
    )
    return loader

#通过这个函数取数据的
def get_forecasting_loader_and_dataset(configs, split, shuffle, interval_override=None):
    dataset = ForecastingDataset(
        os.path.join(configs.root_path, configs.data_path),  #这里是对应的文件地址
        [configs.seq_len, configs.label_len, configs.pred_len],
        configs.interval if interval_override is None else interval_override,
        split,
        task_type=configs.task_type,
        univariate=configs.univariate,
        date_col=configs.date_col,
        standardize=configs.standardize,
        enc_freq=configs.enc_freq,
        feature_len = configs.feature_len
    )
    print('检查hello',dataset.data.shape)
    loader = DataLoader(
        dataset,
        batch_size=configs.batch_size,
        shuffle=shuffle,
        num_workers=configs.num_workers
    )
    return loader, dataset

class ForecastingDataset(Dataset):

    def __init__(self, data_path, data_size, interval, split, task_type,
                 univariate=None, date_col='date', standardize=False, enc_freq=None,feature_len = None):
        assert len(data_size) == 3 #data_size是三个len组成的元素
        assert split in {'train', 'val', 'test'}
        assert task_type in {'U', 'M'}
        assert isinstance(enc_freq, str) or enc_freq is None

        self.data_path = data_path
        self.seq_len, self.label_len, self.pred_len = data_size
        #seq_len是拿多少天的数据去预测
        self.interval = interval 
        self.split = split #引用的时候是['train','val','test']三选一

        self.task_type = task_type  #决定了是单变量还是多变量
        self.univariate = univariate

        self.date_col = date_col  #config文件中修改 date列的名字
        self.standardize = standardize
        self.enc_freq = enc_freq
        self.feature_len = feature_len
        self._load_data()

    def _load_data(self):
        df_raw = pd.read_csv(self.data_path)
        #print(df_raw.columns[:5])
        #print('df_raw的形状',df_raw.shape)
        assert self.date_col in df_raw.columns
        assert (self.task_type == 'M' and self.univariate is None) or \
               (self.task_type == 'U' and self.univariate in df_raw.columns)  #如果是单边量预测的话要在yaml中的univariate变量名
        #多变量的话需要把config里面的参数换成none

        if 'ETTh' in self.data_path:
            num_train = 12 * 30 * 24
            num_val = 4 * 30 * 24
            num_test = 4 * 30 * 24
        elif 'ETTm' in self.data_path:
            num_train = 12 * 30 * 24 * 4
            num_val = 4 * 30 * 24 * 4
            num_test = 4 * 30 * 24 * 4
        else:
            # 之前的最佳 0.8 + 0.1的组合
            num_train = int(len(df_raw) * 0.9)
            num_val = int(len(df_raw) * 0.08)
            num_test = len(df_raw) - num_train - num_val

        train_end = num_train
        val_end = train_end + num_val
        test_end = val_end + num_test
        start, end = {
            'train': (0, train_end),
            'val': (train_end - self.seq_len, val_end), 
            'test': (val_end - self.seq_len, test_end)
        }[self.split]
        #这里的start和end是数字的索引（train val test）
        if self.task_type == 'M':
            #原来版本:df_data = df_raw.drop(self.date_col, axis=1) 
            df_data = df_raw.drop([self.date_col], axis=1)
        elif self.task_type == 'U':
            df_data = df_raw[[self.univariate]]
        
        #df_data是提取好特征的数组
        if self.standardize: #config中默认是true
            self.scaler = StandardScaler() #z_score
            
            train_data = df_data[:num_train]
            #train_data_filted = train_data[~train_data.isna()]
            
            
            #self.scaler.fit(train_data_filted.values) #num_train是训练时间的分割
            #data1 = self.scaler.transform(df_data.values) 
            #data = data1.replace(np.nan,0)
            
            
            
            
            mean = train_data.mean(axis = 0, skipna=True)  # 忽略 NaN
            std = train_data.std(axis = 0,skipna=True)
            

            data_scaled = (df_data - mean) / std
            data = data_scaled.values
            
            
            
            #print(data.shape)
            
            '''roll_mean = df_data.rolling(window = 100).mean().shift(1)
            roll_std = df_data.rolling(window = 100).std().shift(1)
            df_data_sta = (df_data - roll_mean)/roll_std
            
            
            
            data =  df_data_sta.copy().values'''   # 目标是得到标准化之后的所有的数据
            
        else:
            data = df_data.values

        df_stamp = df_raw[[self.date_col]].astype(str).apply(pd.to_datetime) #单独把日期给提出来

        df_stamp['year'] = df_stamp[self.date_col].apply(lambda row: row.year)
        df_stamp['month'] = df_stamp[self.date_col].apply(lambda row: row.month)
        df_stamp['day'] = df_stamp[self.date_col].apply(lambda row: row.day)
        df_stamp['weekday'] = df_stamp[self.date_col].apply(lambda row: row.weekday())
        df_stamp['hour'] = df_stamp[self.date_col].apply(lambda row: row.hour)
        df_stamp['minute'] = df_stamp[self.date_col].apply(lambda row: row.minute)

        stamp = df_stamp.drop([self.date_col], axis=1).values
        #包含年月日时间的数组 

        #data是全部的标准化后数据
        
        
        self.data = data[start:end] #这里决定数据集切分
        '''if self.split == 'train':
            train_copy = self.data.copy()
            q_low  = np.quantile(train_copy, 0.005, axis=0)   # shape: (n_features,)
            q_high = np.quantile(train_copy, 0.995, axis=0)   # shape: (n_features,)

            # 按列逐元素裁剪（广播）
            self.data = np.clip(train_copy, q_low, q_high)
            
            #self.data = train_copy.clip(train_copy.quantile(0.005),train_copy.quantile(0.995),axis = 1)
            print('train: ',self.data)'''
        
        self.stamp = stamp[start:end]
        self.num_vars = self.data.shape[1]

    def __len__(self): #现在的data是训练集取过之后的
        return (len(self.data)-self.seq_len-self.pred_len)//self.interval + 1

    def __getitem__(self, index):
        #参数：label_len是控制decoder的，pred_len是控制往前预测多少个点的，interval_len是控制每次往前滑动多少个
        if index < 0 or index >= len(self):
            raise IndexError('negative index or index out of range')

        x_start = index * self.interval
        x_end = x_start + self.seq_len
        x_data = self.data[x_start:x_end].astype(np.float32)

        # `y_data` contains the last `self.label_len` tokens of `x_data` as start tokens
        # This feature is only used by encoder-decoder models
        # The actual prediction sequence should be sliced from `y_data` by [-self.pred_len:]
        
        #在之前做label的时候shift不需要做好
        y_start = x_end - self.label_len #decoder的输入需要训练数据的后几个点
        
        y_end = y_start + self.label_len + self.pred_len
        y_data = self.data[y_start:y_end:].astype(np.float32)
        
        x_stamp = self.stamp[x_start:x_end].astype(np.float32)
        y_stamp = self.stamp[y_start:y_end].astype(np.float32)
        
        return x_data, x_stamp, y_data, y_stamp

    def inverse_transform(self, data):
        if not self.standardize:
            warnings.warn('Dataset not standardized, returning as is')
            return data

        return self.scaler.inverse_transform(data)
    