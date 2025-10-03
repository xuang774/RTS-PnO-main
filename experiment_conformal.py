import os
import json
import time

import numpy as np
import torch
import torch.nn as nn
import logging

from .data_provider import get_forecasting_loader_and_dataset
from torch.utils.data import Dataset, DataLoader
import matplotlib.pyplot as plt
import models
from common.experiment import Experiment, EarlyStopping
def _grad_global_norm(parameters, norm_type=2.0):
    """计算所有参数梯度的全局范数；若无梯度返回 None。"""
    grads = [p.grad.detach() for p in parameters if (p.grad is not None)]
    if not grads:
        return None
    # 先算每个张量的范数，再做二范数聚合（和 clip_grad_norm_ 的实现一致）
    device = grads[0].device
    norms = torch.stack([g.norm(norm_type).to(device) for g in grads])
    return norms.norm(norm_type).item()

'''for epoch in range(self.configs.train_epochs):
            self.model.train()

            train_loss = []
            epoch_start = time.time()
            
            
            for batch in self.train_loader:
                
                optimizer.zero_grad()
                
                batch_pred, batch_true = self._forward_step(batch)
                
                #[batch, pred_len , nfeatures]
                # 
                #count_non_zero = torch.count_nonzero(batch_true)  # 返回不为0的元素数量
                #print('不为0的数量',count_non_zero.item())
                #
                #batch_pred[batch_true == 0.0] = 0.0
                
                #loss = torch.sum((batch_pred - batch_true)**2) /count_non_zero
                loss = criterion(batch_pred, batch_true)

                loss.backward()
                optimizer.step()
                global_step += 1

                lr = optimizer.param_groups[0]['lr']
                self.writer.add_scalar('B.LR', lr, global_step)

                scheduler.step()

                train_loss.append(loss.item())'''
#新加的dataset 用于从单个处理features
class UnivariateFeatureDataset(Dataset):
    def __init__(self, base_dataset, feature_idx,q_low = None,q_upper = None):
        #self.train_data = train_dataset
        self.feature_data = base_dataset.data[:, feature_idx]  # (total_len,)
        self.stamp = base_dataset.stamp
        self.seq_len = base_dataset.seq_len
        self.label_len = base_dataset.label_len
        self.pred_len = base_dataset.pred_len
        self.interval = base_dataset.interval
        self.split = base_dataset.split
        
        self.q_low = q_low
        self.q_upper = q_upper
        
        # 去掉前面的 NaN
        valid_mask = ~np.isnan(self.feature_data)
        first_valid_idx = np.argmax(valid_mask)  # 第一个有效值的位置

        self.feature_data = self.feature_data[first_valid_idx:]
        self.stamp = self.stamp[first_valid_idx:]
        self.nansum = 0
        if np.any(np.isnan(self.feature_data)):
            self.nansum = self.nansum+1
            print("feature_data 中存在 NaN")
        else:
            print("feature_data 没有 NaN")
            
        if self.split == 'train':
            
            train_copy = self.feature_data.copy()
            q_low  = np.quantile(train_copy, 0.05, axis=0)   # shape: (n_features,)
            q_high = np.quantile(train_copy, 0.95, axis=0)   # shape: (n_features,)

            # 按列逐元素裁剪（广播）
            self.feature_data = np.clip(train_copy, q_low, q_high)
            self.q_low = q_low
            self.q_upper = q_high
            

            
        else:
            eval_data = self.feature_data.copy()
            #if self.q_low is not None:
            self.feature_data = np.clip(eval_data,self.q_low,self.q_upper)
            
        
        
    def __len__(self):
        return (len(self.feature_data) - self.seq_len - self.pred_len) // self.interval + 1

    def __getitem__(self, index):
        x_start = index * self.interval
        x_end = x_start + self.seq_len

        y_start = x_end - self.label_len
        y_end = y_start + self.label_len + self.pred_len

        x_data = self.feature_data[x_start:x_end].astype(np.float32).reshape(-1, 1)  # (seq_len, 1)
        y_data = self.feature_data[y_start:y_end].astype(np.float32).reshape(-1, 1)

        x_stamp = self.stamp[x_start:x_end].astype(np.float32)
        y_stamp = self.stamp[y_start:y_end].astype(np.float32)

        return x_data, x_stamp, y_data, y_stamp


class ConformalExperiment(Experiment):

    def __init__(self, configs):
        super().__init__(configs)
        self._build_dataloaders()
        self._build_model()
        self.alpha = configs.error_rate
        self.horizon= configs.pred_len
        self.cluster_id = configs.cluster_id

    def _build_model(self):
        self.model = getattr(models, self.configs.model)(self.configs)

        if self.configs.use_multi_gpu:
            self.model = nn.DataParallel(self.model, device_ids=self.configs.gpus)
        
        self.model.to(self.device)

    def _build_dataloaders(self):
        self.train_loader, self.train_set = get_forecasting_loader_and_dataset(self.configs, split='train', shuffle=True)  #这里决定取数据的详细过程
        self.val_loader, self.val_set = get_forecasting_loader_and_dataset(self.configs, split='val', shuffle=False)
        self.test_loader, self.test_set = get_forecasting_loader_and_dataset(self.configs, split='test', shuffle=False)

    def _build_criterion(self):
        if self.configs.criterion == 'MSE':
            criterion = nn.MSELoss()
        if self.configs.criterion == 'MAE':
            criterion = torch.nn.SmoothL1Loss(beta=1.0)  # MAE
        return criterion

    def train(self):
        logging.basicConfig(
        filename="training_log.txt",  # 日志文件名
        level=logging.INFO,          # 记录 INFO 级别以上的信息
        format="%(asctime)s - %(message)s",  # 时间 + 信息
        )
        #在这里build loader
        criterion = self._build_criterion()
        optimizer, scheduler = self._build_optimizer()
        early_stopping = EarlyStopping(self.configs.patience)

        global_step = 0
        
        #提取dataset
        base_dataset = self.train_loader.dataset
        n_features = base_dataset.num_vars #在config中定义的
        
        epoch_loss = []
        
        epoch_val_loss = []
        print('子数据集形状:',base_dataset.data.shape)
        for epoch in range(self.configs.train_epochs):
            print(f"\n=== Epoch {epoch+1}/{self.configs.train_epochs} ===")
            self.model.train()
            train_loss = []
            epoch_start = time.time()

            for f_idx in range(n_features):
                epoch_loss_id = []
                # 构造单变量子数据集
                uni_dataset = UnivariateFeatureDataset(base_dataset, f_idx)

                
                if len(uni_dataset) <= 0:
                    print(f"Feature {f_idx} skipped (not enough valid data)")
                    continue

                uni_loader = DataLoader(uni_dataset, batch_size=self.configs.batch_size, shuffle=True)
                
                for batch in uni_loader:
                    optimizer.zero_grad()
                    batch = [tensor.to(self.device) for tensor in batch]
                    
                    x_data, x_stamp, y_data, y_stamp = batch
                    
                    
                    y_true = y_data[:, -self.configs.pred_len:, :]  # 只取预测部分

                    batch_pred = self.model(x_data)
                    loss = criterion(batch_pred, y_true)        
                    #print(batch_pred.shape)
                    loss.backward()
                    pre_gn = _grad_global_norm(self.model.parameters(), norm_type=2.0)
                    self.writer.add_scalar('E.Gradient/a.Train', pre_gn, global_step)
                    torch.nn.utils.clip_grad_norm_(
                    self.model.parameters(), max_norm=1
                    )
                    post_gn = _grad_global_norm(self.model.parameters(), norm_type=2.0)
                    self.writer.add_scalar('E.Gradient/b.Train', post_gn, global_step)
                    
                    optimizer.step()
                    #scheduler.step()
                    global_step += 1
                    #self.writer.add_scalar(f'Feature_{f_idx}/Loss', loss.item(), global_step)
                    
                    epoch_loss_id.append(loss.item())
                    train_loss.append(loss.item())
                
                epoch_loss_id = np.average(epoch_loss_id)
                self.writer.add_scalar(f'Feature_{f_idx}/Loss', epoch_loss_id, epoch)
                

            train_loss = np.average(train_loss)
            epoch_loss.append(train_loss)
            
            #这里要显示整个set上的loss mse
            print('开始evaluate')
            val_loss, val_metrics = self.evaluate(self.val_loader, self.train_loader,criterion) #evaluate用于测试集和验证集
            #scheduler.step(val_loss)
            test_loss, test_metrics = self.evaluate(self.test_loader, self.train_loader,criterion)

            val_mse, val_mae = val_metrics['MSE'], val_metrics['MAE']
            test_mse, test_mae = test_metrics['MSE'], test_metrics['MAE']
            
            epoch_val_loss.append(val_mse)


            print(f'Epoch {epoch + 1} | Time cost {time.time() - epoch_start:.2f}s')
            print(f'{"Train loss":<10} {train_loss:.4f} | {"Val loss":<8} {val_loss:.4f} | Test loss {test_loss:.4f}')
            print(f'{"Val MSE":<10} {val_mse:.4f} | {"Val MAE":<8} {val_mae:.4f} |')
            print(f'{"Test MSE":<10} {test_mse:.4f} | {"Test MAE":<8} {test_mae:.4f} |')

            early_stopping(val_loss)
            if early_stopping.save_model:
                self._save_checkpoint()
            if early_stopping.early_stop:
                print("Early stopping")
                break

            if self.configs.lr_scheduler == 'reduce_on_plateau':
                scheduler.step(val_loss)
            elif self.configs.lr_scheduler != 'one_cycle':
                scheduler.step()

            self.writer.add_scalar('A.Loss/a.Train', train_loss, global_step)
            self.writer.add_scalar('A.Loss/b.Val', val_loss, global_step)
            self.writer.add_scalar('A.Loss/c.Test', test_loss, global_step)

            self.writer.add_scalar('C.MSE/a.Val', val_metrics['MSE'], global_step)
            self.writer.add_scalar('C.MSE/b.Test', test_metrics['MSE'], global_step)
            self.writer.add_scalar('D.MAE/a.Val', val_metrics['MAE'], global_step)
            self.writer.add_scalar('D.MAE/b.Test', test_metrics['MAE'], global_step)
        
        plt.plot(epoch_loss)
        plt.savefig('train_loss_plot.png')
        plt.close()  # 关闭图形，释放内存
        
        plt.plot(val_mse)
        plt.savefig('val_mse_plot.png')
        plt.close()
        self._load_best_checkpoint()
        return self.model #训练完之后会自动把self里的model换成最佳的model
    
    @torch.no_grad()
    def evaluate(self, eval_loader, train_loader, criterion=None, load_best=False, save_result=False):
        if load_best:
            self._load_best_checkpoint()

        self.model.eval()
        
        base_dataset =  eval_loader.dataset
        n_features = base_dataset.num_vars
        
        train_set = train_loader.dataset

        
        eval_loss = []
        
        all_preds, all_trues = [], []
        
        for f_idx in range(n_features):
            #print(f"\n>>> Evaluating feature {f_idx+1}/{n_features}")

            # 构造单变量子数据集
            train_dataset = UnivariateFeatureDataset(train_set, f_idx)
            
            q_low = train_dataset.q_low
            q_upper = train_dataset.q_upper
            
            
            uni_dataset = UnivariateFeatureDataset(base_dataset, f_idx,q_low=q_low,q_upper = q_upper)
            if len(uni_dataset) <= 0:
                print(f"Feature {f_idx} skipped (not enough valid data)")
                continue

            uni_loader = DataLoader(
                uni_dataset,
                batch_size=self.configs.batch_size,
                shuffle=False,
                num_workers=self.configs.num_workers
            )

            for batch in uni_loader:
                batch_pred, batch_true = self._forward_step(batch)
                
                #print('验证集上batch_pred的shape',batch_pred.shape)
                
                if criterion is not None:
                    loss = criterion(batch_pred, batch_true)
                    #print('验证集上的loss:', loss)
                    eval_loss.append(loss.item())

                all_preds.append(batch_pred.cpu().numpy())
                all_trues.append(batch_true.cpu().numpy())

        
        pred = np.concatenate(all_preds) #
        true = np.concatenate(all_trues) #
        
        eval_mse = np.mean((pred - true) ** 2).item()
        eval_mae = np.mean(np.abs(pred - true)).item()
        
        eval_loss = np.mean(eval_loss)

        '''eval_loss, pred, true = [], [], []
        for batch in eval_loader:
            batch_pred, batch_true = self._forward_step(batch)
            if criterion is not None:
                loss = criterion(batch_pred, batch_true)
                eval_loss.append(loss.item())

            pred.append(batch_pred.cpu().numpy())
            true.append(batch_true.cpu().numpy())

        if criterion is not None:
            eval_loss = np.mean(eval_loss)
        else:
            eval_loss = None'''        

        eval_metrics = {'MSE': eval_mse, 'MAE': eval_mae}

        if save_result:
            self._save_results(eval_metrics)
        return eval_loss, eval_metrics
   
   
   #实际中如果需要加币种 model不需要重新训练但是需要单独run一次calibration函数，把scores增加上去
    @torch.no_grad()
    def calibrate(self, calib_loader, calib_set, train_loader,load_best=False, save_result=True):        
        if load_best:
            self._load_best_checkpoint()
        print('开始calibrate: ')
        self.model.eval()
        train_set = train_loader.dataset
        
        
        base_dataset = calib_set # 原始的validation set
        n_features = base_dataset.num_vars
        
        final_scores = []
        final_corrected_scores = []
        
        for f_idx in range(n_features):
            
            
            train_dataset = UnivariateFeatureDataset(train_set, f_idx)
            
            q_upper = train_dataset.q_low
            q_low = train_dataset.q_upper
            
            uni_dataset = UnivariateFeatureDataset(base_dataset, f_idx,q_low=q_low,q_upper=q_upper)

            n_calibration = len(uni_dataset)
            uni_loader = DataLoader(
                uni_dataset,
                batch_size=self.configs.batch_size,
                shuffle=False,
                num_workers=self.configs.num_workers
            )
            
            
        
            calibration_scores = [] 
            
            # 把test loader的合集一个一个过，一个symbol一个symbol地产生calibration_scores[pred_lens, 1]
            
            for batch in uni_loader:
                batch_pred, batch_true = self._forward_step(batch)
                #size(batch,pred_len,nfeatures)
                score = self.nonconformity(batch_pred, batch_true) #即L1 loss, 逐元素绝对值之差
                
                calibration_scores.append(score)

            # 所有batch的和, horizon, n_samples]
            self.calibration_scores = torch.vstack(calibration_scores).transpose(0, 2)
            #[ features, pred_len , output_size]
            
            #计算分位数
            q = min((n_calibration + 1.0) * (1 - self.alpha) / n_calibration, 1) #q是第多少位的quantile
            
            corrected_q = min((n_calibration + 1.0) * (1 - self.alpha / self.horizon) / n_calibration, 1) #原始论文里的做法

            #  [ features, pred_len , 所有batch的和]
            
            scores = self.get_critical_scores(calibration_scores=self.calibration_scores, q=q)
            final_scores.append(scores)
            #print('单feature calibration的shape',scores.shape)
            corrected_score = self.get_critical_scores(
                calibration_scores=self.calibration_scores, q=corrected_q)
            final_corrected_scores.append(corrected_score) 
        
        # #输出:[pred_len,features = 1] 每个features对应一个uncentainty向量 
        
        #拼接所有features的score
        self.critical_calibration_scores = torch.cat(final_scores,dim = 1)
        self.corrected_critical_calibration_scores = torch.cat(final_corrected_scores,dim = 1)
        
        
        if save_result:
            self._save_calib_scores(self.critical_calibration_scores.cpu().detach(), f"{self.cluster_id}_score.pt")
            self._save_calib_scores(self.corrected_critical_calibration_scores.cpu().detach(), f"{self.cluster_id}_score_corrected.pt")

        return self.critical_calibration_scores, self.corrected_critical_calibration_scores

    # [features, pred_len , output_size]
    def get_critical_scores(self, calibration_scores, q):
        return torch.tensor(
            [
                [
                    torch.quantile(position_calibration_scores, q=q) #对每一行取quantile
                    for position_calibration_scores in feature_calibration_scores
                ]
                for feature_calibration_scores in calibration_scores
            ]
        ).T 
        
        

    def nonconformity(self, pred, true):
        return torch.nn.functional.l1_loss(pred, true, reduction="none")

    def _forward_step(self, batch):
        batch = [tensor.to(self.device) for tensor in batch]
        batch_x, batch_x_stamp, batch_y, batch_y_stamp = batch
        # batch, seq_len,features 
        
        #根据config中参数当选择 encoder和decoder模型的时候要调整label_len的长度（DLinear是0）
        #batch_y中会含有前label_len的长度的x数据
        
        batch_x_dec = batch_y.clone()
        batch_x_dec[:, -self.configs.pred_len:, :] = 0
        #假设模型是Dlinear
        #输入的x_size是（batch,seq_len,features）
        batch_pred = self.model(batch_x, batch_x_stamp, batch_x_dec, batch_y_stamp)
        
        #print('batch_pred的形状',batch_pred.shape)
        # encoder+decoder的的输入x需要 样本+给解码器的
        
        batch_pred = batch_pred[:, -self.configs.pred_len:, :]
        batch_true = batch_y[:, -self.configs.pred_len:, :]
        return batch_pred, batch_true
    
    def _save_results(self, metrics):
        res_path = os.path.join(self.exp_dir, f'{self.cluster_id}_result.json')
        with open(res_path, 'w') as fout:
            json.dump(metrics, fout, indent=4)

    def _save_calib_scores(self, score, name):
        score_path = os.path.join(self.exp_dir, name)
        torch.save(score, score_path)