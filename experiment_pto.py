import os, sys
import json
import time

import numpy as np
import pyepo
import pyepo.metric
import torch
import torch.nn as nn
import torch.optim as optim

from .data_provider import get_allocating_loader_and_dataset
# sys.path.append(os.path.realpath('.'))
import models
from models.Allocate import AllocateModel
from common.experiment import Experiment

# testset的定义   self.scaler = StandardScaler()
            #self.scaler.fit(df_data[:num_train].values)
           # data = self.scaler.transform(df_data.values)
# scaler =  experiment.test_set.scaler
class PtOExperiment(Experiment): #虽然都有evaluation函数但是互相不影响
    def __init__(self, configs):
        super().__init__(configs)
        self.prev_exp_dir = os.path.join('output', configs.prev_exp_id)
        self._build_forecast_model() # Maybe we should load the pretrained model in the first step
        self._load_constraint()
        self._build_allocate_model()
        self._build_dataloaders()
    
    def _build_dataloaders(self):
        self.test_loader, self.test_set = get_allocating_loader_and_dataset(self.configs, self.allocate_model, split='test', shuffle=False)
        #self.test_loader_2, self.test_set_2 = get_allocating_loader_and_dataset(self.configs, self.allocate_model, split='test', shuffle=False)
        #
    def _build_forecast_model(self):
        self.forecast_model = getattr(models, self.configs.model)(self.configs)
        
        if self.configs.use_multi_gpu:
            self.forecast_model = nn.DataParallel(self.forecast_model, device_ids=self.configs.gpus)

        self.forecast_model.to(self.device)

        self.model = self.forecast_model # 让两个模型指向同一块内存
        if self.configs.load_prev_weights:
            self.load_checkpoint(model_path=os.path.join(self.prev_exp_dir, 'model.pt'))
            
            
        #这里把之前的模型加入进去了
    
    def _build_allocate_model(self):
        self.allocate_model = AllocateModel(self.pretrained_constraint, self.configs.uncertainty_quantile)
    # 在定义dataset的时候把AllocateModel传进去了
    def _load_constraint(self):
        #constraint_path = os.path.join(self.prev_exp_dir, 'score.pt')
        constraint_path0 = os.path.join(self.prev_exp_dir, 'cluster0_score.pt') #scores是之前的uncertrain matrix
        constraint_path1 = os.path.join(self.prev_exp_dir1, 'cluster1_score.pt')
        constraint_path2 = os.path.join(self.prev_exp_dir2, 'cluster2_score.pt')
        
        self.pretrained_constraint0 = torch.transpose(torch.load(constraint_path0), 0, 1)
        self.pretrained_constraint1 = torch.transpose(torch.load(constraint_path1),0,1)
        self.pretrained_constraint2 = torch.transpose(torch.load(constraint_path2),0,1)
        
        self.pretrained_constraint = torch.vstack([self.pretrained_constraint0,self.pretrained_constraint1,self.pretrained_constraint2])
        # transpose之后[symbols,pred_len]
    
    @torch.no_grad()
    def evaluate_forecast(self, eval_loader, criterion=None, load_best=False):
        if load_best:
            self._load_best_checkpoint()
        
        self.forecast_model.eval()

        eval_loss, pred, true = [], [], []
        for batch in eval_loader:
            batch = [tensor.to(self.device) for tensor in batch]
            batch_x, batch_y, action, optimal_value = batch
            batch_y_pred = self.forecast_model(batch_x)
            if criterion is not None:
                loss = criterion(batch_y_pred, batch_y)
                eval_loss.append(loss.item())
            
            pred.append(batch_y_pred.cpu().numpy())
            true.append(batch_y.cpu().numpy())
        
        if criterion is not None:
            eval_loss = np.mean(eval_loss)
        else:
            eval_loss = None

        pred = np.concatenate(pred)
        true = np.concatenate(true)

        eval_mse = np.mean((pred -  true) ** 2).item()
        eval_mae = np.mean(np.abs(pred - true)).item()
        eval_metrics = {'MSE': eval_mse, 'MAE': eval_mae}
        
        return eval_loss, eval_metrics
    
    #这个函数需要对拼好的ypred用
    def _cal_regret(self, allocate_model, y_pred, y):
        #y: batch, pred_len, 
        #y_pred = 
        
        
        # 这里y_pred的形状 
        
        allocate_model2 = AllocateModel(self.pretrained_constraint, self.configs.uncertainty_quantile,y_pred)
        allocate_model2.setObj(y_pred) #[pred_len, nfeature]
        sol, _ = allocate_model2.solve()
        

        allocate_model3 = AllocateModel(self.pretrained_constraint, self.configs.uncertainty_quantile,y)
        allocate_model3.setObj(y) #[pred_len, nfeature]
        
        sol_opt, _ = allocate_model3.solve()


        y = y.flatten()
        
        #[time, symbol] y[time,symbol]
        sol_cost = np.dot(sol, y)
        
        optimal_cost = np.dot(sol_opt,y)
        if allocate_model2.modelSense == pyepo.EPO.MINIMIZE:
            loss = sol_cost - optimal_cost
        if allocate_model2.modelSense == pyepo.EPO.MAXIMIZE:
            loss = optimal_cost - sol_cost
        return loss,sol_cost
    
    @torch.no_grad()
    def evaluate_regret(self, eval_loader, scaler=None):
        self.forecast_model.eval()
        total_regret = 0
        abs_regrets = []
        total_rel_regret = 0
        rel_regrets = []
        optsum = 0
        trial = 0

        # 
        for batch in eval_loader:
            batch = [tensor.to(self.device) for tensor in batch]
            batch_x, batch_y, optimal_action, optimal_value = batch
            batch_x = batch_x
            #print('batchx的形状',optimal_action.shape)
            
            #print('batch_y',batch_y.shape)
            '''optimal_value = torch.sum(optimal_action * batch_y.reshape(batch_y.shape[0],-1),axis = 1)
            
            print('检验最佳值',optimal_value.shape)'''
            
            
            #batch_y = batch_y.reshape(batch_y.shape[0],self.test_set.pred_len,self.test_set.num_vars)
            
            # 如果是单个symbol的话
            #batch_x, batch_y = batch_x.unsqueeze(2), batch_y.unsqueeze(2)
            #
            
            # size now : batch,seq_len,nfeatures
            #x,y,sol,cost
            # Predict
            with torch.no_grad():
                batch_y_pred = self.forecast_model(batch_x)

                # batch, pred_len, features
                #batch_y = batch_y.to("cpu").detach().numpy()
                #optimal_value = optimal_value.to("cpu").detach().numpy()

            # Different from pyepo
            # 把之前standalize的label变回来
            # 
            
            if scaler is not None:
                #optimal value还没还原
                
                train_mean = torch.tensor(self.test_set.train_mean)
                train_std = torch.tensor(self.test_set.train_std)
                
                batch_y_pred = (batch_y_pred * train_std) + train_mean
                
                batch_y = ( (batch_y * train_std) + train_mean).to('cpu').detach().numpy()



            # 这里要放进solvobj的输入改成和pred_len一样长度的向量，目前是(batch*pred_len,nfeature)
            batch_y_pred = batch_y_pred.detach().cpu().numpy() #batch,
            
            #对于batch的每个样本
            for j in range(batch_y_pred.shape[0]):
                
                #  把batch 消除了
                
                this_regret,opt_cost = self._cal_regret(self.allocate_model, batch_y_pred[j], batch_y[j])
                total_regret += this_regret
                
                
                #现在把负的值都归成0 + 限制收益的上界
                
                abs_regrets.append(this_regret)
                
                
                this_rel_regret = this_regret /opt_cost       #某个样本的loss的百分比
                
                
                total_rel_regret += this_rel_regret
                rel_regrets.append(this_rel_regret)

            optsum += abs(optimal_value).sum().item()
            trial += batch_x.shape[0]
        # 所有的batch中所有样本的 regret合 & regret的百分比合
        return total_regret / trial, abs_regrets, total_rel_regret / trial, rel_regrets
    
    @torch.no_grad()
    def evaluate(self, eval_loader, scaler, criterion=None, save_result=False):
        eval_regret, eval_regrets, eval_rel_regret, eval_rel_regrets = self.evaluate_regret(eval_loader, scaler)
        
        _, eval_metrics = self.evaluate_forecast(eval_loader, criterion)
        eval_metrics['Regret'] = eval_regret
        eval_metrics['Regrets'] = eval_regrets
        eval_metrics['Rel Regret'] = eval_rel_regret
        eval_metrics['Rel Regrets'] = eval_rel_regrets

        if save_result:
            self._save_results(eval_metrics)

        return eval_metrics
    
    def _save_results(self, metrics):
        res_path = os.path.join(self.exp_dir, 'result.json')
        with open(res_path, 'w') as fout:
            json.dump(metrics, fout, indent=4)
