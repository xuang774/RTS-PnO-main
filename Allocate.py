import numpy as np
import gurobipy as gp
from gurobipy import GRB
from pyepo.model.grb import optGrbModel
import torch
#目前的constriains是 截面的weight sum是1.8 - 2.2

class AllocateModel(optGrbModel):
    def __init__(self, uncertainty,uncertainty_quantile=0.5,pred_ = None):
        self.uncertainty = np.array(uncertainty).transpose()
        #这里的uncertainty 是之前模型calibration出来的结果
        #  [ pred_len, symbol] 
        self.pred_len = self.uncertainty.shape[0]
        self.num_vars = self.uncertainty.shape[1]
        self.pred_ =  pred_
        #self.pred_ = torch.where(pred_ > 0, pred_, torch.zeros_like(pred_))

        self.uncertainty_quantile = uncertainty_quantile
        
        self.uncertainty_bar = np.quantile(self.uncertainty, self.uncertainty_quantile,axis = 0)
        # [pred_len, symbols]
        
        self.funding_lower = 0
        self.funding_upper = 0.5
        #uncertainty[pred_lens,symbols]
        
        super().__init__()

    def update_uncertainty(self, uncertainty):
        self.uncertainty = np.array(uncertainty) #[pred_len, symbols]
        self.uncertainty_quantile = np.quantile(self.uncertainty, self.uncertainty_quantile)
        
        print(self.uncertainty_quantile.shape)
        # print(self.uncertainty_bar)

    #y_pred是拼好一个截面的数据
    
        
    
    def _getModel(self): # 暂时每次只对一个symbol进行time上的权重优化
        # create a model
        optmodel = gp.Model()
        # 添加variables
        #action = optmodel.addVars(self.pred_len, name="action", vtype=GRB.CONTINUOUS)
        x = optmodel.addVars( self.pred_len , self.num_vars,
        name="x",
        vtype=GRB.CONTINUOUS)
        
        
        #model sense
        optmodel.ModelSense = GRB.MINIMIZE
        
        # uncertain_bar [symbol, ]
        
        #constrain 1: 每个feature各自的 每个时间点上的预测准确性
        for j in range(self.num_vars):
            expr = gp.quicksum(x[i, j] * self.uncertainty[i, j] for i in range(self.pred_len))
            optmodel.addConstr(expr <= self.uncertainty_bar[j], name=f"uncertainty_bound_{j}")
        
        if self.pred_ is None:
            pass
            #print('还没放入predction vector')
        
        else:
            self.pred_len = np.where(self.pred_len>0,self.pred_len,0)
            for i in range(self.pred_len):
                expr_2 = gp.quicksum(x[i,j] * self.pred_[i,j] for j in range(self.num_vars))
                optmodel.addRange(expr_2, self.funding_lower, self.funding_upper, name=f"funding_t{i}")

            
        
        #constrain 2: 截面weighted sum在1.8-2.2
        '''for j in range(self.pred_len):
            expr_2 = gp.quicksum(action[i,j] * self.obj[i,j] for i in range(self.num_vars))
            optmodel.addConstr(1.8 <= expr_2 <= 2.2)'''
        
        
        #constrain 3: 换手？
        #optmodel.addConstr( self.funding_lower <=gp.quicksum(action[i,j] for j in range(self.pred_len) for i in range(self.num_vars) <= self.funding_upper) )
        
        #constrains 4:
        
        #objective  = gp.quicksum(action[i, j] * self.obj[i, j] for i in range(self.num_vars) for j in range(self.pred_len))
        
        #optmodel.setObjective(objective)        
        
        return optmodel, x

        
    
    def setObj(self, c):
        obj = gp.quicksum(c[i,j] * self.x[i,j] for i, j in self.x)
        self._model.setObjective(obj)
        
    '''def solve(self):
        """
        A method to solve model

        Returns:
            tuple: optimal solution (list) and objective value (float)
        """
        # update gurobi model
        self._model.update()
        # solve
        self._model.optimize()
        # kxk solution map
        #sol = np.zeros_like(self.x)
        # get value

        sol = np.array([self.x[i, j].x for i, j in self.x])
        return sol, self._model.objVal'''
    
    def solve(self):
        self._model.update()
        self._model.Params.DualReductions = 0
        self._model.optimize()

        status = self._model.Status
        if status == GRB.INFEASIBLE:
            self._model.computeIIS()
            self._model.write("infeasible.ilp")
            raise RuntimeError("Model infeasible. See infeasible.ilp")
        if status == GRB.UNBOUNDED:
            self._model.write("unbounded.lp")
            raise RuntimeError("Model unbounded. See unbounded.lp")

        ok = {GRB.OPTIMAL, GRB.TIME_LIMIT, GRB.SUBOPTIMAL, GRB.INTERRUPTED}
        if status not in ok:
            raise RuntimeError(f"Unexpected Gurobi status: {status}")

        sol = np.array([self.x[i, j].X for i, j in self.x])  # 你的环境用 .X
        return sol, self._model.ObjVal

        







class AllocateModelOld(optGrbModel):
    def __init__(self, uncertainty, uncertainty_bar):
        self.uncertainty = np.array(uncertainty)
        self.uncertainty_bar = uncertainty_bar
        self.pred_len = len(self.uncertainty[0])
        super().__init__()

    def _getModel(self): 
        # create a model
        optmodel = gp.Model()
        # variables
        action = optmodel.addVars(self.pred_len, name="action", vtype=GRB.CONTINUOUS)
        # model sense
        optmodel.ModelSense = GRB.MINIMIZE
        # constraints
        optmodel.addConstr(gp.quicksum(self.uncertainty[0,i] * action[i] for i in range(self.pred_len)) <= self.uncertainty_bar)
        optmodel.addConstr(gp.quicksum(action[i] for i in range(self.pred_len)) == 1)
        return optmodel, action
    

        #optmodel.addConstr(gp.quicksum(self.uncertainty[0,i] * action[i] for i in range(self.pred_len)) <= self.uncertainty_bar)
        #optmodel.addConstr(gp.quicksum(action[i] for i in range(self.pred_len)) == 1)
