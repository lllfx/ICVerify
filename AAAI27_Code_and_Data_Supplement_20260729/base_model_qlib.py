import numpy as np
import pandas as pd
import copy
import time
import random

from torch.utils.data import DataLoader
from torch.utils.data import Sampler
import torch
import torch.optim as optim
import torch.nn.functional as F

from qlib.model.base import Model
from qlib.data.dataset import DatasetH
from qlib.data.dataset.handler import DataHandlerLP
from qlib.log import get_module_logger

from tqdm import tqdm

def calc_ic(pred, label):
    df = pd.DataFrame({'pred':pred, 'label':label})
    ic = df['pred'].corr(df['label'])
    ric = df['pred'].corr(df['label'], method='spearman')
    return ic, ric

def zscore(x):
    x = torch.nan_to_num(x)
    return (x - x.mean()).div(x.std() + 1e-8)

# 去除极端标签，在训练时使用
def drop_extreme(x):
    sorted_tensor, indices = x.sort()
    N = x.shape[0]
    percent_2_5 = int(0.025*N)  
    # Exclude top 2.5% and bottom 2.5% values
    filtered_indices = indices[percent_2_5:-percent_2_5]
    mask = torch.zeros_like(x, device=x.device, dtype=torch.bool)
    mask[filtered_indices] = True
    return mask, x[mask]

def drop_na(x):
    N = x.shape[0]
    mask = ~x.isnan()
    return mask, x[mask]

@torch.no_grad()
def clip_grad_value_complex_safe(parameters, clip_value):
    """Clip real and complex gradients without CUDA foreach operations."""
    clip_value = float(clip_value)
    for parameter in parameters:
        grad = parameter.grad
        if grad is None:
            continue
        if torch.is_complex(grad):
            torch.view_as_real(grad).clamp_(-clip_value, clip_value)
        else:
            grad.clamp_(-clip_value, clip_value)

# 这个类在新版本的qlib下会数据泄露，因为新版本的索引不是按天排的，而是按股票排的，保险起见，用下面的
# # 这个类的目的是为了实现以天为基本单位的数据抽取，原始数据是datetime+stockid两个索引
# class DailyBatchSamplerRandom(Sampler):
#     def __init__(self, data_source, shuffle=False):
#         self.data_source = data_source
#         self.shuffle = shuffle
#         # calculate number of samples in each batch
#         self.daily_count = pd.Series(index=self.data_source.get_index()).groupby("datetime").size().values  # 每天的股票池大小
#         self.daily_index = np.roll(np.cumsum(self.daily_count), 1)  # calculate begin index of each batch 找到每天的索引位置，因为每天的股票池不同的长度，所以需要计算出每个批次的起始索引
#         self.daily_index[0] = 0

#     def __iter__(self):
#         if self.shuffle:
#             index = np.arange(len(self.daily_count))
#             np.random.shuffle(index)
#             for i in index:
#                 yield np.arange(self.daily_index[i], self.daily_index[i] + self.daily_count[i])
#         else:
#             for idx, count in zip(self.daily_index, self.daily_count):
#                 yield np.arange(idx, idx + count)

#     def __len__(self):
#         return len(self.data_source)

# 基于datetime实现，在旧版本qlib中与上面的一致，新版本中这样才是对的
class DailyBatchSamplerRandom(Sampler):
    def __init__(self, data_source, shuffle=False):
        self.data_source = data_source
        self.shuffle = shuffle

        # 关键：直接用 MultiIndex
        idx = data_source.get_index()   # MultiIndex(datetime, instrument)
        df = pd.DataFrame(
            {"pos": np.arange(len(idx))},
            index=idx
        )

        # 显式按 datetime 分组 → 得到每一天的“真实位置列表”
        self.daily_pos = [
            g["pos"].values
            for _, g in df.groupby(level="datetime", sort=False)
        ]

    def __iter__(self):
        order = np.arange(len(self.daily_pos))
        if self.shuffle:
            np.random.shuffle(order)

        for i in order:
            yield self.daily_pos[i]

    def __len__(self):
        return len(self.daily_pos)



def rank_loss_fun(prediction, ground_truth):
    device = prediction.device
    batch_size = prediction.shape[0]
    all_one = torch.ones(batch_size, 1, dtype=torch.float32).to(device)

    prediction = prediction.unsqueeze(dim=1)
    ground_truth = ground_truth.unsqueeze(dim=1)

    pre_pw_dif = torch.sub(
        prediction @ all_one.t(),
        all_one @ prediction.t()
    )
    gt_pw_dif = torch.sub(
        all_one @ ground_truth.t(),
        ground_truth @ all_one.t()
    )

    rank_loss = torch.mean(
        F.relu(pre_pw_dif * gt_pw_dif)
    )

    return rank_loss


def ic0(y_pred, y_true):
    mu_pred = torch.mean(y_pred)
    mu_true = torch.mean(y_true)
    var_pred = torch.mean(torch.pow(y_pred, 2)) - torch.pow(mu_pred, 2)
    var_true = torch.mean(torch.pow(y_true, 2)) - torch.pow(mu_true, 2)
    cov_temp = torch.mean(torch.mul(y_true, y_pred)) - mu_pred * mu_true
    corr_temp = cov_temp / (torch.sqrt(var_pred) * torch.sqrt(var_true))
    return -corr_temp

class SequenceModelQlib(Model):
    def __init__(self, n_epochs, lr, GPU=0, seed=0, train_stop_loss_thred=None, save_path = 'model/', save_prefix= '', fitted=-1):
        self.n_epochs = n_epochs
        self.lr = lr
        self.device = torch.device(f"cuda:{GPU}" if torch.cuda.is_available() else "cpu")
        self.seed = seed
        self.train_stop_loss_thred = train_stop_loss_thred
        self.patience = 5 # 早停逻辑

        if self.seed is not None:
            # Main Sec. 4.1 reproducibility protocol: each reported run uses
            # one of {0, 1, 2023, 2024, 2025} across NumPy and all CUDA devices.
            np.random.seed(self.seed)
            torch.manual_seed(self.seed)
            torch.cuda.manual_seed_all(self.seed)
            torch.backends.cudnn.deterministic = True
        self.fitted = fitted

        self.model = None
        self.train_optimizer = None

        self.save_path = save_path
        self.save_prefix = save_prefix

        # 初始化日志
        self.logger = get_module_logger(self.__class__.__name__)

        self.ic_metrics = {}


    def init_model(self):
        if self.model is None:
            raise ValueError("model has not been initialized")
    
        self.train_optimizer = optim.Adam(
            self.model.parameters(), self.lr, foreach=False
        )
        self.model.to(self.device)


    def loss_fn(self, pred, label, epoch=0):
        # Main Sec. 3.6 optimization objective (source label eq:mse-ic):
        # daily cross-sectional MSE on standardized labels.
        mask = ~torch.isnan(label)
        # loss = (pred[mask]-label[mask])**2 
        # return torch.mean(loss)
        mse_loss = F.mse_loss(pred[mask], label[mask])
        ic_loss = ic0(pred[mask], label[mask])
        rank_loss = rank_loss_fun(pred[mask], label[mask])
        return mse_loss


    def train_epoch(self, data_loader, epoch=0):
        self.model.train()
        losses = []

        for data in data_loader:
            data = torch.squeeze(data, dim=0) #batchsize默认为1，并清除掉
            '''
            data.shape: (N, T, F)
            N - number of stocks
            T - length of lookback_window, 8
            F - 158 factors + 63 market information + 1 label           
            '''
            feature = data[:, :, 0:-1].to(self.device)
            label = data[:, -1, -1].to(self.device)

            
            # Additional process on labels
            # If you use original data to train, you won't need the following lines because we already drop extreme when we dumped the data.
            # If you use opensource data, use the following lines to drop extreme labels.
            #########################
            mask, label = drop_extreme(label)
            feature = feature[mask, :, :]
            label = zscore(label) # CSZscoreNorm
            #########################

            pred = self.model(feature.float())
            loss = self.loss_fn(pred, label, epoch)
            losses.append(loss.item())

            self.train_optimizer.zero_grad()
            loss.backward()
            clip_grad_value_complex_safe(self.model.parameters(), 3.0)
            self.train_optimizer.step()

        return float(np.mean(losses))


    # 这个函数根本没用上
    def test_epoch(self, data_loader):
        self.model.eval()
        losses = []

        for data in data_loader:
            data = torch.squeeze(data, dim=0)
            feature = data[:, :, 0:-1].to(self.device)
            label = data[:, -1, -1].to(self.device)

            # You cannot drop extreme labels for test. 
            #label = zscore(label)
            print(label)
                        
            pred = self.model(feature.float())
            loss = self.loss_fn(pred, label)
            losses.append(loss.item())

        return float(np.mean(losses))

    def _init_data_loader(self, data, shuffle=True, drop_last=True):
        sampler = DailyBatchSamplerRandom(data, shuffle)
        data_loader = DataLoader(data, sampler=sampler, drop_last=drop_last, num_workers=10)
        return data_loader

    def load_param(self, param_path):
        self.model.load_state_dict(torch.load(param_path, map_location=self.device))
        self.fitted = 9999 #'Previously trained.'

    def fit(self, dataset: DatasetH):
        dl_train = dataset.prepare(
            "train",
            col_set=["feature", "label"],
            data_key=DataHandlerLP.DK_L,
        )
        dl_valid = dataset.prepare(
            "valid",
            col_set=["feature", "label"],
            data_key=DataHandlerLP.DK_I,
        )
        dl_test = dataset.prepare(
            "test",
            col_set=["feature", "label"],
            data_key=DataHandlerLP.DK_I,
        )

        if self.fitted >= 0:
            print(f"模型已经完成训练了: {self.fitted}")
            print(f"正在加载最优模型: {self.save_path}/{self.save_prefix}_{self.seed}.pkl")
            try:
                best_param = torch.load(f'{self.save_path}/{self.save_prefix}_{self.seed}.pkl', map_location=self.device)
                self.model.load_state_dict(best_param)
                _, metrics = self.predict_dataset(dl_test)
                self.ic_metrics = copy.deepcopy(metrics)
                return
            except:
                try:
                    formatted_lr = "{:.0e}".format(self.lr).replace(".0", "").replace("e-0", "e-")
                    print(f"正在加载最优模型: {self.save_path}/{self.save_prefix}_{self.seed}_{formatted_lr}.pkl")
                    best_param = torch.load(f'{self.save_path}/{self.save_prefix}_{self.seed}_{formatted_lr}.pkl', map_location=self.device)
                    self.model.load_state_dict(best_param)
                    _, metrics = self.predict_dataset(dl_test)
                    self.ic_metrics = copy.deepcopy(metrics)
                    return
                except:
                    print("加载模型失败")
                    print("正在重新训练")
            
            
            

        train_loader = self._init_data_loader(dl_train, shuffle=True, drop_last=True)
        best_param = None
        # Main Sec. 4.1 model-selection rule: maximize validation IC only.
        # Test metrics printed below are diagnostics and never update
        # best_score or the checkpoint.
        best_score = -np.inf # 越大越好
        best_epoch = -1
        bad_count = 0

        # ====== 记录“验证集最优 loss”对应的测试集结果 ======
        best_valid_loss = np.inf
        best_valid_loss_epoch = -1
        best_test_metrics_by_loss = None

        # ====== 记录“验证集最优 IC”对应的测试集结果 ======
        best_valid_ic = -np.inf
        best_valid_ic_epoch = -1
        best_test_metrics_by_ic = None

        # ====== 记录全局 test IC 最大值（oracle） ======
        best_test_ic = -np.inf
        best_test_ic_epoch = -1
        best_test_metrics_global = None

        for step in range(self.n_epochs):
            time_start = time.time()
            train_loss = self.train_epoch(train_loader, step)
            print("Epoch %d\ntrain_loss %.6f " % (step, train_loss))
            self.fitted = step
            if dl_valid:
                _, metrics_valid = self.predict_dataset(dl_valid)
                print("valid loss %.6f " % (metrics_valid['loss']))
                print("valid ic %.4f, icir %.3f, rankic %.4f, rankicir %.3f." % (metrics_valid['IC'],  metrics_valid['ICIR'],  metrics_valid['RIC'],  metrics_valid['RICIR']))
                
            if dl_test:
                _, metrics = self.predict_dataset(dl_test)
                print("test ic %.4f, icir %.3f, rankic %.4f, rankicir %.3f." % (metrics['IC'],  metrics['ICIR'],  metrics['RIC'],  metrics['RICIR']))

            # ================== 基于验证集 loss ==================
            if step >1 and metrics_valid['loss'] < best_valid_loss:
                best_valid_loss = metrics_valid['loss']
                best_valid_loss_epoch = step
                best_test_metrics_by_loss = copy.deepcopy(metrics)

            # ================== 基于验证集 IC ==================
            if step >1 and metrics_valid['IC'] > best_valid_ic:
                best_valid_ic = metrics_valid['IC']
                best_valid_ic_epoch = step
                best_test_metrics_by_ic = copy.deepcopy(metrics)

            # ================== 全局 test IC（oracle） ==================
            if metrics['IC'] > best_test_ic:
                best_test_ic = metrics['IC']
                best_test_ic_epoch = step
                best_test_metrics_global = copy.deepcopy(metrics)

            # 添加验证集最优
            cur_score = metrics_valid['IC'] #-metrics_valid['loss']
            if step <= 1:# 前两轮不计入早停
                pass
            elif cur_score > best_score:
                best_score = cur_score
                best_epoch = step
                bad_count = 0
                best_param = copy.deepcopy(self.model.state_dict())
                formatted_lr = "{:.0e}".format(self.lr).replace(".0", "").replace("e-0", "e-")
                torch.save(best_param, f'{self.save_path}/{self.save_prefix}_{self.seed}_{formatted_lr}.pkl')
                self.ic_metrics = copy.deepcopy(metrics)
                print(f"update best model. epoch {step}")
            else:
                bad_count += 1
         
            print(f"cost time {time.time() - time_start}s")

            # 添加早停
            if bad_count >= self.patience:
                print("Early stop at epoch %d" % step)
                break
        
        # 加载最佳模型
        if best_param is not None:
            self.model.load_state_dict(best_param)
            self.fitted = best_epoch
        
            # master用的是训练集的loss停止，不合理
            # if train_loss <= self.train_stop_loss_thred:
            #     best_param = copy.deepcopy(self.model.state_dict())
            #     torch.save(best_param, f'{self.save_path}/{self.save_prefix}_{self.seed}.pkl')
            #     break
        
        print("\n================= Summary =================")

        if best_test_metrics_by_loss is not None:
            print(
                f"[Best Valid Loss] epoch={best_valid_loss_epoch}, "
                f"valid_loss={best_valid_loss:.6f}\n"
                f"    Test IC={best_test_metrics_by_loss['IC']:.4f}, "
                f"ICIR={best_test_metrics_by_loss['ICIR']:.3f}, "
                f"RankIC={best_test_metrics_by_loss['RIC']:.4f}, "
                f"RankICIR={best_test_metrics_by_loss['RICIR']:.3f}, "
                f"Test Loss={best_test_metrics_by_loss['loss']:.6f}"
            )

        if best_test_metrics_by_ic is not None:
            print(
                f"[Best Valid IC] epoch={best_valid_ic_epoch}, "
                f"valid_ic={best_valid_ic:.4f}\n"
                f"    Test IC={best_test_metrics_by_ic['IC']:.4f}, "
                f"ICIR={best_test_metrics_by_ic['ICIR']:.3f}, "
                f"RankIC={best_test_metrics_by_ic['RIC']:.4f}, "
                f"RankICIR={best_test_metrics_by_ic['RICIR']:.3f}, "
                f"Test Loss={best_test_metrics_by_ic['loss']:.6f}"
            )
        
        if best_test_metrics_global is not None:
            print(
                f"[Best Global Test IC] epoch={best_test_ic_epoch}, "
                f"test_ic={best_test_ic:.4f}\n"
                f"    Test IC={best_test_metrics_global['IC']:.4f}, "
                f"Test ICIR={best_test_metrics_global['ICIR']:.3f}, "
                f"RankIC={best_test_metrics_global['RIC']:.4f}, "
                f"RankICIR={best_test_metrics_global['RICIR']:.3f}, "
                f"Test Loss={best_test_metrics_global['loss']:.6f}"
            )

    def predict_dataset(self, dl_test):
        """预测单个数据集（内部调用）"""
        test_loader = self._init_data_loader(dl_test, shuffle=False, drop_last=False)

        preds, ic, ric, losses = [], [], [], []

        self.model.eval()
        with torch.no_grad():
            for data in test_loader:
                data = torch.squeeze(data, dim=0)
                feature = data[:, :, :-1].to(self.device)
                label = data[:, -1, -1]

                pred_tensor = self.model(feature.float())
                pred = pred_tensor.cpu().numpy()
                loss = self.loss_fn(pred_tensor, zscore(label.to(self.device)), epoch=0)
                losses.append(loss.item())
                preds.append(pred.ravel())

                daily_ic, daily_ric = calc_ic(pred, label.numpy())
                ic.append(daily_ic)
                ric.append(daily_ric)

        predictions = pd.Series(
            np.concatenate(preds),
            index=dl_test.get_index()
        )

        metrics = {
            "IC": np.mean(ic),
            "ICIR": np.mean(ic) / (np.std(ic) + 1e-8),
            "RIC": np.mean(ric),
            "RICIR": np.mean(ric) / (np.std(ric) + 1e-8),
            "loss": np.mean(losses)
        }

        return predictions, metrics
        

    def predict(self, dataset: DatasetH):
        """QLib标准predict接口（仅返回预测结果）"""
        if self.fitted < 0:
            raise ValueError("model is not fitted yet!")

        dl_test = dataset.prepare(
            "test",
            col_set=["feature", "label"],
            data_key=DataHandlerLP.DK_I,
        )

        preds, _ = self.predict_dataset(dl_test)
        return preds
