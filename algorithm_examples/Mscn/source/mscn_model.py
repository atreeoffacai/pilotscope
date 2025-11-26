# 导入标准库和第三方库
import os                    # 用于文件路径操作
import time                  # 用于记录训练/预测耗时
import joblib                # 用于序列化保存/加载 Python 对象（如特征生成器）
import torch                 # PyTorch 深度学习框架
import numpy as np
from torch.autograd import Variable   # 自动求导变量（PyTorch 旧版用法，新版通常不需要）
from torch.utils.data import DataLoader  # 用于批量加载数据

# 导入项目自定义模块：特征处理工具
from algorithm_examples.Mscn.source.mscn_utils import Feature
from algorithm_examples.Mscn.source.mscn_utils import CLASS_VALUES
from algorithm_examples.Mscn.source.mscn_utils import NUM_CLASSES
from algorithm_examples.Mscn.source.mscn_utils import value_to_class_index
from algorithm_examples.Mscn.source.mscn_utils import class_index_to_value

# 再次导入 torch（可省略，此处冗余）
import torch
import torch.nn as nn        # 神经网络模块
import torch.nn.functional as F  # 常用激活函数等

# ==============================
# MSCN 模型架构定义
# ==============================
class SetConv(nn.Module):
    def __init__(self, sample_feats, predicate_feats, join_feats, hid_units, num_classes=NUM_CLASSES):
        super(SetConv, self).__init__()
        self.sample_mlp1 = nn.Linear(sample_feats, hid_units)
        self.sample_mlp2 = nn.Linear(hid_units, hid_units)
        self.predicate_mlp1 = nn.Linear(predicate_feats, hid_units)
        self.predicate_mlp2 = nn.Linear(hid_units, hid_units)
        self.join_mlp1 = nn.Linear(join_feats, hid_units)
        self.join_mlp2 = nn.Linear(hid_units, hid_units)
        self.out_mlp1 = nn.Linear(hid_units * 3, hid_units)
        self.out_mlp2 = nn.Linear(hid_units, num_classes)  # 输出 9 类

    def forward(self, samples, predicates, joins, sample_mask, predicate_mask, join_mask):
        # 定义一个极小值防止除零
        epsilon = 1e-8
        hid_sample = F.relu(self.sample_mlp1(samples))
        hid_sample = F.relu(self.sample_mlp2(hid_sample))
        hid_sample = hid_sample * sample_mask  # Mask
        hid_sample = torch.sum(hid_sample, dim=1, keepdim=False)
        sample_norm = sample_mask.sum(1, keepdim=False)
        hid_sample = hid_sample / (sample_norm + epsilon)  # Calculate average only over non-masked parts

        hid_predicate = F.relu(self.predicate_mlp1(predicates))
        hid_predicate = F.relu(self.predicate_mlp2(hid_predicate))
        hid_predicate = hid_predicate * predicate_mask
        hid_predicate = torch.sum(hid_predicate, dim=1, keepdim=False)
        predicate_norm = predicate_mask.sum(1, keepdim=False)
        hid_predicate = hid_predicate / (predicate_norm + epsilon)

        hid_join = F.relu(self.join_mlp1(joins))
        hid_join = F.relu(self.join_mlp2(hid_join))
        hid_join = hid_join * join_mask
        hid_join = torch.sum(hid_join, dim=1, keepdim=False)
        join_norm = join_mask.sum(1, keepdim=False)
        hid_join = hid_join / (join_norm + epsilon)

        hid = torch.cat((hid_sample, hid_predicate, hid_join), 1)
        hid = F.relu(self.out_mlp1(hid))
        out = self.out_mlp2(hid)
        # PyTorch 的 CrossEntropyLoss 内部会自动做 log_softmax，所以输入应该是原始 logits。
        return out

# 检测是否可用 GPU
CUDA = torch.cuda.is_available()


# ==============================
# 模型文件路径辅助函数
# ==============================
def _nn_path(base):
    """返回神经网络权重文件的完整路径"""
    return os.path.join(base, "nn_weights")

def _feature_generator_path(base):
    """返回特征生成器（Feature）对象的保存路径"""
    return os.path.join(base, "feature_generator")

def _input_feature_dim_path(base):
    """返回输入特征维度元组的保存路径"""
    return os.path.join(base, "input_feature_dim")


# ==============================
# 自定义损失函数：Q-Error
# ==============================
def qerror_loss(preds, targets):
    """
    计算 Q-Error 损失（基数估计常用指标）。
    Q-Error = max(pred / true, true / pred)，越接近 1 越好。
    
    注意：此处实现略有简化，实际应避免循环以提升效率。
    """
    qerror = []
    for i in range(len(targets)):
        if (preds[i] > targets[i]).cpu().data.numpy()[0]:
            qerror.append(preds[i] / targets[i])
        else:
            qerror.append(targets[i] / preds[i])
    return torch.mean(torch.cat(qerror))


# ==============================
# MSCN 模型封装类
# ==============================
class MscnModel:
    def __init__(self):
        self._net = None
        self._feature_generator = None
        self._input_feature_dim = None  # (sample_feats, predicate_feats, join_feats, hid_units)

    def load(self, path):
        with open(_input_feature_dim_path(path), "rb") as f:
            self._input_feature_dim = joblib.load(f)
        self._net = SetConv(*self._input_feature_dim, num_classes=NUM_CLASSES)
        self._net.load_state_dict(torch.load(_nn_path(path), map_location='cpu'))
        self._net = self._net.float().eval()
        if CUDA:
            self._net.cuda()
        with open(_feature_generator_path(path), "rb") as f:
            self._feature_generator = joblib.load(f)

    def save(self, path):
        os.makedirs(path, exist_ok=True)
        if self._net is None:
            raise ValueError("Model not initialized, cannot save.")
        torch.save(self._net.state_dict(), _nn_path(path))
        with open(_feature_generator_path(path), "wb") as f:
            joblib.dump(self._feature_generator, f)
        with open(_input_feature_dim_path(path), "wb") as f:
            joblib.dump(self._input_feature_dim, f)

    def fit(self, tokens, labels, schema, hid_units=256, num_epochs=100, batch_size=2048):
        print("feature generator initializing...")
        self._feature_generator = Feature()
        print("Fitting feature generator...")
        train_dataset = self._feature_generator.fit(tokens, labels, schema)
        print("Fitting feature generator finished.")
        
        if self._feature_generator is None:
            raise ValueError("Feature generator not initialized.")
        if self._feature_generator.feature_dim is None:
            raise ValueError("Feature dimensions not set in feature generator.")
        sample_feats, predicate_feats, join_feats = self._feature_generator.feature_dim
        self._net = SetConv(sample_feats, predicate_feats, join_feats, hid_units, num_classes=NUM_CLASSES).float()
        if CUDA:
            self._net.cuda()

        optimizer = torch.optim.Adam(self._net.parameters(), lr=0.001)
        criterion = nn.CrossEntropyLoss() # 适用于单标签多分类

        train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
        self._net.train()
        start_time = time.time()

        for epoch in range(700):
            total_loss = 0.0
            for batch in train_loader:
                samples, predicates, joins, class_idx_labels, sample_masks, predicate_masks, join_masks = batch
                # mask shape fix
                # sample_masks = sample_masks.unsqueeze(-1)
                # predicate_masks = predicate_masks.unsqueeze(-1)
                # join_masks = join_masks.unsqueeze(-1)
                
                if CUDA:
                    samples, predicates, joins = samples.cuda(), predicates.cuda(), joins.cuda()
                    class_idx_labels = class_idx_labels.long().cuda()
                    sample_masks, predicate_masks, join_masks = sample_masks.cuda(), predicate_masks.cuda(), join_masks.cuda()

                optimizer.zero_grad()
                logits = self._net(samples, predicates, joins, sample_masks, predicate_masks, join_masks)
                loss = criterion(logits, class_idx_labels)
                loss.backward()
                optimizer.step()
                total_loss += loss.item()

            avg_loss = total_loss / len(train_loader)
            print(f"Epoch {epoch}, loss: {avg_loss:.4f}")

        print(f"Training finished. Time: {time.time() - start_time:.2f}s, batch size: {batch_size}")
        print("Saving model...", end="\r")
        self.save("/home/pilotscope/PilotScopeCore/algorithm_examples/ExampleData/Mscn/Model")
        print("Saving model finished.")

    def predict(self, queries, batch_size=256):
            """
            对输入 SQL 查询列表进行预测
            """
            # 1. 模型 setup 放在循环外
            if self._net is None or self._feature_generator is None:
                raise ValueError("Model or feature generator not loaded. Please load or train the model first.")
            self._net.eval()
            if CUDA:
                self._net.cuda()

            # 生成特征
            data = self._feature_generator.transform(queries)

            # 不要把所有 query 一次性塞进一个 batch，否则容易 OOM
            data_loader = DataLoader(data, batch_size=batch_size, shuffle=False)

            pred_indices = []
            t_total = 0.0

            with torch.no_grad():
                for batch in data_loader:
                    # 解包 batch 数据
                    # 优化小细节：既然知道这里是占位符 label，用下划线 _ 表示忽略更符合 Python 惯例
                    samples, predicates, joins, _, sample_masks, predicate_masks, join_masks = batch

                    # 调整 mask shape 与训练保持一致
                    # sample_masks = sample_masks.unsqueeze(-1)
                    # predicate_masks = predicate_masks.unsqueeze(-1)
                    # join_masks = join_masks.unsqueeze(-1)

                    if CUDA:
                        # 这里只移动数据，不要移动模型
                        samples = samples.cuda()
                        predicates = predicates.cuda()
                        joins = joins.cuda()
                        sample_masks = sample_masks.cuda()
                        predicate_masks = predicate_masks.cuda()
                        join_masks = join_masks.cuda()

                    # 2. 修复 GPU 计时同步问题
                    if CUDA: torch.cuda.synchronize() # 等待 GPU 上一个任务完成
                    t0 = time.time()

                    logits = self._net(
                        samples, predicates, joins,
                        sample_masks, predicate_masks, join_masks
                    )

                    # 修复 GPU 计时同步问题
                    if CUDA: torch.cuda.synchronize() # 等待模型计算完成
                    t_total += (time.time() - t0)

                    preds = torch.argmax(logits, dim=1).cpu().numpy()
                    pred_indices.extend(preds)

            # 映射为实际值
            pred_values = [class_index_to_value(idx) for idx in pred_indices]

            # 可以考虑计算平均耗时，因为不同 batch size 总耗时不同
            # avg_time_per_query = t_total / len(queries) if queries else 0

            return pred_indices, pred_values, t_total

        
    
