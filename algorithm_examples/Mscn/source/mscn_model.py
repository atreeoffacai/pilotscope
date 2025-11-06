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

# 再次导入 torch（可省略，此处冗余）
import torch
import torch.nn as nn        # 神经网络模块
import torch.nn.functional as F  # 常用激活函数等

CLASS_VALUES = [0.0001, 0.001, 0.01, 0.1, 1, 10, 100, 1000, 10000]
NUM_CLASSES = len(CLASS_VALUES)
def value_to_class_index(value):
    """将真实值映射到最近的类别索引（按对数距离）"""
    value = float(value)
    log_vals = np.log(CLASS_VALUES)
    log_val = np.log(max(value, 1e-8))  # 防止 log(0)
    idx = int(np.argmin(np.abs(log_vals - log_val)))
    return min(max(idx, 0), NUM_CLASSES - 1)

def class_index_to_value(idx):
    return CLASS_VALUES[int(idx)]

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
        hid_sample = F.relu(self.sample_mlp1(samples))
        hid_sample = F.relu(self.sample_mlp2(hid_sample))
        hid_sample = hid_sample * sample_mask  # Mask
        hid_sample = torch.sum(hid_sample, dim=1, keepdim=False)
        sample_norm = sample_mask.sum(1, keepdim=False)
        hid_sample = hid_sample / sample_norm  # Calculate average only over non-masked parts

        hid_predicate = F.relu(self.predicate_mlp1(predicates))
        hid_predicate = F.relu(self.predicate_mlp2(hid_predicate))
        hid_predicate = hid_predicate * predicate_mask
        hid_predicate = torch.sum(hid_predicate, dim=1, keepdim=False)
        predicate_norm = predicate_mask.sum(1, keepdim=False)
        hid_predicate = hid_predicate / predicate_norm

        hid_join = F.relu(self.join_mlp1(joins))
        hid_join = F.relu(self.join_mlp2(hid_join))
        hid_join = hid_join * join_mask
        hid_join = torch.sum(hid_join, dim=1, keepdim=False)
        join_norm = join_mask.sum(1, keepdim=False)
        hid_join = hid_join / join_norm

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
        torch.save(self._net.state_dict(), _nn_path(path))
        with open(_feature_generator_path(path), "wb") as f:
            joblib.dump(self._feature_generator, f)
        with open(_input_feature_dim_path(path), "wb") as f:
            joblib.dump(self._input_feature_dim, f)

    def fit(self, tokens, labels, schema, hid_units=256, num_epochs=100, batch_size=2048):
        self._feature_generator = Feature()
        print("Fitting feature generator...")
        train_dataset = self._feature_generator.fit(tokens, labels, schema)
        
        self._input_feature_dim = (*self._feature_generator.feature_dim, hid_units)
        self._net = SetConv(*self._input_feature_dim, num_classes=NUM_CLASSES)
        self._net = self._net.float()
        optimizer = torch.optim.Adam(self._net.parameters(), lr=0.001)
        criterion = nn.CrossEntropyLoss() # 适用于单标签多分类

        if CUDA:
            self._net.cuda()

        train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
        self._net.train()
        start_time = time.time()

        for epoch in range(num_epochs):
            total_loss = 0.0
            for batch in train_loader:
                samples, predicates, joins, targets, sample_masks, predicate_masks, join_masks = batch
                
                if CUDA:
                    samples, predicates, joins = samples.cuda(), predicates.cuda(), joins.cuda()
                    targets = targets.long().cuda()
                    sample_masks, predicate_masks, join_masks = sample_masks.cuda(), predicate_masks.cuda(), join_masks.cuda()

                optimizer.zero_grad()
                logits = self._net(samples, predicates, joins, sample_masks, predicate_masks, join_masks)
                loss = criterion(logits, targets)
                loss.backward()
                optimizer.step()
                total_loss += loss.item()

            avg_loss = total_loss / len(train_loader)
            print(f"Epoch {epoch}, loss: {avg_loss:.4f}")

        print(f"Training finished. Time: {time.time() - start_time:.2f}s, batch size: {batch_size}")

    def predict(self, queries):
        """
        对输入的 SQL 查询列表进行预测，返回预测的类别索引、对应的实际代价值以及推理耗时。
        
        参数:
            queries: 待预测的查询列表（例如 SQL 字符串列表）
        
        返回:
            pred_indices: 每个查询预测出的类别索引列表（整数，范围 0~8）
            pred_values: 每个查询对应的实际代价值列表（如 [0.1, 10, 1000]）
            t_total: 模型前向推理所花费的总时间（秒）
        """
        # 使用特征生成器将原始查询转换为模型可接受的张量格式
        data = self._feature_generator.transform(queries)
        
        # 创建数据加载器，将所有查询打包成一个 batch（一次性处理）
        data_loader = DataLoader(data, batch_size=len(queries))
        
        # 设置模型为评估模式（关闭 dropout、batch norm 等训练时行为）
        self._net.eval()
        
        # 初始化总推理时间为 0
        t_total = 0.0
        
        # 存储每个查询预测出的类别索引
        pred_indices = []

        # 禁用梯度计算，节省内存并加速推理
        with torch.no_grad():
            # 遍历数据加载器（此处只会循环一次，因为整个 batch 已包含所有查询）
            for batch in data_loader:
                # 解包 batch 数据：
                # samples: 表示涉及的表的特征
                # predicates: 谓词（WHERE 条件）特征
                # joins: JOIN 条件特征
                # _ : 占位符，此处是标签（预测时不需要，故忽略）
                # sample_masks 等：用于屏蔽无效位置的掩码
                samples, predicates, joins, _, sample_masks, predicate_masks, join_masks = batch
                
                # 如果启用了 CUDA（GPU），将所有张量移至 GPU
                if CUDA:
                    samples, predicates, joins = samples.cuda(), predicates.cuda(), joins.cuda()
                    sample_masks, predicate_masks, join_masks = (
                        sample_masks.cuda(), predicate_masks.cuda(), join_masks.cuda()
                    )

                # 记录推理开始时间
                t0 = time.time()
                
                # 前向传播：输入特征，得到模型输出的 logits（每个类别的未归一化得分）
                logits = self._net(
                    samples, predicates, joins,
                    sample_masks, predicate_masks, join_masks
                )
                
                # 累加本次推理耗时
                t_total += time.time() - t0

                # 对 logits 沿类别维度（dim=1）取 argmax，得到预测的类别索引
                # 并将结果从 GPU 移回 CPU，转换为 NumPy 数组
                preds = torch.argmax(logits, dim=1).cpu().numpy()
                
                # 将当前 batch 的预测结果，即lable，添加到总列表中
                pred_indices.extend(preds)

        # 将类别索引映射为实际的预定义代价值（如 0.0001, 0.01, 1000 等）
        pred_values = [class_index_to_value(idx) for idx in pred_indices]
        
        # 返回：类别索引列表、实际代价值列表、总推理时间
        return pred_indices, pred_values, t_total
        
    
