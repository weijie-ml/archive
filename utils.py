import glob
import torch
import numpy as np
import pandas as pd
from copy import deepcopy
from torch.utils.data import TensorDataset, DataLoader
from numpy.lib.stride_tricks import sliding_window_view
from sklearn.metrics import root_mean_squared_error, mean_absolute_error, r2_score

def evaluate_xgb_model(y_true, y_pred):

    rmse = root_mean_squared_error(y_true, y_pred)
    mae = mean_absolute_error(y_true, y_pred)
    r2 = r2_score(y_true, y_pred)

    return rmse, mae, r2


def load_p2p_dataset(folder_path, input_var_names, target_var_name):
    """加载点对点数据。"""

    filepaths = glob.glob(f"{folder_path}/*.csv")

    X_list = []
    y_list = []
    for filepath in filepaths:
        df = pd.read_csv(filepath, header=0)
        X = df.loc[:, input_var_names]
        y = df.loc[:, target_var_name]
        X_list.append(X)
        y_list.append(y)

    X = np.concatenate(X_list, axis=0)
    y = np.concatenate(y_list, axis=0)

    return X, y


def load_s2p_dataset(folder_path, input_var_names, target_var_name, seq_length):
    """加载序列到点数据集。"""

    filepaths = glob.glob(f"{folder_path}/*.csv")
    
    X_seqs_list = []
    y_list = []
    for filepath in filepaths:
        df = pd.read_csv(filepath, header=0)
        X = df.loc[:, input_var_names]
        y = df.loc[:, target_var_name]

        X_padded = np.pad(X, pad_width=[(seq_length//2, seq_length//2), (0, 0)], mode="constant", constant_values=0)

        seqs = sliding_window_view(X_padded, window_shape=seq_length, axis=0)
        seqs = np.swapaxes(seqs, 1, 2)

        X_seqs_list.append(seqs)
        y_list.append(y)
    
    X_seqs = np.concatenate(X_seqs_list, axis=0, dtype=np.float32)
    y = np.concatenate(y_list, axis=0, dtype=np.float32)

    return X_seqs, y


def create_dataloaders(X_y_list, batch_size=64):
    """将包含特征和标签的元组列表批量转换为 PyTorch DataLoader 对象。

    Args:
        X_y_list (list[tuple]): 一个包含多个 (X, y) 元组的列表。其中 X 代表
            输入特征数据，y 代表对应的目标标签数据。
        batch_size (int, optional): 每个批次加载的样本数量。默认为 64。

    Returns:
        list[DataLoader]: 生成的 DataLoader 对象列表，与输入的 X_y_list 一一对应。
    """
    dataloaders = []
    
    for X, y in X_y_list:
        # 将输入的特征和标签统一转换为浮点型张量
        X_tensor = torch.FloatTensor(X)
        y_tensor = torch.FloatTensor(y)
        
        # 构建数据集并封装为 DataLoader
        dataset = TensorDataset(X_tensor, y_tensor)
        dataloader = DataLoader(dataset, batch_size=batch_size)
        
        dataloaders.append(dataloader)

    if len(dataloaders) == 1:
        return dataloaders[0]
    else:
        return dataloaders


def test(model, test_loader, device="cpu"):
    """测试/评估模型，返回预测结果与真实值之间的 RMSE、MAE 以及 R²。

    Args:
        model (nn.Module): 待评估的神经网络模型。
        test_loader (DataLoader): 测试数据的数据加载器。
        device (str): 运行设备 ('cpu' 或 'cuda')。默认值 'cpu'。

    Returns:
        tuple: 包含以下三个元素的元组：
            - rmse (float): 均方根误差 (Root Mean Squared Error)。
            - mae (float): 平均绝对误差 (Mean Absolute Error)。
            - r2 (float): 决定系数 (R-squared Score)。
            - y_pred (numpy.ndarray): 预测结果。
    """
    model.eval()
    
    all_preds = []
    all_targets = []
    
    with torch.no_grad():
        for inputs, targets in test_loader:
            inputs, targets = inputs.to(device), targets.to(device)
            
            outputs = model(inputs)
            
            # 收集预测值和真实值（确保转换到 CPU 并转为 NumPy 数组）
            all_preds.append(outputs.cpu().numpy())
            all_targets.append(targets.cpu().numpy())
    
    y_pred = np.concatenate(all_preds).flatten()
    y_true = np.concatenate(all_targets).flatten()
    
    # 计算各项评估指标
    rmse = root_mean_squared_error(y_true, y_pred)
    mae = mean_absolute_error(y_true, y_pred)
    r2 = r2_score(y_true, y_pred)
    
    return rmse, mae, r2, y_pred


def validate_model(model, val_loader, criterion, device='cpu'):
    """验证模型。"""
    model.eval()
    running_loss = 0.0
    total_samples = 0
    
    with torch.no_grad():
        for inputs, targets in val_loader:
            inputs, targets = inputs.to(device), targets.to(device)
            outputs = model(inputs)
            batch_loss = criterion(outputs, targets.unsqueeze(1))
            batch_size = inputs.size(0)
            running_loss += batch_loss.item() * batch_size
            total_samples += batch_size
            
    avg_loss = running_loss / total_samples
    
    return avg_loss


def train(model, train_loader, criterion, optimizer, epochs=500, device='cpu', val_loader=None, early_stopping=False, patience=10, min_delta=0.1, print_log=True):
    """执行模型训练的主循环，支持早停策略、损失记录及 CPU/GPU 加速。

    Args:
        model (nn.Module): 待训练的神经网络模型。
        train_loader (DataLoader): 训练数据的数据加载器。
        criterion (nn.Module): 损失函数（如 nn.MSELoss, nn.CrossEntropyLoss）。
        optimizer (optim.Optimizer): 优化器（如 optim.Adam, optim.SGD）。
        epochs (int, optional): 训练的总轮数。默认为 500。
        device (str, optional): 训练设备 ('cpu' 或 'cuda')。默认为 'cpu'。
        val_loader (DataLoader | None, optional): 验证数据的数据加载器。如果为 None，则不进行验证。默认为 None。
        early_stopping (bool, optional): 是否启用早停策略。默认为 False。
        patience (int, optional): 早停容忍的无改善周期数。仅在启用早停时生效。默认为 10。
        min_delta (float, optional): 早停判定为“有效改善”的最小损失下降阈值。仅在启用早停时生效。默认为 0.1。
        print_log (bool): 是否打印日志。默认为True。

    Returns:
        tuple: 
            - model (nn.Module): 训练结束后的模型（若触发早停，则返回历史最佳模型副本）。
            - train_loss_list (list): 每个 epoch 的平均训练损失列表。
            - valid_loss_list (list): 每个 epoch 的平均验证损失列表（如果没有提供验证集，则为空列表 []）。
    """
    # 【步骤1】将模型移动到指定计算设备 (CPU / CUDA)
    model.to(device)
    
    # 【步骤2】初始化用于记录训练和验证损失的列表
    train_loss_list = []
    valid_loss_list = []
    
    # 【步骤3】开始主训练循环
    monitor = _EarlyStoppingMonitor(patience=patience, min_delta=min_delta) # 初始化早停监视器
    for epoch in range(1, epochs + 1):
        # ==================== 阶段 A: 执行一轮训练 ====================
        model.train()  # 切换至训练模式（启用 Dropout 和 BatchNorm 的更新）
        running_loss = 0.0
        total_samples = 0
        
        for inputs, targets in train_loader:
            # 将当前批次的数据移至指定设备
            inputs, targets = inputs.to(device), targets.to(device)

            # 标准反向传播流程：清空梯度 -> 前向传播 -> 计算损失 -> 反向传播 -> 更新参数
            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, targets.unsqueeze(1))
            loss.backward()
            optimizer.step()

            
            # 累加加权损失以计算本轮平均损失
            batch_size = inputs.size(0)
            running_loss += loss.item() * batch_size
            total_samples += batch_size
        
        # 计算并记录本轮平均训练损失
        avg_train_loss = running_loss / total_samples
        train_loss_list.append(avg_train_loss)
        
        # ==================== 阶段 B: 评估验证集与早停检查 ====================
        if val_loader is not None:
            # 仅在提供了验证集时才进行评估（避免无意义的计算）
            avg_val_loss = validate_model(model, val_loader, criterion, device)
            valid_loss_list.append(avg_val_loss)
            
            # 打印包含训练和验证损失的日志
            if print_log and (epoch % 10 == 0):
                print(f"Epoch [{epoch:>8}/{epochs:<8}], 训练损失: {avg_train_loss:>8.4f}, 验证损失: {avg_val_loss:>8.4f}")
            
            # --- 早停机制判断 ---
            # 只有在启用了早停策略时才进行检查
            if early_stopping:
                monitor.update_status(model, avg_val_loss)  # 传入当前模型和验证损失
                
                # 如果触发了早停标志，立即终止训练并返回历史最佳模型
                if print_log and (monitor.early_stop):
                    print(f"触发早停！连续 {monitor.patience:>8} 个 Epoch 验证损失未改善 (最佳验证损失: {monitor.best_val_loss:>8.4f})")
                    return monitor.best_model, train_loss_list, valid_loss_list
        else:
            # 没有提供验证集时，仅打印训练损失日志
            if print_log and (epoch % 10 == 0):
                print(f"Epoch [{epoch:>8}/{epochs:<8}], 训练损失: {avg_train_loss:8.4f}")        
    
    # 【步骤4】正常完成所有 Epoch 的训练，统一返回三元组
    # 注意：即使没有验证集，valid_loss_list 也会作为空列表 [] 返回，确保外部解包不会报错
    return model, train_loss_list, valid_loss_list


class _EarlyStoppingMonitor:
    """实现早停（Early Stopping）策略的监控器。

    用于在模型训练过程中监控验证集损失，当验证损失在指定的容忍周期内不再显著改善时，
    自动触发停止信号并保存历史最佳模型副本。

    Attributes:
        patience (int): 容忍的连续无改善周期数。若在此期间损失未改善，则停止训练。
        min_delta (float): 判定为“有效改善”的最小损失下降阈值。
        best_model (nn.Module | None): 记录的训练过程中表现最佳的模型副本。
        best_val_loss (float): 历史最佳验证损失值，初始化为正无穷大。
        counter (int): 当前连续无改善周期的计数器。
        early_stop (bool): 早停触发标志位，达到条件后设为 True。
    """

    def __init__(self, patience=5, min_delta=0.01):
        """初始化早停监控器的超参数与内部状态。

        Args:
            patience (int, optional): 容忍的无改善周期数。默认为 5。
            min_delta (float, optional): 最小改善阈值，只有当损失下降超过此值时才视为改善。默认为 0.01。
        """
        self.patience = patience
        self.min_delta = min_delta
        self.best_model = None
        self.best_val_loss = float('inf')
        self.counter = 0
        self.early_stop = False

    def update_status(self, model, val_loss):
        """更新监控状态并判断是否需要触发早停。

        该方法应在每个 epoch 结束时调用，通过对比当前验证损失与历史最佳损失来决定是否更新最佳模型或增加无改善计数。

        Args:
            model (nn.Module): 当前正在训练的模型实例。
            val_loss (float): 当前 epoch 在验证集上的损失值。
        """
        if val_loss < self.best_val_loss - self.min_delta:
            # 如果当前损失有显著改善，更新最佳损失和最佳模型，并重置计数器
            self.best_val_loss = val_loss
            self.best_model = deepcopy(model)
            self.counter = 0
        else:
            # 否则，增加无改善计数器
            self.counter += 1
            # 如果连续无改善的周期数达到容忍上限，则触发早停
            if self.counter >= self.patience:
                self.early_stop = True


def random_downsample(X):
    """随机下采样"""
    n_samples = len(X)
    # 随机下采样50%的样本
    indices = np.random.choice(a=n_samples, size=int(0.5 * n_samples), replace=False)
    return X[indices]