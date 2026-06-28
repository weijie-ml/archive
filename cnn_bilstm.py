import numpy as np
import torch
import torch.nn as nn
from torch import optim
from utils import load_s2p_dataset, create_dataloaders, train, test, validate_model
from sklearn.model_selection import train_test_split
import pandas as pd
from copy import deepcopy
import time

# 定义CNN-BiLSTM模型
class CNN_BiLSTM(nn.Module):
    def __init__(self, input_size):
        super(CNN_BiLSTM, self).__init__()
        
        # 定义CNN部分
        self.conv = nn.Sequential(
            nn.Conv1d(input_size, 16, 3, 1, 1),
            nn.ReLU(),
            nn.Conv1d(16, 32, 3, 1, 1),
            nn.ReLU(),
        )
        
        # 定义BiLSTM部分
        self.lstm = nn.LSTM(input_size=32, hidden_size=32, num_layers=1, 
                            bidirectional=True, batch_first=True)
        
        # 定义全连接层
        self.fc = nn.Linear(32 * 2, 1)

    def forward(self, x):
        # 调整张量形状以适配CNN输入
        x = x.permute(0, 2, 1)

        # CNN部分
        x = self.conv(x)
        
        # 调整张量形状以适配LSTM输入
        x = x.permute(0, 2, 1)  # 将维度从 (batch_size, channels, seq_len) 转为 (batch_size, seq_len, channels)
        
        # BiLSTM部分
        lstm_out, _ = self.lstm(x)
        
        # 对所有隐藏向量加权求和
        out = lstm_out.mean(dim=1)
        
        # 全连接层
        out = self.fc(out)

        return out


if __name__ == "__main__":
    # 设置随机数种子
    random_state = 0
    torch.manual_seed(random_state)


    start_time = time.time()
    # 网格搜索
    best_model = None
    best_loss = np.inf
    best_params = []
    for bs in [32, 64, 128, 256, 512]:
        for lr in [0.001, 0.005, 0.01, 0.05, 0.1, 0.5, 1]:
            for optim_str in ["SGD", "Adam"]:
                # 实验参数
                plan = 2
                target_var_name = "DTC"

                var_names = ["GR", "KTH", "DEN", "CNCF", "PE", "DTC"]
                if plan == 1:
                    input_var_names = var_names.copy()
                    input_var_names.remove(target_var_name)
                else:
                    input_var_names = var_names.copy()
                    input_var_names.remove("DEN")
                    input_var_names.remove("DTC")


                # 加载训练集
                X_train, y_train = load_s2p_dataset("train", input_var_names, target_var_name, 15)


                # 数据标准化
                mean_train = np.mean(X_train, axis=(0, 1))
                std_train = np.std(X_train, axis=(0, 1))
                X_train_std = (X_train - mean_train) / std_train

                
                # 划分训练集和验证集
                X_train_std, X_val_std, y_train, y_val = train_test_split(X_train_std, y_train, test_size=0.2, random_state=random_state, shuffle=True)


                # 训练模型
                batch_size = bs
                learning_rate = lr
                model = CNN_BiLSTM(len(input_var_names))
                if optim_str == "Adam":
                    optimizer = optim.Adam(model.parameters(), learning_rate)
                if optim_str == "SGD":
                    optimizer = optim.SGD(model.parameters(), learning_rate)
                criterion = nn.MSELoss()

                train_loader, val_loader = create_dataloaders([(X_train_std, y_train), (X_val_std, y_val)], batch_size)

                model, _, _ = train(
                    model=model,
                    train_loader=train_loader,
                    criterion=criterion,
                    optimizer=optimizer,
                    epochs=500,
                    early_stopping=True,
                    val_loader=val_loader,
                    patience=10,
                    min_delta=0.001
                )

                if model is None:
                    print(f"训练失败! batch_size: {bs:>8}, learning_rate: {lr:>8.4f}, optimizer: {optim_str:>8}")
                    continue

                val_loss = validate_model(model, val_loader, criterion)

                if val_loss <= best_loss:
                    best_loss = val_loss
                    best_model = deepcopy(model)
                    
                    best_params.clear()
                    best_params.append(bs)
                    best_params.append(learning_rate)
                    best_params.append(optim_str)

    end_time = time.time()
    seconds = end_time - start_time
    print(f"[ Grid Search ] {seconds//60:>8.4f} min {seconds%60:>8.4f} s")


    # 测试模型
    X_test, y_test = load_s2p_dataset("test", input_var_names, target_var_name, 15)
    X_test_std = (X_test - mean_train) / std_train
    test_loader = create_dataloaders([(X_test_std, y_test)], best_params[0])
    rmse, mae, r2, y_pred = test(best_model, test_loader)
    print(f"[ Best Params ] Batch Size: {best_params[0]:>8}, Learning Rate: {best_params[1]:>8}, Optim: {best_params[2]:>8}")
    print(f"[ Model Testing ] RMSE: {rmse:>8.4f}, MAE: {mae:>8.4f}, R2: {r2:>8.4f}")


    # 保存结果
    df = pd.DataFrame({"y_test": y_test, "y_pred": y_pred})
    df.to_csv(f"output/test_results/{plan}_{target_var_name}_cnn_bilstm.csv", index=False)
