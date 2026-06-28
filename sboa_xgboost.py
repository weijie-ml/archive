import os
import shap
import time
import numpy as np
import pandas as pd
from sboa import sboa
from functools import partial
import matplotlib.pyplot as plt
from xgboost import XGBRegressor
from utils import evaluate_xgb_model, random_downsample
from sklearn.model_selection import cross_val_score, KFold, cross_validate
from utils import load_p2p_dataset
from matplotlib import color_sequences
from sklearn.metrics import root_mean_squared_error, mean_absolute_error, r2_score

def xgb_objective(n_estimators, max_depth, learning_rate, X_train, y_train, random_state):
    """目标函数"""
    n_estimators = int(n_estimators)
    max_depth = int(max_depth)
    learning_rate = round(learning_rate, 2)

    model = XGBRegressor(
        n_estimators=n_estimators,
        max_depth=max_depth,
        learning_rate=learning_rate,
        random_state=random_state,
        n_jobs=-1
    )
    
    neg_score = cross_val_score(model, X_train, y_train, cv=5, scoring="neg_mean_squared_error", n_jobs=-1).mean()

    # SBOA minimizes the objective function
    return -neg_score


def optimization(pbounds, pop_size, max_iter, X_train, y_train, random_state):
    """超参数优化"""
    
    keys = []
    lower_bounds = []
    upper_bounds = []
    for k, v in pbounds.items():
        keys.append(k)
        lower_bounds.append(v[0])
        upper_bounds.append(v[1])
    
    wrapped_func = partial(xgb_objective, X_train=X_train, y_train=y_train, random_state=random_state)

    start_time = time.perf_counter()
    best_params, optim_curve = sboa(pop_size, max_iter, lower_bounds, upper_bounds, wrapped_func)
    end_time = time.perf_counter()

    _best_params = {}
    for idx, value in enumerate(best_params):
        _best_params[keys[idx]] = value

    minutes = (end_time - start_time) // 60
    seconds = (end_time - start_time) % 60
    print(f"[ SBOA Optimization ] Hyperparameter optimization required {minutes:>8.4f} min {seconds:>8.4f} s")

    return _best_params, optim_curve


if __name__ == "__main__":
    # 随机数种子
    random_state = 0


    # 实验参数
    plan = 1
    target_var_name = "KTH"

    var_names = ["GR", "KTH", "DEN", "CNCF", "PE", "DTC"]
    if plan == 1:
        input_var_names = var_names.copy()
        input_var_names.remove(target_var_name)
    else:
        input_var_names = var_names.copy()
        input_var_names.remove("DEN")
        input_var_names.remove("DTC")


    # SBOA参数
    pop_size = 25
    max_iter = 20


    # 超参数搜索范围
    pbounds = {
        "n_estimators": [1, 300],
        "max_depth": [1, 10],
        "learning_rate": [0.01, 1],
    }


    # 设置字体和字体大小
    plt.rcParams['font.size'] = 12 
    plt.rcParams["font.family"] = "Times New Roman" 


    # 变量颜色
    colors = {
        "GR": color_sequences["tab10"][0],
        "KTH": color_sequences["tab10"][1],
        "DEN": color_sequences["tab10"][2],
        "CNCF": color_sequences["tab10"][3],
        "PE": color_sequences["tab10"][4],
        "DTC": color_sequences["tab10"][5],
    }


    # 变量单位
    units = {
        "GR": "gAPI",
        "KTH": "gAPI",
        "DEN": "g/cm$^3$",
        "CNCF": "pu",
        "PE": "b/e",
        "DTC": "us/ft"
    }


    # X轴和Y轴的范围
    xlim_ylim_dict = {
        "GR": (0, 200),
        "KTH": (0, 200),
        "DEN": (1.5, 3.5),
        "CNCF": (0, 70),
        "PE": (0, 5),
        "DTC": (0, 200)
    }


    # 加载训练集和测试集
    X_train, y_train = load_p2p_dataset("train", input_var_names, target_var_name)
    X_test, y_test = load_p2p_dataset("test", input_var_names, target_var_name)
    

    # 超参数优化
    best_params, optim_curve = optimization(
        pbounds=pbounds,
        pop_size=pop_size,
        max_iter=max_iter,
        X_train=X_train,
        y_train=y_train,
        random_state=random_state
    )


    # 打印最佳超参数
    n_estimators = int(best_params["n_estimators"])
    max_depth = int(best_params["max_depth"])
    learning_rate = round(best_params["learning_rate"], 2)
    print(f"[ Best Params ] n_estimators: {n_estimators:>8}, max_depth: {max_depth:>8}, learning_rate: {learning_rate:>8}")


    # 保存优化过程曲线，对曲线做归一化操作，方便比较
    filepath = f"output/{plan}_optim_curves.csv"
    normalized_optim_curve = (optim_curve - optim_curve.min()) / (optim_curve.max() - optim_curve.min()) # 归一化，便于比较
    if os.path.exists(filepath):
        df = pd.read_csv(f"output/{plan}_optim_curves.csv")
        df[f"{target_var_name}"]=normalized_optim_curve
    else:
        df = pd.DataFrame({f"{target_var_name}":normalized_optim_curve})
        df.to_csv(f"output/{plan}_optim_curves.csv", index=False)
    df.to_csv(f"output/{plan}_optim_curves.csv", index=False)


    # 使用最优超参数训练模型
    model = XGBRegressor(
        n_estimators=n_estimators,
        max_depth=max_depth,
        learning_rate=learning_rate,
        random_state=random_state,
        n_jobs=-1
    )
    model.fit(X_train, y_train)


    # 交叉验证
    kf = KFold(n_splits=5, shuffle=True, random_state=random_state)
    cv_result = cross_validate(
        estimator=model,
        X=X_train,
        y=y_train,
        cv=kf,
        scoring=["neg_root_mean_squared_error", "neg_mean_absolute_error", "r2"]
    )
    
    rmse_scores = -cv_result['test_neg_root_mean_squared_error']
    mae_scores = -cv_result['test_neg_mean_absolute_error']
    r2_scores = cv_result['test_r2']

    rmse_mean, rmse_std = np.mean(rmse_scores), np.std(rmse_scores)
    mae_mean, mae_std = np.mean(mae_scores), np.std(mae_scores)
    r2_mean, r2_std = np.mean(r2_scores), np.std(r2_scores)

    print(f"[ Cross Validation RMSE ] Mean: {rmse_mean:>8.4f}, Std: {rmse_std:>8.4f}")
    print(f"[ Cross Validation MAE  ] Mean: {mae_mean:>8.4f}, Std: {mae_std:>8.4f}")
    print(f"[ Cross Validation R2   ] Mean: {r2_mean:>8.4f}, Std: {r2_std:>8.4f}")


    # 测试模型并保存结果
    y_pred = model.predict(X_test)
    df_pred = pd.DataFrame({"y_true": y_test, "y_pred": y_pred})
    df_pred.to_csv(f"output/test_results/{plan}_{target_var_name}.csv", index=False)


    # 打印模型在测试集上的评估指标
    rmse, mae, r2 = evaluate_xgb_model(y_test, y_pred)
    print(f"[ Evaluate Model ] RMSE: {rmse:>8.4f}, MAE: {mae:>8.4f}, R2: {r2:>8.4f}")


    # 绘制XGBoost特征重要性图
    plt.figure()
    feature_importances = model.feature_importances_
    indices = np.argsort(feature_importances)[::-1]
    sorted_feature_importances = feature_importances[indices]
    sorted_var_names = np.array(input_var_names)

    plt.bar(sorted_var_names, sorted_feature_importances, color=colors[target_var_name])
    plt.ylabel("Feature Importance", fontsize=14)
    plt.ylim(0, 1)
    plt.savefig(
        f"output/xgb_feature_importances/{plan}_{target_var_name}.tif",
        format="tiff",           
        dpi=300,            
        bbox_inches='tight',
    )
    
    
    # 绘制预测值与真实值的交会图
    plt.figure()
    points = np.column_stack((y_test, y_pred))
    points = random_downsample(points) # 随机下采样，提高绘图速度、避免overplotting
    plt.scatter(points[:, 0], points[:, 1], color=colors[target_var_name], edgecolors="k")
    plt.xlabel(f"{target_var_name} ({units[target_var_name]})", fontsize=14)
    plt.ylabel(f"Sythetic {target_var_name} ({units[target_var_name]})", fontsize=14)
    plt.xlim(xlim_ylim_dict[target_var_name][0], xlim_ylim_dict[target_var_name][1])
    plt.ylim(xlim_ylim_dict[target_var_name][0], xlim_ylim_dict[target_var_name][1])
    plt.plot([-100, 500], [-100, 500], linestyle="--", color="k")

    if target_var_name == "GR":
        plt.text(15, 175, f"RMSE: {rmse:.2f}, MAE: {mae:.2f}, $R^2$: {r2:.2f}", fontsize=14)
    if target_var_name == "KTH":
        plt.text(15, 175, f"RMSE: {rmse:.2f}, MAE: {mae:.2f}, $R^2$: {r2:.2f}", fontsize=14)
    if target_var_name == "DEN":
        plt.text(1.55, 3.25, f"RMSE: {rmse:.2f}, MAE: {mae:.2f}, $R^2$: {r2:.2f}", fontsize=14)
    if target_var_name == "CNCF":
        plt.text(5, 60, f"RMSE: {rmse:.2f}, MAE: {mae:.2f}, $R^2$: {r2:.2f}", fontsize=14)
    if target_var_name == "PE":
        plt.text(0.5, 4.5, f"RMSE: {rmse:.2f}, MAE: {mae:.2f}, $R^2$: {r2:.2f}", fontsize=14)
    if target_var_name == "DTC":
        plt.text(15, 175, f"RMSE: {rmse:.2f}, MAE: {mae:.2f}, $R^2$: {r2:.2f}", fontsize=14)

    plt.savefig(
        f"output/cross_plots/{plan}_{target_var_name}.tif",
        format="tiff",           
        dpi=300,            
        bbox_inches='tight',
    )


    # 绘制summary plot
    plt.figure()
    explainer = shap.TreeExplainer(model)
    shap_values = explainer(X_test)
    shap.summary_plot(shap_values, feature_names=input_var_names, plot_size=(5, 4), show=False, plot_type="violin")
    plt.xlabel("SHAP Value", fontsize=14, color="k")
    plt.savefig(
        f"output/summary_plots/{plan}_{target_var_name}.tif",
        format="tiff",           
        dpi=300,            
        bbox_inches='tight',
    )


    # 为每一个输入变量绘制dependence plot
    explainer = shap.TreeExplainer(model, feature_names=input_var_names)
    expl = explainer(X_test)
    for i in range(len(input_var_names)):
        shap.dependence_plot(input_var_names[i], expl.values, X_test, show=False, feature_names=input_var_names)
        plt.xlabel(f"{input_var_names[i]} ({units[input_var_names[i]]})")
        plt.ylabel(f"SHAP values for {target_var_name}")
        idx = shap.approximate_interactions(i, expl.values, X_test)[0]
        plt.gcf().axes[1].set_ylabel(f"{input_var_names[idx]} ({units[input_var_names[idx]]})")
        plt.savefig(f"output/dependence_plots/{plan}_{target_var_name}_{input_var_names[i]}.tif", format="tiff", dpi=300, bbox_inches="tight")
    
    
    # 显示所有图像
    plt.show()
    

