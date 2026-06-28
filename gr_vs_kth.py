import glob
import pandas as pd
from utils import random_downsample
import matplotlib.pyplot as plt

# 读取测试集数据
var_names = ["GR", "KTH", "DEN", "CNCF", "PE", "DTC"]

filepaths = glob.glob(f"test/*.csv")

df_list = []
for filepath in filepaths:
    df = pd.read_csv(filepath, header=0)
    df.loc[:, var_names]
    df_list.append(df)
df_total = pd.concat(df_list, axis=0)

points = df_total.loc[:, ["GR", "KTH"]].to_numpy()
points = random_downsample(points) # 随机下采样，提高绘图速度，避免overplotting


# 绘图
plt.scatter(points[:, 0], points[:, 1], c="r", edgecolors="k")
plt.xlabel("GR (gAPI)")
plt.ylabel("KTH (gAPI)")
plt.xlim(0, 200)
plt.ylim(0, 200)
plt.savefig(
    f"output/cross_plots/gr_vs_kth.tif",
    format="tiff",           
    dpi=300,            
    bbox_inches='tight',
)
plt.show()

