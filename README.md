# 弗兰克赫兹仿真数据的机器学习分析

做弗兰克赫兹实验时，通常要先找出电流曲线上的几个谷，再用谷间距估计激发电位。我想看看，采样点少到漏掉一个谷时，直接用整条曲线做回归，误差能小多少？

这里放的是这次课程作业用的代码和数据。144 条曲线都由改编的 [MintApps](https://mintapps.org/html/mint-franckhertz.html) 教学模型生成。程序沿用汞的单激发通道，把激发阈值改为 9–14 eV 范围内的可调参数。图中的电流是每帧平均检出的电子数，没有做安培标定。

## 结果

171 个采样点、不额外加噪声时，从线性拟合结果中减去训练集上估出的偏差（约 0.451 V），平均绝对误差就从 0.448 V 降到了 0.039 V。同一组曲线上，ExtraTrees 的误差是 0.061 V。

换成 35 个点、10% 噪声，校正前后的误差分别是 1.776 V 和 1.772 V，几乎没变。可以在 [预测记录](predictions.csv) 里找这条观测（`curve_id=126, samples=35, noise_fraction=0.1, repeat=0`）。程序从 30 V 直接找到了 52.5 V 的谷，中间漏了一个。这条曲线的设定值是 9.928 V，校正拟合得到 12.227 V，ExtraTrees 得到 9.903 V。

![不同采样密度和噪声下的平均绝对误差](02_error_comparison.png)

[完整结果](results.csv) 里每个条件有 180 条记录，来自同一批 36 条测试曲线，每条重复 5 次。噪声百分比指附加高斯噪声的标准差占原曲线极差的比例。零附加噪声时，同一条曲线的 5 次观测相同。

## 复现

用 Python 3.12，在仓库根目录运行以下命令。已有的 curves.json 可以直接用，重新训练和画图会覆盖同名结果文件。

```sh
python -m pip install -r requirements.txt
python test_baseline.py
python compare.py
```

要从电子运动仿真开始，先安装 Node.js，在运行 compare.py 之前执行 `node generate.cjs`。

- [基础曲线](base_curves.csv) 和 [参数表](parameters_and_splits.csv) 按曲线编号对应。训练、验证和测试分别用了 86、22 和 36 条曲线。
- [observations.npz](observations.npz) 保存训练特征和测试观测。[manifest.json](manifest.json) 记录运行环境、随机种子及拟合参数。
- 原仿真由 Thomas Kippenberg 编写。改动见 [来源说明](SOURCE_AND_CHANGES.txt)，源码许可见 [GPL v3](COPYING.txt)。

