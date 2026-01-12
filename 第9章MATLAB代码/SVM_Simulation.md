# 支持向量机 (SVM) 仿真报告

## 1. 问题描述

**支持向量机 (Support Vector Machine, SVM)** 是一种用于分类问题的强大监督学习算法。其核心思想是寻找一个超平面 (Hyperplane)，将不同类别的样本分隔开，并且使得两侧最近的样本点（即支撑向量）到超平面的距离（即间隔，Margin）最大化。

本仿真包含两种情况（三维数据）：
1.  **线性可分 (Linearly Separable)**：在三维空间中存在一个二维平面能将两类样本完全分开。对应硬间隔 (Hard Margin) SVM。
2.  **线性不可分 (Non-Linearly Separable)**：样本存在重叠，无法被平面完全分开。对应软间隔 (Soft Margin) SVM，需要引入松弛变量和惩罚参数 $C$。

## 2. 算法原理

### 2.1 原始问题 (Primal Problem)

对于二分类问题，给定数据集 $\{(x_i, y_i)\}_{i=1}^N$，其中 $x_i \in \mathbb{R}^3, y_i \in \{-1, +1\}$。超平面方程为 $w^T x + b = 0$，其中 $w \in \mathbb{R}^3$。

**硬间隔模型**：
$$
\begin{aligned}
\min_{w, b} \quad & \frac{1}{2} \|w\|^2 \\
\text{s.t.} \quad & y_i(w^T x_i + b) \ge 1, \quad i=1,\dots,N
\end{aligned}
$$

**软间隔模型 (引入松弛变量 $\xi$)**：
$$
\begin{aligned}
\min_{w, b, \xi} \quad & \frac{1}{2} \|w\|^2 + C \sum_{i=1}^N \xi_i \\
\text{s.t.} \quad & y_i(w^T x_i + b) \ge 1 - \xi_i, \quad i=1,\dots,N \\
& \xi_i \ge 0, \quad i=1,\dots,N
\end{aligned}
$$

### 2.2 对偶问题 (Dual Problem)

通过拉格朗日乘子法，将原始问题转化为对偶问题求解。算法形式与二维情况相同，因为对偶问题仅依赖于内积 $x_i^T x_j$。

**硬间隔对偶问题**：
$$
\begin{aligned}
\min_{\lambda} \quad & \frac{1}{2} \sum_{i=1}^N \sum_{j=1}^N \lambda_i \lambda_j y_i y_j x_i^T x_j - \sum_{i=1}^N \lambda_i \\
\text{s.t.} \quad & \sum_{i=1}^N \lambda_i y_i = 0 \\
& \lambda_i \ge 0, \quad i=1,\dots,N
\end{aligned}
$$

**软间隔对偶问题**：
形式与硬间隔相同，唯一的区别是约束条件变为 $0 \le \lambda_i \le C$。

### 2.3 求解算法 (原对偶内点法 / Newton Method)

本仿真采用基于 **原对偶内点法 (Primal-Dual Interior Point Method)** 的思想求解对偶问题。具体通过定义残差向量 $r(\lambda, \nu)$，利用牛顿法迭代更新对偶变量 $\lambda$ 和等式约束乘子 $\nu$。

核心迭代步骤：
1.  构造 KKT 条件的残差函数。
2.  计算 Hesse 矩阵和梯度。
3.  求解牛顿方向 $d\lambda, d\nu$。
4.  利用回溯线搜索 (Backtracking Line Search) 更新变量。

## 3. 实现方法

仿真包含三个主要文件：
1.  **`chap9_3_seperatedSVM.m`**: 求解线性可分 SVM。
2.  **`chap9_3_nonseparatedSVM.m`**: 求解线性不可分 SVM。
3.  **`SVM_Simulation_Script.m`**: 主脚本，用于生成 3D 数据、调用求解函数并可视化结果。

**可视化内容 (3D)**：
*   **训练样本点**：三维散点图，两类样本分别用红色/蓝色标记。
*   **分离超平面**：绘制 $w_1 x_1 + w_2 x_2 + w_3 x_3 + b = 0$ 定义的二维平面（灰色透明面）。
*   **间隔边界**：绘制 $w^T x + b = \pm 1$ 定义的两个平行平面的网格线。
*   **支撑向量**：圈出 $\lambda_i > 0$ 对应的样本点。

## 4. 仿真结果

运行脚本后将展示多个 3D 图形窗口：

### 结果 1: 线性可分情况 (Hard Margin)
*   两类 3D 点云被一个平面完全分开。
*   支撑向量分布在两个间隔边界平面上。

### 结果 2: 线性不可分情况 (Soft Margin)

我们对比了不同惩罚参数 $C$ ($C=1, 10, 100$) 下的平面分割情况：

*   **$C=1$ (强正则化)**：
    *   对误分类的惩罚较小，模型更倾向于拥有**更宽的间隔 (Larger Margin)**。
    *   容忍更多的样本点进入间隔内或被误分类。
    *   决策边界更加平滑，泛化能力可能更强。

*   **$C=10$ (中等正则化)**：
    *   在最大化间隔和最小化误分类之间取得平衡。
    *   间隔宽度适中。

*   **$C=100$ (弱正则化)**：
    *   对误分类的惩罚很大，模型试图**让所有样本都分类正确**。
    *   间隔会变得很窄 (Narrow Margin)，因为模型受个别离群点（Outliers）的影响较大。
    *   决策边界对噪声敏感，容易发生过拟合。

通过观察这三组结果，可以直观地理解 bias-variance trade-off (偏差-方差权衡)。

## 5. 代码结构说明

### 表 6 支持向量机仿真代码结构表

| 函数名 | 功能说明 | 备注 |
| :--- | :--- | :--- |
| `chap9_3_seperatedSVM.m` | 实现硬间隔逻辑 | 此时 $C \to \infty$ |
| `chap9_3_nonseparatedSVM.m` | 实现软间隔逻辑 | 接受外部参数 $C$ 以控制模型对噪声的容忍度 |
| `SVM_Simulation_Script.m` | 主入口 | 程序主入口 |