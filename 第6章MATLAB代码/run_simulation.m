%% 1. 加载数据
clear; clc;
load('Li6_2LogicRegressData.mat'); 
% 假设数据加载后变量名为 X 和 y (或者 x_data/y_data，请根据实际mat文件调整)
% 如果 loaded 变量是 X 和 y:
% X 的维度应该是 [特征数 x 样本数]
% y 的维度应该是 [1 x 样本数]

%% 2. 运行固定步长梯度下降
alpha_fixed = 0.1; % 设定经验步长
fprintf('开始运行: 固定步长梯度下降...\n');
[theta_fix, loss_fix, loss_hist_fix] = fixedStepGradLogic(X, y, alpha_fixed);
fprintf('固定步长 Loss: %.4f\n\n', loss_fix);

%% 3. 运行精确线搜索梯度下降
fprintf('开始运行: 精确线搜索梯度下降...\n');
[theta_els, loss_els, time_els, loss_hist_els] = exactLineSearchGradLogic(X, y);
fprintf('精确线搜索 Loss: %.4f, 耗时: %.4f 秒\n\n', loss_els, time_els);

%% 4. 运行共轭梯度法
fprintf('开始运行: 共轭梯度法...\n');
[theta_cg, loss_cg, time_cg, loss_hist_cg] = exactLSConjugateGradLogic(X, y);
fprintf('共轭梯度 Loss: %.4f, 耗时: %.4f 秒\n\n', loss_cg, time_cg);

%% 5. 结果可视化：Loss 收敛曲线 (Log Scale)
figure('Name', 'Loss Convergence (Log Scale)', 'NumberTitle', 'off');

% 使用对数-对数坐标 (loglog) 或者 半对数X坐标 (semilogx) 
% 因为共轭梯度迭代次数极少，而固定步长迭代次数极多，线性坐标会导致前者被压缩在左边。
% 这里我们使用 X 轴对数坐标来拉伸低迭代次数区域的显示。

% 为了在对数轴上显示 0 (初始点)，我们将 x 轴数据 + 1
semilogx(1:length(loss_hist_fix), loss_hist_fix, 'r-', 'LineWidth', 1.5, 'DisplayName', 'Fixed Step');
hold on;
semilogx(1:length(loss_hist_els), loss_hist_els, 'g-', 'LineWidth', 1.5, 'DisplayName', 'Exact Line Search');
semilogx(1:length(loss_hist_cg), loss_hist_cg, 'b.-', 'LineWidth', 1.0, 'MarkerSize', 8, 'DisplayName', 'Conjugate Gradient');
hold off;

title('Loss Convergence (Log Scale X-Axis)');
xlabel('Iteration (+1)');
ylabel('Loss Value');
legend('show');
grid on;
axis tight;

% 保存第一张图片
saveas(gcf, 'Loss_Convergence_Log.png');
fprintf('Loss收敛曲线(对数坐标)已保存为 Loss_Convergence_Log.png\n');

%% 5.1 结果可视化：前20次迭代 (Linear Scale)
figure('Name', 'Early Iterations Detail', 'NumberTitle', 'off');

% 再画一个局部放大图或者线性图，对比前 20 次迭代（如果算法都至少跑了这么多）
max_iter_zoom = min(20, max([length(loss_hist_fix), length(loss_hist_els), length(loss_hist_cg)]));
plot(0:max_iter_zoom-1, loss_hist_fix(1:max_iter_zoom), 'r-', 'LineWidth', 1.5, 'DisplayName', 'Fixed Step');
hold on;
if length(loss_hist_els) >= max_iter_zoom
    plot(0:max_iter_zoom-1, loss_hist_els(1:max_iter_zoom), 'g-', 'LineWidth', 1.5, 'DisplayName', 'Exact LS');
else
    plot(0:length(loss_hist_els)-1, loss_hist_els, 'g-', 'LineWidth', 1.5, 'DisplayName', 'Exact LS');
end

if length(loss_hist_cg) >= max_iter_zoom
    plot(0:max_iter_zoom-1, loss_hist_cg(1:max_iter_zoom), 'b.-', 'LineWidth', 1.0, 'MarkerSize', 10, 'DisplayName', 'Conjugate Grad');
else
    plot(0:length(loss_hist_cg)-1, loss_hist_cg, 'b.-', 'LineWidth', 1.0, 'MarkerSize', 10, 'DisplayName', 'Conjugate Grad');
end
hold off;
title('Early Iterations Detail (Linear Scale)');
xlabel('Iteration');
ylabel('Loss');
grid on;

% 保存第二张图片
saveas(gcf, 'Loss_Convergence_Linear.png');
fprintf('Loss收敛曲线(早期迭代)已保存为 Loss_Convergence_Linear.png\n');

%% 6. 结果可视化：分类决策边界 (Decision Boundary)
figure('Name', 'Decision Boundary', 'NumberTitle', 'off');

% 获取样本特征数（不包括截距项）
[n_features, n_samples] = size(X); 
% 注意：代码中的 X 通常在计算前才加第一行1，但原始加载的 X 可能是 n x N
% 我们需要确认 X 是否已经包含了截距项。根据之前的代码逻辑：
% [n,N]=size(X); X=[ones(1,N);X];
% 说明原始的 X 变量是不含截距项的。

% 绘制样本点
% 找到两类样本的索引
pos = find(y == 1);
neg = find(y == 0);

% 假设主要有两个特征方便画图 (取 X 的第1行和第2行)
if n_features == 2
    plot(X(1, pos), X(2, pos), 'k+', 'LineWidth', 2, 'MarkerSize', 7, 'DisplayName', 'Class 1');
    hold on;
    plot(X(1, neg), X(2, neg), 'ko', 'MarkerFaceColor', 'y', 'MarkerSize', 7, 'DisplayName', 'Class 0');
    
    % 决策边界方程: theta0 + theta1*x1 + theta2*x2 = 0
    % => x2 = -(theta0 + theta1*x1) / theta2
    
    % 定义 x1 的绘图范围
    plot_x = [min(X(1,:))-1,  max(X(1,:))+1];
    
    % 计算三种算法的决策边界 y 值
    % Fixed Step
    plot_y_fix = (-theta_fix(1) - theta_fix(2).*plot_x) / theta_fix(3);
    
    % Exact Line Search
    plot_y_els = (-theta_els(1) - theta_els(2).*plot_x) / theta_els(3);
    
    % Conjugate Gradient
    plot_y_cg = (-theta_cg(1) - theta_cg(2).*plot_x) / theta_cg(3);
    
    % 绘制边界线
    plot(plot_x, plot_y_fix, 'r-', 'LineWidth', 1, 'DisplayName', 'Boundary (Fixed Step)');
    plot(plot_x, plot_y_els, 'g--', 'LineWidth', 1, 'DisplayName', 'Boundary (Exact LS)');
    plot(plot_x, plot_y_cg, 'b-.', 'LineWidth', 2, 'DisplayName', 'Boundary (Conj Grad)');
    
    title('Classification Decision Boundaries');
    xlabel('Feature 1');
    ylabel('Feature 2');
    legend('show');
    axis([min(X(1,:))-1, max(X(1,:))+1, min(X(2,:))-1, max(X(2,:))+1]); % 限制坐标轴范围避免线画太远
    hold off;
elseif n_features == 3
    % 3D 绘图
    plot3(X(1, pos), X(2, pos), X(3, pos), 'k+', 'LineWidth', 2, 'MarkerSize', 7, 'DisplayName', 'Class 1');
    hold on;
    plot3(X(1, neg), X(2, neg), X(3, neg), 'ko', 'MarkerFaceColor', 'y', 'MarkerSize', 7, 'DisplayName', 'Class 0');
    
    % 决策平面方程: theta0 + theta1*x1 + theta2*x2 + theta3*x3 = 0
    % => x3 = -(theta0 + theta1*x1 + theta2*x2) / theta3
    
    % 定义 x1, x2 的网格范围
    [grid_x1, grid_x2] = meshgrid( ...
        linspace(min(X(1,:)), max(X(1,:)), 20), ...
        linspace(min(X(2,:)), max(X(2,:)), 20) ...
    );
    
    % 计算三个超平面的 Z 值
    % 1. Fixed Step
    grid_z_fix = -(theta_fix(1) + theta_fix(2).*grid_x1 + theta_fix(3).*grid_x2) / theta_fix(4);
    
    % 2. Exact Line Search
    grid_z_els = -(theta_els(1) + theta_els(2).*grid_x1 + theta_els(3).*grid_x2) / theta_els(4);

    % 3. Conjugate Gradient
    grid_z_cg = -(theta_cg(1) + theta_cg(2).*grid_x1 + theta_cg(3).*grid_x2) / theta_cg(4);
    
    % 绘制三个超平面，为了区分重叠，采用不同的渲染方式
    
    % 1. Fixed Step (红色): 使用稀疏的网格线表示
    % 为了让网格稀疏一点，我们下采样一下
    step_fix = 2; % 每隔一个点画一条线
    m1 = mesh(grid_x1(1:step_fix:end, 1:step_fix:end), ...
              grid_x2(1:step_fix:end, 1:step_fix:end), ...
              grid_z_fix(1:step_fix:end, 1:step_fix:end), ...
              'EdgeColor', 'r', 'FaceColor', 'none', 'LineWidth', 0.5, 'DisplayName', 'Plane (Fixed Step)');
    hold on;
    
    % 2. Exact LS (绿色): 使用原本密度的网格线
    m2 = mesh(grid_x1, grid_x2, grid_z_els, ...
              'EdgeColor', 'g', 'FaceColor', 'none', 'LineWidth', 0.5, 'DisplayName', 'Plane (Exact LS)');
    
    % 3. Conjugate Gradient (蓝色): 使用半透明实心面，代表最终的最佳模型
    s3 = surf(grid_x1, grid_x2, grid_z_cg, ...
              'FaceAlpha', 0.3, 'EdgeColor', 'none', 'FaceColor', 'b', 'DisplayName', 'Plane (Conj Grad)');
    
    title('3D Classification Decision Boundaries Comparison');
    xlabel('Feature 1');
    ylabel('Feature 2');
    zlabel('Feature 3');
    legend([m1, m2, s3], 'Fixed Step (Mesh)', 'Exact LS (Mesh)', 'Conj Grad (Surface)', 'Location', 'best');
    grid on;
    view(3); % 设置为 3D 视角
    
    % 增强美观性：加光照
    camlight; lighting gouraud;
    
    hold off;
else
    fprintf('特征维度不为 2 或 3，无法绘制直观的决策边界图。\n');
end

% 保存图片
saveas(gcf, 'Classification_Boundary.png');
fprintf('分类决策边界图已保存为 Classification_Boundary.png\n');

fprintf('可视化图表已生成。\n');

%% 7. 输出所有算法的最终模型表达式
fprintf('\n===================================================\n');
fprintf('               最终模型参数及表达式汇总               \n');
fprintf('===================================================\n');
fprintf('通用预测公式: P(y=1|x) = 1 / (1 + exp(-z))\n');
fprintf('其中 z = theta0 + theta1*x1 + ...\n\n');

% --- 1. 固定步长梯度下降 ---
fprintf('---------------------------------------------------\n');
fprintf('[1] 固定步长梯度下降 (Fixed Step Gradient Descent)\n');
fprintf('---------------------------------------------------\n');
fprintf('Theta 向量 (迭代次数: %d, Loss: %.4f):\n', length(loss_hist_fix)-1, loss_fix);
disp(theta_fix);

intercept = theta_fix(1);
weights = theta_fix(2:end);
fprintf('表达式 z = %.4f', intercept);
for i = 1:length(weights)
    if weights(i) >= 0
        fprintf(' + %.4f*x%d', weights(i), i);
    else
        fprintf(' - %.4f*x%d', abs(weights(i)), i);
    end
end
fprintf('\n\n');

% --- 2. 精确线搜索梯度下降 ---
fprintf('---------------------------------------------------\n');
fprintf('[2] 精确线搜索梯度下降 (Exact Line Search GD)\n');
fprintf('---------------------------------------------------\n');
fprintf('Theta 向量 (迭代次数: %d, Loss: %.4f):\n', length(loss_hist_els)-1, loss_els);
disp(theta_els);

intercept = theta_els(1);
weights = theta_els(2:end);
fprintf('表达式 z = %.4f', intercept);
for i = 1:length(weights)
    if weights(i) >= 0
        fprintf(' + %.4f*x%d', weights(i), i);
    else
        fprintf(' - %.4f*x%d', abs(weights(i)), i);
    end
end
fprintf('\n\n');

% --- 3. 共轭梯度法 ---
fprintf('---------------------------------------------------\n');
fprintf('[3] 共轭梯度法 (Conjugate Gradient)\n');
fprintf('---------------------------------------------------\n');
fprintf('Theta 向量 (迭代次数: %d, Loss: %.4f):\n', length(loss_hist_cg)-1, loss_cg);
disp(theta_cg);

intercept = theta_cg(1);
weights = theta_cg(2:end);
fprintf('表达式 z = %.4f', intercept);
for i = 1:length(weights)
    if weights(i) >= 0
        fprintf(' + %.4f*x%d', weights(i), i);
    else
        fprintf(' - %.4f*x%d', abs(weights(i)), i);
    end
end
fprintf('\n\n');
