% main_run_simulation.m
% LASSO 回归仿真运行脚本
% 此脚本加载数据，运行 ISTA 和 FISTA 算法，并绘制对比结果

clc; clear; close all;

%% 1. 加载数据
if exist('LASSOproblem.mat', 'file')
    data = load('LASSOproblem.mat');
    fprintf('成功加载 LASSOproblem.mat\n');
    
    % 尝试从加载的数据中提取变量 A, b, x_true
    % 常见变量名可能是 A/X, b/y, x/x_true
    if isfield(data, 'A')
        A = data.A;
    elseif isfield(data, 'X')
        A = data.X;
    else
        % 尝试寻找最大的矩阵作为 A
        vars = fieldnames(data);
        maxSize = 0;
        for i = 1:length(vars)
            v = data.(vars{i});
            if ismatrix(v) && numel(v) > maxSize
                A = v;
                maxSize = numel(v);
            end
        end
    end
    
    [m, n] = size(A);
    
    if isfield(data, 'b')
        b = data.b;
    elseif isfield(data, 'y')
        b = data.y;
    else
         % 寻找长度为 m 的向量作为 b
         vars = fieldnames(data);
         for i = 1:length(vars)
             v = data.(vars{i});
             if isvector(v) && length(v) == m
                 b = v;
                 if size(b, 2) > size(b, 1), b = b'; end % 确保列向量
                 break;
             end
         end
    end
    
    if isfield(data, 'x_true')
        x_true = data.x_true;
    elseif isfield(data, 'x')
        x_true = data.x;
    elseif isfield(data, 'true_x')
        x_true = data.true_x;
    else
        % 寻找长度为 n 的向量作为 x_true (排除 b)
        vars = fieldnames(data);
        for i = 1:length(vars)
            v = data.(vars{i});
            if isvector(v) && length(v) == n
                % 简单的启发式：如果不是 b 或者 b 的长度不等于 n，那就可能是 x_true
                if ~exist('b', 'var') || length(b) ~= length(v) || norm(b-v(:)) > 1e-10
                    x_true = v;
                    if size(x_true, 2) > size(x_true, 1), x_true = x_true'; end
                    break;
                end
            end
        end
        if ~exist('x_true', 'var')
            x_true = zeros(n, 1); % 如果找不到，设为全0
            fprintf('警告：未找到真实信号 x_true，将在绘图中忽略。\n');
        end
    end
    
    if ~exist('A', 'var') || ~exist('b', 'var')
        error('无法从 LASSOproblem.mat 识别 A 或 b。请检查变量名。');
    end

else
    % 如果数据文件不存在，生成随机数据作为示例
    fprintf('未找到 LASSOproblem.mat，生成随机测试数据...\n');
    randn('state', 0); rand('state', 0);
    m = 200; n = 500;
    A = randn(m, n);
    x_true = zeros(n, 1);
    % 随机选择 5% 的非零元素
    p = randperm(n);
    k = round(0.05 * n);
    x_true(p(1:k)) = randn(k, 1);
    b = A * x_true + 0.01 * randn(m, 1); % 添加噪声
end

%% 2. 参数设置
lambda = 0.1 * max(abs(A'*b)); % 设置正则化参数
MaxIter = 1000;               % 最大迭代次数
smode = 1;                    % 1: 自适应步长 (更稳健), 0: 固定步长

% 计算 Lipschitz 常数 L (仅用于对比或固定步长参考，自适应模式下算法内部会自动调整)
% L = eigs(A'*A, 1); 

%% 3. 运行 ISTA 算法
fprintf('正在运行 ISTA 算法...\n');
tic;
% 检查是否存在 LASSOista 函数，如果不存在则使用内置简单实现
if exist('LASSOista', 'file')
    % LASSOista(X,y,lambda,iterN,smode)
    [x_ista, ~, history_ista] = LASSOista(A, b, lambda, MaxIter, smode); 
else
    % 简易 ISTA 实现
    L = eigs(A'*A, 1); 
    x = zeros(n, 1);
    history_ista = zeros(MaxIter, 1);
    for k = 1:MaxIter
        z = x - (1/L) * A' * (A*x - b);
        x = sign(z) .* max(abs(z) - lambda/L, 0);
        history_ista(k) = 0.5*norm(A*x - b)^2 + lambda*norm(x, 1);
    end
    x_ista = x;
end
t_ista = toc;
fprintf('ISTA 完成，耗时: %.4f 秒\n', t_ista);

%% 4. 运行 FISTA 算法
fprintf('正在运行 FISTA 算法...\n');
tic;
if exist('LASSOfista', 'file')
     % LASSOfista(X,y,lambda,iterN,smode)
    [x_fista, ~, history_fista] = LASSOfista(A, b, lambda, MaxIter, smode);
else
    % 简易 FISTA 实现
    L = eigs(A'*A, 1); 
    x = zeros(n, 1);
    y = x;
    t = 1;
    history_fista = zeros(MaxIter, 1);
    for k = 1:MaxIter
        x_old = x;
        z = y - (1/L) * A' * (A*y - b);
        x = sign(z) .* max(abs(z) - lambda/L, 0);
        t_new = (1 + sqrt(1 + 4*t^2)) / 2;
        y = x + ((t - 1) / t_new) * (x - x_old);
        t = t_new;
        history_fista(k) = 0.5*norm(A*x - b)^2 + lambda*norm(x, 1);
    end
    x_fista = x;
end
t_fista = toc;
fprintf('FISTA 完成，耗时: %.4f 秒\n', t_fista);

%% 5. 性能评估 (Accuracy & Prediction)
fprintf('\n================ 性能评估 ================\n');
fprintf('%-10s | %-10s | %-12s | %-12s | %-12s\n', 'Algorithm', 'Time(s)', 'Coeff MSE', 'Rel Error', 'Pred MSE');
fprintf('------------------------------------------------------------\n');

% 辅助函数：计算指标
calc_mse = @(x, x_ref) mean((x - x_ref).^2);
calc_rel_err = @(x, x_ref) norm(x - x_ref) / norm(x_ref);
calc_pred_mse = @(A, x, b) mean((A*x - b).^2);

% 5.1 ISTA 评估
mse_coeff_ista = 0; rel_err_ista = 0;
if exist('x_true', 'var') && any(x_true)
    mse_coeff_ista = calc_mse(x_ista, x_true);
    rel_err_ista = calc_rel_err(x_ista, x_true);
end
mse_pred_ista = calc_pred_mse(A, x_ista, b);

fprintf('%-10s | %-10.4f | %-12.4e | %-12.4e | %-12.4e\n', ...
    'ISTA', t_ista, mse_coeff_ista, rel_err_ista, mse_pred_ista);

% 5.2 FISTA 评估
mse_coeff_fista = 0; rel_err_fista = 0;
if exist('x_true', 'var') && any(x_true)
    mse_coeff_fista = calc_mse(x_fista, x_true);
    rel_err_fista = calc_rel_err(x_fista, x_true);
end
mse_pred_fista = calc_pred_mse(A, x_fista, b);

fprintf('%-10s | %-10.4f | %-12.4e | %-12.4e | %-12.4e\n', ...
    'FISTA', t_fista, mse_coeff_fista, rel_err_fista, mse_pred_fista);
fprintf('==========================================\n\n');

%% 6. 结果可视化
figure('Name', 'LASSO ISTA vs FISTA', 'Color', 'w');

% 6.1 目标函数收敛曲线对比
subplot(2,1,1);
semilogy(1:length(history_ista), history_ista, 'b-', 'LineWidth', 1.5, 'DisplayName', 'ISTA');
hold on;
semilogy(1:length(history_fista), history_fista, 'r--', 'LineWidth', 1.5, 'DisplayName', 'FISTA');
grid on;
xlabel('迭代次数 (Iterations)');
ylabel('目标函数值 (Objective Value)');
title('ISTA 与 FISTA 收敛速度对比');
legend('show');

% 6.2 恢复信号对比 (前100个样本)
subplot(2,1,2);
stem(x_true, 'k.', 'MarkerSize', 15, 'LineWidth', 1, 'DisplayName', 'Original');
hold on;
stem(x_ista, 'bo', 'MarkerSize', 6, 'LineWidth', 1, 'DisplayName', 'ISTA');
stem(x_fista, 'rx', 'MarkerSize', 6, 'LineWidth', 1, 'DisplayName', 'FISTA');
xlim([1, min(100, length(x_true))]); 
grid on;
xlabel('系数索引 (Index)');
ylabel('系数值 (Value)');
title('原始信号与恢复信号对比 (局部展示)');
legend('show');

% 保存 Figure 1
saveas(gcf, 'Figure1_Convergence.jpg');

% 新增：残差图 (Prediction Error)
figure('Name', 'Prediction Error Comparison', 'Color', 'w');
subplot(2,1,1);
plot(b, 'k', 'LineWidth', 1, 'DisplayName', 'Observed (b)');
hold on;
plot(A*x_ista, 'b--', 'LineWidth', 1, 'DisplayName', 'ISTA Pred');
plot(A*x_fista, 'r:', 'LineWidth', 1.5, 'DisplayName', 'FISTA Pred');
grid on;
title('观测值与预测值对比 (Observation vs Prediction)');
legend('show');
xlabel('样本索引 (Sample Index)'); 
ylabel('值 (Value)');
xlim([1, min(100, length(b))]); % 只显示前100个点以便观察

subplot(2,1,2);
plot(b - A*x_ista, 'b', 'DisplayName', 'ISTA Residual');
hold on;
plot(b - A*x_fista, 'r--', 'DisplayName', 'FISTA Residual');
grid on;
title('预测残差 (Residuals: b - Ax)');
legend('show');
xlabel('样本索引 (Sample Index)');
ylabel('残差 (Error)');

% 保存 Figure 2
saveas(gcf, 'Figure2_Prediction.jpg');

fprintf('仿真结束。请查看生成的图像。\n');
