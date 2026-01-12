% run_l1_trend_filtering_nasdaq.m
% 纳斯达克 100 (Nasdaq 100) 指数的 L1 趋势过滤仿真

%% 1. 环境初始化
% 自动寻找 CVX 根目录并配置环境
current_path = fileparts(mfilename('fullpath'));
cvx_root = '';
temp_path = current_path;
for i = 1:5 
    if exist(fullfile(temp_path, 'cvx_setup.m'), 'file')
        cvx_root = temp_path;
        break;
    end
    temp_path = fileparts(temp_path);
end

if isempty(cvx_root)
    warning('未自动找到 CVX 根目录。');
else
    disp(['发现 CVX 根目录: ' cvx_root]);
    % 尝试运行启动脚本，如果之前已经修复过，cvx_startup 就足够了
    % 如果是第一次运行此脚本且之前未修复，可能仍需 setup
    try
        run(fullfile(cvx_root, 'cvx_startup.m'));
    catch
        disp('cvx_startup 失败，尝试运行 cvx_setup...');
        run(fullfile(cvx_root, 'cvx_setup.m'));
    end
end

%% 2. 数据准备：纳斯达克 100
disp('正在准备纳斯达克 100 数据...');

% 尝试读取 nasdaq100.txt/csv，如果没有则生成模拟数据
% Nasdaq 100 通常波动性比 S&P 500 更大，且具有显著的增长趋势
data_file = 'nasdaq100.txt';
if exist(data_file, 'file')
    % 用户指定文件格式：提取第一个空格与第二个空格之间的数据（即第二列）
    fid = fopen(data_file, 'r');
    if fid == -1
        error(['无法打开文件: ' data_file]);
    end
    
    try
        % textscan 格式说明:
        % %*s    : 跳过第一个字符串（第一个空格前的内容）
        % %f     : 读取浮点数（第一个空格与第二个空格之间的内容）
        % %*[^\n]: 跳过该行剩余所有内容直到换行符
        data_scan = textscan(fid, '%*s %f %*[^\n]');
        y = data_scan{1};
    catch ME
        fclose(fid);
        rethrow(ME);
    end
    fclose(fid);
    
    % 简单的预处理和验证
    if isempty(y)
        error('未能按指定格式（第二列数据）从文件中读取到有效数据，请检查文件内容。');
    end
    
    % 确保是列向量
    y = y(:);
    
    % L1 趋势过滤通常应用于对数价格。

    
    disp(['已成功解析文件: ' data_file]);
    disp(['数据点数量: ' num2str(length(y))]);
else
    disp('未找到 nasdaq100.txt，生成模拟的纳斯达克 100 走势数据...');
    
    % 模拟参数：几何布朗运动 (Geometric Brownian Motion)
    rng(42); % 固定随机种子以复现结果
    n = 1000; % 模拟 1000 个交易日（约 4 年）
    
    % 假设参数
    mu = 0.0005; % 日收益率期望 (年化约 12%)
    sigma = 0.015; % 日波动率 (年化约 24%，比 S&P500 高)
    
    % 生成对数价格
    % Log Price(t) = Log Price(t-1) + (mu - 0.5*sigma^2) + sigma * epsilon
    dt = 1;
    innovation = randn(n, 1);
    daily_log_returns = (mu - 0.5 * sigma^2) * dt + sigma * sqrt(dt) * innovation;
    
    % 加上一些人为的"崩盘"或"反弹"以测试趋势过滤效果 (模拟科技股泡沫破裂或反弹)
    % 在第 600-700 天加入一段下跌趋势
    daily_log_returns(600:700) = daily_log_returns(600:700) - 0.002; 
    
    y = cumsum(daily_log_returns);
    % 从一个基准值开始 (e.g., log(1000))
    y = y + log(1000);
end

n = length(y);

%% 3. L1 趋势过滤算法 (多 Lambda 循环与保存)
disp('开始多 Lambda 仿真...');

% 构造二阶差分矩阵 D (固定不变)
e = ones(n,1);
D = spdiags([e -2*e e], 0:2, n-2, n);

% 设置不同的正则化参数 Lambda 列表
lambda_values = [1, 1000, 5000]; 

for i = 1:length(lambda_values)
    lambda = lambda_values(i);
    disp(['正在处理 Lambda = ' num2str(lambda) ' ...']);

    try
        cvx_begin quiet
            variable x(n)
            minimize( 0.5*sum_square(y-x) + lambda*norm(D*x,1) )
        cvx_end
    catch ME
        warning(['Lambda = ' num2str(lambda) ' 求解失败，跳过。']);
        continue;
    end
    
    %% 结果可视化与保存
    % 创建一个新的图窗
    hFig = figure('Name', ['Nasdaq 100 (Lambda=' num2str(lambda) ')'], 'NumberTitle', 'off');
    
    % 只绘制原始数据和趋势线，不绘制噪声/残差
    plot(1:n, y, 'Color', [0.7 0.7 0.7], 'LineWidth', 0.5, 'DisplayName', '原始数据 (Log Price)'); hold on;
    plot(1:n, x, 'b-', 'LineWidth', 2.0, 'DisplayName', ['L1 趋势 (\lambda=' num2str(lambda) ')']); hold off;
    
    title(['Nasdaq 100 Trend Analysis (\lambda = ' num2str(lambda) ')']);
    ylabel('Log Price');
    xlabel('Trading Days');
    legend('Location', 'best');
    grid on;
    
    % 保存图像
    save_filename = ['Nasdaq_L1_Trend_Lambda_' num2str(lambda) '.png'];
    save_path = fullfile(pwd, save_filename);
    
    print(hFig, save_path, '-dpng', '-r300'); 
    disp(['  > 图像已保存至: ' save_filename]);
    
    % 可选：如果你希望运行完自动关闭图片，取消下面注释
    % close(hFig);
end

disp('所有 Lambda 仿真完成。');