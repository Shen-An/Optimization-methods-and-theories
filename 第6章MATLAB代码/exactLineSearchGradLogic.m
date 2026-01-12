function [theta_op,Loss,time,Loss_history]=exactLineSearchGradLogic(X,y)
%%这个函数的功能是用精确线搜索梯度下降法估计逻辑回归模型的参数
%%输入参数: X--解释变量的样本数据，每一列代表一个样本
%%         y--被解释变量的样本数据，为一维行向量，取0或1，与X中的数据一一对应
%%输出参数：theta_op--模型参数的估计值，Loss损失函数f的值, Loss_history--迭代过程中的损失值记录
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%

[n,N]=size(X);               %%算出样本数据的维数和样本的个数
X=[ones(1,N);X];             %%添加一行元素1放在矩阵X的最上面一行
y=y';                        %%将y转置成列向量
ep=1e-08;                    %%误差上界epsilon

theta=zeros(n+1,1);          %%初始化

grf=X*(sigm(X'*theta)-y);    %%计算f的梯度向量

grfn=grf'*grf;               %%计算梯度范数的平方

k = 0;
Loss_history = [];           %%初始化损失历史记录
Loss_history(1) = LogicLoss(theta,X,y); %%记录初始Loss

fprintf('---------------------------------------------------\n');
tic
while grfn>ep
    d=-grf;
    alpha=LogicExactLS(theta,d,X,y);  %%调用精确线搜索函数LogicExactLS()
    theta=theta+alpha*d;
    grf=X*(sigm(X'*theta)-y);
    grfn=grf'*grf;
    
    k = k + 1;
    
    current_loss = LogicLoss(theta,X,y);
    Loss_history(k+1) = current_loss;

    % 每10次迭代打印一次，防止刷屏，但因为收敛快，第一步肯定要打
    if mod(k, 10) == 0 || k == 1
         fprintf(' %5d |  %.8f  |  %.8e \n', k, alpha, grfn);
    end
end

time=toc;

theta_op=theta;

Loss=current_loss;        %%计算损失函数的值



end