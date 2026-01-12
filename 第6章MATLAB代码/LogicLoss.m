%%%%下面是计算逻辑回归损失函数的程序

function Loss=LogicLoss(theta,X,y)
%%输入参数：theta--模型参数向量 
%%X--解释变量数据矩阵每一列代表一个样本，第1行元素是添加的1，对应常数项
%%y--应变量数据，行向量
%%输出参数：Loss--损失函数的值
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
[n,N]=size(X);
Loss=0;
for i=1:N
    Loss=Loss+rho(X(:,i)'*theta)-y(i)*(X(:,i)'*theta);
end
end

function rhovalue=rho(u)
%%定义函数rho近似代替log(1+exp(u))
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
if u<=30
    rhovalue=log(1+exp(u));
else
    rhovalue=u;
end
end

