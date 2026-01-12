function [beta,delta,J]=quadraticODRgradDescend(x,y)
%%这个函数的功能是用梯度下降法实现二次正交距离回归
%%输入参数: x,y---样本数据
%%输出参数: beta---二次多项式的系数, delta---自变量的摄动量
%%          J---目标函数的最小值
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%

N=size(x,2);
theta=zeros(N+3,1);
theta(1:3)=quadraticLSestmator(x,y);   %%最小二乘法求theta的初值
gradJ=quadraticODRgrad(theta,x,y);     %%求J的梯度

Itn=100;
k=0;
alpha=0.000001;
J=zeros(1,1000);

while k<Itn
    
    d=-gradJ;
    theta=theta+alpha*d;

    k=k+1;
    beta=theta(1:3);
    delta=theta(4:N+3);
    e=beta(1)+beta(2)*(x+delta')+beta(3)*(x+delta').^2-y;
    J(k)=e*e'/2+delta'*delta/2;
end

J=J(1:k);
%%beta=theta(1:3);
%%delta=theta(4:N+3);
%%e=beta(1)+beta(2)*(x-delta')+beta(3)*(x-delta').^2-y;
%%J=e*e';
end