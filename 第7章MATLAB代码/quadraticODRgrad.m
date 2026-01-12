function gradJ=quadraticODRgrad(theta,x,y)
%%这个函数的功能是计算教材7.3.3节正交距离回归问题目标函数的梯度
%%输入参数: theta=(b',d')', b--beta, d--delta, 都是列向量
%%         x,y---样本数据
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
N=size(x,2);
b=theta(1:3);
d=theta(4:N+3);
db=zeros(3,1);
dd=zeros(N,1);
for i=1:N
    ef=b(1)+b(2)*(x(i)+d(i))+b(3)*(x(i)+d(i))^2-y(i);
    db=db+ef*[1;x(i)+d(i);(x(i)+d(i))^2];
    dd(i)=ef*(2*b(3)*(x(i)+d(i))+b(2))+d(i);
end

gradJ=[db;dd];
end





