function [CP,CV]=chap9_2_1interior(G,q,A,b)
%%这个函数用内点法计算9.2.1节的二次规划
%%输入参数：G,q,A,b--二次规划(9.30)—(9.31)的参数
%%输出参数: CP--中心点序列，CV--中心点对应的目标函数值
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
x=[3,4]';                     %%初始点
t=0.01;
mu=2;
ep=1e-8;
numIter=22;                   %%迭代次数
s=1/t;
[m,n]=size(A);
CP=zeros(n,numIter);                 %%用于保存中心点序列
CV=zeros(1,numIter);
grft=(G*x+q)+s*A'*(1./(b-A*x));      %%计算梯度向量
grftn=sqrt(grft'*grft);              %%梯度的范数
Hessft=G+s*A'*diag(1./(b-A*x).^2)*A; %%计算Hesse矩阵 
for j=1:numIter
    while grftn>ep
        vN=-Hessft\grft;             %%计算牛顿步
        x=x+vN;
        grft=(G*x+q)+s*A'*(1./(b-A*x));
        grftn=sqrt(grft'*grft);
        Hessft=G+s*A'*diag(1./(b-A*x).^2)*A;
    end
    CP(:,j)=x;
    CV(j)=(1/2)*x'*G*x+q'*x;
    s=s/mu;
    grft=(G*x+q)+s*A'*(1./(b-A*x));
    grftn=sqrt(grft'*grft);
    Hessft=G+s*A'*diag(1./(b-A*x).^2)*A;
end
end


