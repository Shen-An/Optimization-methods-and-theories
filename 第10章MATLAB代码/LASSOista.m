function [theta,iterN,f]=LASSOista(X,y,lambda,iterN,smode)
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
%%这个函数实现LASSO问题的迭代阈值收缩算法(ISTA)， 即讲义10.4.3节中的
%%算法Algorithm52.
%%输入参数: X--解释变量的数据（矩阵）,每一行对应一个样本数据,每一列对应一个变量
%%         y--被解释变量的数据（向量），每个值与X的一个样本数据对应
%%         lambda--正则化参数
%%         iterN--迭代次数
%%         smode--步长模式, smode==0代表固定步长, smode==1代表自适应步长，
%%         即用算法Algorithm 50确定步长 
%%输出参数: theta--回归系数向量, iterN--迭代次数
%%          f--保存了每次迭代后的目标函数f的值, 是一个向量
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
beta=0.5;
k=0;
theta=zeros(size(X,2),1);   %%给theta赋初值
f=zeros(1,iterN);       %%用于存储每次迭代的代价函数f的值
if smode==0        %%固定步长ISTA
    s=0.0062;   %%取固定步长s=1/L, 其中L是X'*X的最大特征值
    while k<iterN
        thetaT=theta-s*X'*(X*theta-y);
        theta=sign(thetaT).*max(abs(thetaT)-s*lambda,0);
        k=k+1;
        f(k)=0.5*(X*theta-y)'*(X*theta-y)+lambda*sum(abs(theta));
    end
end

if smode==1       %%自适应步长ISTA
    while k<iterN
        s=0.1;   %%初始步长
        thetaT=theta-s*X'*(X*theta-y);
        thetaNext=sign(thetaT).*max(abs(thetaT)-s*lambda,0);
        gh=ghat(thetaNext,theta,s,X,y);
        while 0.5*(X*thetaNext-y)'*(X*thetaNext-y)>gh
            s=s*beta;
            thetaT=theta-s*X'*(X*theta-y);
            thetaNext=sign(thetaT).*max(abs(thetaT)-s*lambda,0);
            gh=ghat(thetaNext,theta,s,X,y);
        end
        theta=thetaNext;
        k=k+1;
        f(k)=0.5*(X*theta-y)'*(X*theta-y)+lambda*sum(abs(theta));
    end
end
end




