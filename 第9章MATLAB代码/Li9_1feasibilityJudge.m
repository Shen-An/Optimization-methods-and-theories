function [IsF,FP]=Li9_1feasibilityJudge(A,b)
%%这个函数的功能是判断讲义第9章例9.1中的优化问题是否可行.
%%输入参数：A,b--定义等式约束条件的矩阵和向量
%%输出参数: IsF--可行性判断结论, 布尔变量, 取1表示可行，取0表示不可行
%%         FP--可行点, 如果原问题无下界, 则为'notgiven', 如果原问题不可行，则值为'No' 
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%

[m,n]=size(A);
f=[zeros(n,1);1];
Aeq=[A,zeros(m,1)];
beq=b;
Aineq=[-eye(n),-ones(n,1)];
bineq=zeros(n,1);
[x_op,p_op,exitflag,output]=linprog(f,Aineq,bineq,Aeq,beq)
if p_op<0
    IsF=1;
    FP=x_op(1:n);
else
    if exitflag==-3
        IsF=1;
        FP='notgiven'
    else
        IsF=0;
        FP='No';
    end
end


end