function [xmin,numIteration]=conjgateGrad(H,g,x0)
%%这个函数的功能是用梯度下降法求解二次优化问题
%%min (1/2)x'Hx-g'x
%%初始值为x0
%%输出参数xmin为最小值点，numIteration为迭代次数

x=x0;
eta=H*x-g;                
d=-eta;                %%初始方向d取负梯度方向
e=eps;               %%eps为浮点数的相对精度
k=0;                   %%迭代次数计数器  
while (eta'*eta>e)
    alpha=-d'*eta/(d'*H*d);
    x=x+alpha*d;
    eta=H*x-g;
    if (eta'*eta>e)
        d=-eta+(d'*H*eta)/(d'*H*d)*d;
    end
    k=k+1;
end
xmin=x;
numIteration=k;

