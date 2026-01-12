%%%%这个函数实现二次正交距离回归的对分法精确线搜索算法
function alpha=quadODRExactLS(theta,d,x,y)
%%输入参数：theta--当前点，d--当前搜索方向 
%%x--解释变量数据，行向量
%%y--应变量数据，行向量
%%输出参数：alpha--最优步长
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
epb=0.0000001;
s0=0;
s1=1;
dphi=d'*quadraticODRgrad(theta+s1*d,x,y);    %%计算phi在点s1的导数
while dphi<0
    s1=2*s1;
    dphi=d'*quadraticODRgrad(theta+s1*d,x,y);
end
B=1;
while s1-s0>=epb
    t=(s0+s1)/2;
    dphi=d'*quadraticODRgrad(theta+t*d,x,y);  %%计算phi在点t的导数
    if dphi<0
        s0=t;
    else
        if dphi==0
            alpha=t;
            B=0;
            break
        else
            s1=t;
        end
    end
end
if B==1
    alpha=(s0+s1)/2;
end

end