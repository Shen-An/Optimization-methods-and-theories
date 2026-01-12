%%%%%%%%%下面是Sigmoid函数的定义
function v=sigm(u)
[l1,l2]=size(u);
v=zeros(l1,l2);
for i1=1:l1
    for i2=1:l2
        v(i1,i2)=1/(1+exp(-u(i1,i2)));
    end
end

end