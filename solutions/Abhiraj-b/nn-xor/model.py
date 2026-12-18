import numpy as np
X=np.array([[0,0],
            [0,1],
            [1,0],
            [1,1]])

y=np.array([[0],[1],[1],[0]])
np.random.seed(42)
W1=np.random.randn(2,4)*0.5
B1=np.zeros((1,4))
W2=np.random.randn(4,1)*0.5
B2=np.zeros((1,1))
def sigmoid(x):
    return 1/(1+np.exp(-x))

def forward(X,W1,B1,W2,B2): 
    hidden=np.tanh(np.dot(X,W1)+B1)
    output=sigmoid(np.dot(hidden,W2)+B2)
    return hidden,output
     

def backward(X,y,hidden,output,W2):
    m=X.shape[0]
    dz2=(output-y)/m
    dw2=np.dot(hidden.T,dz2)#how weight change wrt loss
    db2=np.sum(dz2,axis=0,keepdims=True)

    dz1=np.dot(dz2,W2.T)*(1-hidden**2)
    dw1=np.dot(X.T,dz1)
    db1=np.sum(dz1,axis=0,keepdims=True)
    return dw1,dw2,db1,db2

lr=0.05
for epochs in range(5000):
    hidden,output=forward(X,W1,B1,W2,B2)
    dw1,dw2,db1,db2=backward(X,y,hidden,output,W2)
    W1=W1-lr*dw1
    B1=B1-lr*db1
    W2=W2-lr*dw2
    B2=B2-lr*db2
hidden,output =forward(X,W1,B1,W2,B2)
loss= -np.mean(y*np.log(output)+(1-y)*np.log(1-output))
print("Final Loss:",loss) 
print(np.round(output,2))
print((output>0.5).astype(int))


