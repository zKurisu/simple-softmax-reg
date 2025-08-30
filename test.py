import numpy as np
from mylib.myclass import Linear, CrossEntropy, Sequential, Softmax

batch_size = 2
feature_num = 10
input_size = feature_num
output_size = 4
y = np.array([[0, 1, 2, 3], [1, 2, 3, 0]])
X = np.random.randn(batch_size, feature_num)

linear1 = Linear(input_size, output_size)
linear2 = Linear(output_size, output_size)
softmax = Softmax()
net = Sequential([linear1, linear2, softmax])
y_hat = net.forward(X)

loss = CrossEntropy()
print(loss.forward(y_hat, y).value)
tgrad = loss.backward()
sgrad = softmax.backward(tgrad)
print(sgrad)
# loss = CrossEntropy()
# l = loss.forward(y_hat, y)
# print(l)
