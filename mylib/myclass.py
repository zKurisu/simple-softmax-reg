import numpy as np

class Weight():
    def __init__(self, value):
        self.value = value
        self.grad = np.zeros_like(value)

class Sequential():
    def __init__(self, model_list):
        self.model_list = model_list

    def forward(self, X):
        input = X
        for model in self.model_list:
            input = model.forward(input)
        return input

    def backward(self, grad):
        for model in reversed(self.model_list):
            grad = model.backward(grad)
        return grad

    def parameters(self):
        params = []
        for model in self.model_list:
            if hasattr(model, 'parameters'):
                params.extend(model.parameters())
        return params

class Linear():
    def __init__(self, input_num, output_num):
        self.weight = Weight(np.random.randn(input_num, output_num) * 0.1)
        self.bias = Weight(np.zeros(output_num))

    def forward(self, X):
        self.input = X
        return np.matmul(X, self.weight.value) + self.bias.value

    def backward(self, grad):
        batch_size = grad.shape[0]
        self.weight.grad = np.matmul(self.input.T, grad) / batch_size
        self.bias.grad = np.sum(grad, axis=0) / batch_size
        return np.matmul(grad, self.weight.value.T)

    def parameters(self):
        return [self.weight, self.bias]

class Softmax():
    def forward(self, X):
        C = np.max(X, axis=-1, keepdims=True)
        X_shifted = X - C
        X_shifted_exp = np.exp(X_shifted)
        X_shifted_exp_sum = X_shifted_exp.sum(axis=1, keepdims=True)
        self.softmax_result = X_shifted_exp / X_shifted_exp_sum
        return self.softmax_result

    def backward(self, grad):
        batch_size = grad.shape[0]
        out_grad = np.zeros_like(grad)
        
        for i in range(batch_size):
            p = self.softmax_result[i]
            jacobian = np.diag(p) - np.outer(p, p)
            out_grad[i] = np.dot(grad[i], jacobian) # matmul is equal
            
        return out_grad

class CrossEntropy():
    def forward(self, y_hat, y):
        batch_size = y_hat.shape[0]
        y_hat_cliped = np.clip(y_hat, 1e-12, 1-1e-12)
        y = y.astype(np.int64)
        
        losses = -np.log(y_hat_cliped[np.arange(batch_size), y])
        total_loss = np.mean(losses)
        
        self.grad = np.zeros_like(y_hat)
        self.grad[np.arange(batch_size), y] = -1.0 / (y_hat_cliped[np.arange(batch_size), y] * batch_size)
        
        return total_loss

    def backward(self):
        return self.grad

class SGD():
    def __init__(self, parameters, learning_rate):
        self.params = parameters
        self.learning_rate = learning_rate

    def grad_zero(self):
        for param in self.params:
            param.grad = np.zeros_like(param.grad)

    def step(self):
        for param in self.params:
            param.value -= self.learning_rate * param.grad
