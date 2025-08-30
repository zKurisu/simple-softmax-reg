import numpy as np
import pandas as pd
import random
from os import path
from mylib.myclass import Linear, CrossEntropy, SGD, Sequential, Softmax

def train_test_split(features, labels, train_rate=0.7, scale=1.0):
    data_size = int(features.shape[0] * scale)
    indexes = list(range(0, data_size))
    random.shuffle(indexes)
    features = features[indexes]
    labels = labels[indexes]
    train_num = int(data_size * train_rate)
    return features[:train_num], labels[:train_num], features[train_num:], labels[train_num:]

data_path = path.join("data", "timit_11", "timit_11")
data_features = np.load(path.join(data_path, "train_11.npy"))
data_labels = np.load(path.join(data_path, "train_label_11.npy"))

# print("data_features: ", data_features.shape)
# print("data_labels: ", data_labels.shape)

train_X, train_y, test_X, test_y = train_test_split(data_features, data_labels, 0.7, scale=1.0)

batch_size = 256
feature_num = train_X.shape[1]
hidden_size = 256
output_num = len(np.unique(test_y))

model = Sequential([
    Linear(input_num=feature_num, output_num=hidden_size),
    Linear(input_num=hidden_size, output_num=output_num),
    Softmax()
])

criterion = CrossEntropy()

learning_rate = 0.01
optimizer = SGD(model.parameters(), learning_rate=learning_rate)

all_output = pd.DataFrame({
    "loss": [],
    "accuracy": []
})
epoch_num = 10
for epoch in range(epoch_num):
    epoch_loss = 0
    num_batches = 0
    
    for i in range(0, len(train_X), batch_size):
        X = train_X[i:i+batch_size]
        y = train_y[i:i+batch_size]
        
        optimizer.grad_zero()
        y_hat = model.forward(X)
        batch_loss = criterion.forward(y_hat, y)
        grad = criterion.backward()
        model.backward(grad)
        optimizer.step()
        print("batch loss: ", batch_loss)
        
        epoch_loss += batch_loss
        num_batches += 1
    
    test_correct = 0
    for i in range(0, len(test_X), batch_size):
        X = test_X[i:i+batch_size]
        y = test_y[i:i+batch_size]
        
        y_hat = model.forward(X)
        preds = np.argmax(y_hat, axis=1)
        test_correct += np.sum(preds == y)
    
    test_acc = test_correct / len(test_X)
    epoch_loss_avg = epoch_loss/num_batches
    all_output.loc[len(all_output)] = [epoch_loss_avg, test_acc]
    print(f"Epoch {epoch+1}, Loss: {epoch_loss_avg:.4f}, Test Acc: {test_acc:.4f}")

all_output.to_csv(f"{scale}-{batch_size}-{hidden_size}-{learning_rate}-output.csv", index=False)
