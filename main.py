 # tensor: multidimensional arrays
import torch
from torchgen.native_function_generation import self_to_out_signature

 # import numpy as np
# from torch.nn.functional import relu_, dropout

 # creation 1: from data
data = [[1,2,3],[4,5,6]]
my_tensor = torch.tensor(data)
print(my_tensor)

 # creation 2: from size
shape = (2,3)

ones = torch.ones(shape)
zeros = torch.zeros(shape)
random = torch.rand(shape)

# creation 3: from another tensor
template = torch.tensor([[1,2], [3,4]]) # tensor to copy
rand_like = torch.randn_like(template, dtype=torch.float)


tensor = torch.randn(2,3)

print(tensor.shape)
print(tensor.dtype) # data type, default float32, for model parameters (weights and biases)
print(tensor.device) # where the tensor lives


# autograd = default by pytorch for calculating gradient
# put it true to make the model consider it as a parameter

# standard data tensor
x_data = torch.tensor([[1., 2.], [3., 4.]])

# parameter tensor
w = torch.tensor([[1.0], [2.0]], requires_grad=True) # so now it knows it's a parameter

a = torch.tensor(2.0, requires_grad=True)
b = torch.tensor(3.0, requires_grad=True)
x = torch.tensor(4.0, requires_grad=True)

y = a+b
z = x*y

print(z.grad_fn) # mappa di come li abbiamo ottenuti
print(y.grad_fn)
print(a.grad_fn)

# * element wise multiplication (needs same shape)
# @ matrix multiplication (need to be doable in linear algebra)

# reduction: sum(), mean(), dim()
# dim = 0 collapses rows
# dim = 1 collapses columns

scores = torch.tensor([[10., 20., 30.], [5., 10., 15.]])
avg_per_ass = scores.mean(dim=0) # average for assignment
avg_per_st = scores.mean(dim=1) # average per student

x = torch.arange(12).reshape(3, 4)

col_2 = x[:, 2] # third column (index 2 because we start from 0)

scores = torch.tensor([
    [10, 0, 5, 20, 1], # best at index 3
    [1, 30, 2, 5, 0] # best at index 1
])

best_indices = torch.argmax(scores, dim= 1) # best score for each row

data = torch.tensor([
    [10, 11, 12, 13],
    [20, 21, 22, 23],
    [30, 31, 32, 33]
])

id_to_sel = torch.tensor([[2], [0], [3]])

select_val =torch.gather(data, dim=1, # for every row
                         index = id_to_sel) # select those indices

# forward pass, we are guessing
# linear regression y = Wx + b
N = 10 # number datapoints
D_in = 1 # input feature
D_out = 1 # output value

x = torch.randn(N, D_in) # random tensor w/ coherent shape

# targets, model don't know them
true_W = torch.tensor([[2.0]])
true_b = torch.tensor(1.0)
y_true = x @ true_W + true_b + torch.randn(N, D_out) * 0.1 # to add noise

# parameters of the code
W = torch.randn(D_in, D_out, requires_grad=True)
b = torch.randn(1, requires_grad=True)

y_hat = x @ W + b
print(y_hat)
# forward pass
# y_hat = model(x_train)

error = y_hat - y_true
sq_err = error**2
loss = sq_err.mean()
print(f"loss: {loss}")

loss.backward() # to get gradients

# use the gradient to update the parameters
W_old = W
b_old = b
lr = 0.05
W_new = W_old - lr * W.grad
b_new = b_old - lr * b.grad

epochs = 100
for epoch in range(epochs):
    y_hat = x @ W + b
    loss = torch.mean((y_hat - y_true)**2)

    loss.backward()

    # to update parameters
    with torch.no_grad():
        W -= lr * W.grad
        b -= lr * b.grad

    # resettiamo i gradienti per ricominciare
    W.grad.zero_()
    b.grad.zero_()

    if epoch % 10 == 0:
        print(f"epoch:{epoch}, loss:{loss.item()}, W:{W.item()}, b:{b.item()}")


# torch.nn for prebuilt layers

# nn.linear
D_in = 1
D_out = 1

# linear lego piece
linear_layer = torch.nn.Linear(in_features=D_in, out_features=D_out)
# crea automaticsmente pesi e bias
print(linear_layer.weight)
print(linear_layer.bias)

y_hat_nn = linear_layer(x)
print(y_hat_nn[:3]) # first 3 rows

# relu for better learning
relu = torch.nn.ReLU()

sample_data = torch.tensor([-2.0, -0.5, 0.0, 0.5, 2.0])
activated_data = relu(sample_data)

print(f"before: {sample_data}, after: {activated_data}")

# gentler version is gelu, soa for transformers
# gaussian error linear unit
gelu = torch.nn.GELU()

sample_data = torch.tensor([-2.0, -0.5, 0.0, 0.5, 2.0])
activated_data = gelu(sample_data)

print(f"before: {sample_data}, after: {activated_data}")

# softmax for classification, output between 0 and 1
softmax = torch.nn.Softmax(dim=-1)

logits = torch.tensor([[1.0, 3.0, 0.5, 1.5], [-1.0, 2.0, 1.0, 0.0]])
probabilities = softmax(logits)
print(probabilities)

# embeddings, to turn words into numbers
vocab_size = 10
emb_dim = 3

embedding_layer = torch.nn.Embedding(vocab_size, emb_dim)

input_ids = torch.tensor([1, 5, 0, 8]) # sentence where each word is an id
word_vectors = embedding_layer(input_ids)

# nn.layernorm to avoid vanishing gradient problem

norm_layer = torch.nn.LayerNorm(normalized_shape=3)
input_features = torch.tensor([[[1, 2, 3], [4, 5, 6]]], dtype=torch.float32)
normalized_features = norm_layer(input_features)

# nn.droput for training

dropout_layer = torch.nn.Dropout(p=0.5)
input_tensor = torch.ones(1, 10)

dropout_layer.train()
output_in_train = dropout_layer(input_tensor)

dropout_layer.eval()
output_in_eval = dropout_layer(input_tensor)

# nn.module instruction book
# torch.optim guy that does the building very well

import torch.nn as nn

class LinearRegressionModel(nn.Module):
    # constructor, for defining the layers we are going to use
    def __init__(self, in_features, out_features):
        super().__init__() # to get access to the class nn.Module
        self.linear_layer = nn.Linear(in_features, out_features) # define linear layer

    # forward pass, we connect the layers
    def forward(self, x):
        return self.linear_layer(x)

model = LinearRegressionModel(in_features=1, out_features=1)
print(model)

import torch.optim as optim

lr = 0.05

# adam is the common optimizer
optimizer = optim.Adam(model.parameters(), lr = lr)
loss_fn = nn.MSELoss() # pre-built loss from torch.nn

epochs = 100

for epoch in range(epochs):
    y_hat = model(x)

    loss = loss_fn(y_hat, y_true)

    optimizer.zero_grad() # to zero the gradients
    loss.backward() # to compute gradients
    optimizer.step() # to update the parameters

    if epoch % 10 == 0:
        print(f"epoch: {epoch}, loss: {loss}")


# transformer --> ffn

class FeedForwardNetwork(nn.Module):
    def __init__(self, embedding_dim, ffn_dim):
        super().__init__()

        self.layer1 = nn.Linear(embedding_dim, ffn_dim)
        self.activation = nn.GELU()
        self.layer2 = nn.Linear(ffn_dim, embedding_dim)

    def forward(self, x):
        x = self.layer1(x)
        x = self.activation(x)
        x = self.layer2(x)
        return x

