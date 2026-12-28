import numpy as np 
np.random.seed(42)

inputs = np.array([
    [0, 0],
    [0, 1],
    [1, 0],
    [1, 1],
    [2, 0],
    [0, 2],
    [2, 1],
    [1, 2],
    [2, 2],
    [3, 3]
])

targets = 2 * inputs[:, 0] + 3 * inputs[:, 1] # for equation target = 2x + 3y
targets = targets.reshape(10, 1)

weights = np.random.randn(4, 2) / 10

biases = np.zeros([4,])

weights2 = np.random.randn(1, 4) / 10 
biases2 = np.array([0])

learning_rate = 0.0001

for epoch in range(10000):
    z = np.dot(inputs, weights.T) + biases
    h = np.where(z > 0, z, 0.01 * z)
    y = np.dot(h, weights2.T) + biases2

    loss_gradient = 2 * (y - targets)
    gradient_weights2 = np.mean(loss_gradient * h, axis=0)

    gradient_h = loss_gradient * weights2
    gradient_z = gradient_h * np.where(z > 0, 1, 0.01)

    gradient_weights = np.dot(gradient_z.T, inputs) / len(inputs)

    gradient_biases = np.mean(gradient_z, axis=0)
    gradient_biases2 = np.mean(loss_gradient)

    weights = weights - learning_rate * gradient_weights
    weights2 = weights2 - learning_rate * gradient_weights2

    biases = biases - learning_rate * gradient_biases
    biases2 = biases2 - learning_rate * gradient_biases2

    loss = np.mean((y - targets)**2)

    if epoch % 100 == 0:
        print(epoch, loss)

z = np.dot(inputs, weights.T) + biases
h = np.where(z > 0, z, 0.01 * z)
y = np.dot(h, weights2.T ) + biases2

print('Predictions:', y)



