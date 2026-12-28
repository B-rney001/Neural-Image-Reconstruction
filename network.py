import numpy as np 

inputs = np.array([6, 7])

target = 100 

weights = np.array([
    [1, 2],
    [3, 4],
    [5, 6],
    [7, 8],
])
biases = np.array([1, 3, 5, 7])

weights2 = np.array([[2, 7, 9, 4]])
biases2 = np.array([8])

learning_rate = 0.000001

for epoch in range(1000):
    z = np.dot(weights, inputs) + biases
    h = np.maximum(0,z)

    y = np.dot(weights2, h) + biases2

    loss_gradient = 2 * (y - target)
    gradient_weights2 = loss_gradient * h

    gradient_h = loss_gradient * weights2
    gradient_z = gradient_h * (z > 0).astype(float)

    gradient_weights = np.outer(gradient_z, inputs)

    gradient_biases = gradient_z.flatten()
    gradient_biases2 = loss_gradient

    weights = weights - learning_rate * gradient_weights
    weights2 = weights2 - learning_rate * gradient_weights2

    biases = biases - learning_rate * gradient_biases
    biases2 = biases2 - learning_rate * gradient_biases2

    loss = (y - target)**2

    if epoch % 100 == 0:
        print(epoch, loss)

z = np.dot(weights, inputs) + biases
h = np.maximum(0, z)
y = np.dot(weights2, h) + biases2

print('Final Prediction:', y)
