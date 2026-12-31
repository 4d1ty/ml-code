import matplotlib.pyplot as plt
import numpy as np


x_data = [3.5, 3.69, 3.44, 3.43, 4.34, 4.42, 2.37]
y_data = [18, 15, 18, 16, 15, 14, 24]

features = np.array([x_data]).reshape(-1, 1)
labels = np.array(y_data)


print("Pounds in 1000s -> Miles per gallon")
for x, y in zip(x_data, y_data):
    print(x, "\t\t->\t", y)


def predict(features, w, b):
    return np.dot(features, w) + b


def mseloss(actual_list, predicted_list):
    loss = 0
    n = len(list(zip(actual_list, predicted_list)))
    for actual, predicted in zip(actual_list, predicted_list):
        loss += (actual - predicted) ** 2
    return loss / n


# w = weight [slope] and b = bais [y-intercept]
# w = -4.6
# b = 34

# By default we set the w and b to 0
w = np.zeros(features.shape[1])
b = 0

predicted = list(map(lambda features: predict(features, w, b), features))
# print(predicted)
# print(mseloss(y_data, predicted))


alpha = 0.01

for i in range(10000):
    for j in range(features.shape[1]):
        w_slope = 0
        b_slope = 0
        n = features.shape[0]
        for k in range(n):
            w_slope += (predicted[k] - y_data[k]) * 2 * features[k][0]
            b_slope += (predicted[k] - y_data[k]) * 2

        w_slope /= n
        b_slope /= n


        w[j] -= (alpha * w_slope)
        b -= alpha * b_slope

        predicted = list(map(lambda features: predict(features, w, b), features))

    # if i % 100 == 0:
        # print(f"Iteration {i}: MSE: {mseloss(y_data, predicted)}, {w=}, {b=}")




print(f"MSE: {mseloss(y_data, predicted)}, {w=}, {b=}")
x_line = np.linspace(2, 5, 100)
plt.scatter(x_data, y_data, label="Actual Data")
plt.plot(x_line, w * x_line + b)
plt.xlabel("Weight (1000s lbs)")
plt.ylabel("Miles per gallon (MPG)")
plt.legend()
plt.show()

# q = float(input("Enter miles per gallon: "))
# print(f"Approx: {predict(q, w, b)}")