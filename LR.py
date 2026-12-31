import matplotlib.pyplot as plt
import numpy as np

x_data = [3.5, 3.69, 3.44, 3.43, 4.34, 4.42, 2.37]
y_data = [18, 15, 18, 16, 15, 14, 24]

data = zip(x_data, y_data)

print("Pounds in 1000s -> Miles per gallon")
for x, y in data:
    print(x, "\t\t->\t", y)


def predict(x, w, b):
    return w * x + b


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
w = 0
b = 0

predicted = list(map(lambda x: predict(x, w, b), x_data))
print(predicted)
print(mseloss(y_data, predicted))

alpha = 0.01

for i in range(10000):
    n = len(list(zip(y_data, predicted)))
    w_slope = 0
    b_slope = 0
    for j in range(n):
        w_slope += (predicted[j] - y_data[j]) * 2 * x_data[j]
        b_slope += (predicted[j] - y_data[j]) * 2

    w_slope /= n
    b_slope /= n


    w -= alpha * w_slope
    b -= alpha * b_slope

    predicted = list(map(lambda x: predict(x, w, b), x_data))

    if i % 100 == 0:
        print(f"Iteration {i}: MSE: {mseloss(y_data, predicted)}, {w=}, {b=}")




x_line = np.linspace(2, 5, 100)
plt.scatter(x_data, y_data, label="Actual Data")
plt.plot(x_line, w * x_line + b, color="red", label=f"y = {w:.2f}x + {b:.2f}")
plt.xlabel("Weight (1000s lbs)")
plt.ylabel("Miles per gallon (MPG)")
plt.legend()
plt.show()

q = float(input("Enter miles per gallon: "))
print(f"Approx: {predict(q, w, b)}")