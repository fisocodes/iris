import requests
import numpy as np
import matplotlib.pyplot as plt

r = requests.get("https://archive.ics.uci.edu/ml/machine-learning-databases/iris/iris.data")
print(r.text)

renglones_iris = r.text.split("\n")
print(renglones_iris[:5])
print(renglones_iris[-4:])

iris_data = [list(map(float, renglon.split(",")[:-1])) for renglon in renglones_iris[:-2]]
iris = np.array(iris_data)
print(iris[:10])

x = iris[:50, 0]
y = iris[:50, 1]
plt.plot(x, y, "r.")
plt.show()

plt.plot(iris[:50, 0], iris[:50, 1], "r.")
plt.plot(iris[50:100, 0], iris[50:100, 1], "b.")
plt.show()

plt.plot(iris[:50, 0], iris[:50, 1], "r.")
plt.plot(iris[50:100, 0], iris[50:100, 1], "b.")
plt.plot(iris[100:, 0], iris[100:, 1], "g.")
plt.show()
