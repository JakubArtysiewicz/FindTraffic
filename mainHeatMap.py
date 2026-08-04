import numpy as np
import matplotlib.pyplot as plt

points = [
    (120,300),
    (123,305),
    (125,310),
    (500,200),
    (510,210),
]

heatmap = np.zeros((600,800))

for x,y in points:
    heatmap[y,x] += 1

plt.imshow(
    heatmap,
    cmap="hot"
)

plt.colorbar()

plt.show()