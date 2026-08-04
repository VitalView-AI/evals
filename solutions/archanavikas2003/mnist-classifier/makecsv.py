import numpy as np
from sklearn.datasets import load_digits
 
 
def write(path, X, y):
    rows = np.column_stack([y, X]).astype(int)
    header = "label," + ",".join(f"p{i}" for i in range(X.shape[1]))
    np.savetxt(path, rows, delimiter=",", fmt="%d", header=header, comments="")
    print(f"{path}: {rows.shape[0]} rows, {X.shape[1]} pixel columns")
 
 
d = load_digits()
 
write("digits_8x8.csv", (d.data / 16 * 255).astype(int), d.target)
 
imgs = d.data.reshape(-1, 8, 8)
big = np.kron(imgs, np.ones((3, 3)))
big = np.pad(big, ((0, 0), (2, 2), (2, 2)))
write("digits_28x28.csv", (big.reshape(len(big), 784) / 16 * 255).astype(int), d.target)
 