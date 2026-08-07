import numpy as np
import argparse

rng = np.random.default_rng(42)

def relu(z):
    return np.maximum(0, z)

def softmax(z):
    e = np.exp(z - z.max(axis=1, keepdims=True))
    return e / e.sum(axis=1, keepdims=True)

def cross_entropy(probs, y):
    return -np.sum(y*np.log(np.clip(probs, 1e-12,1)))/len(probs)

def one_hot(y, k=10):
     y = np.asarray(y).astype(int) 
     one_hot = np.zeros((len(y), k))
     one_hot[np.arange(len(y)), y] = 1
     return one_hot

def init_params(sizes):
    p={}
    for i in range(3):
        if i<2:
            gain =2.0
        else:
            gain =1.0
        p[f"w{i+1}"] = rng.normal(0, np.sqrt(gain/sizes[i]), (sizes[i], sizes[i+1]))
        p[f"b{i+1}"] = np.zeros((1, sizes[i+1]))
    return p

def forward(p, x):
    z1 = x @ p["w1"] + p["b1"]
    a1 = relu(z1)
    z2 = a1 @ p["w2"] + p["b2"]
    a2 = relu(z2)
    z3 = a2 @ p["w3"] + p["b3"]
    a3 = softmax(z3)
    return{"x": x, "z1": z1, "a1": a1, "z2": z2, "a2": a2, "z3": z3, "a3": a3}

def backward(p,c,y):
    n= len(y)
    dz3 = (c["a3"] - y)/n #compute the gradient (error) at the output layer
    dz2 = dz3 @ p["w3"].T * (c["z2"] > 0) #propogates the error from output layer to second layer
    dz1 = dz2 @ p["w2"].T * (c["z1"] > 0) #propagates the error from second layer to first layer
    return {
        "w3": c["a2"].T @ dz3,
        "b3": dz3.sum(0, keepdims=True),
        "w2": c["a1"].T @ dz2,
        "b2": dz2.sum(0, keepdims=True),
        "w1": c["x"].T @ dz1,
        "b1": dz1.sum(0, keepdims=True)
    }

def predict(p, x, batch=10000):
    return np.concatenate([forward(p, x[i:i+batch])["a3"].argmax(1) for i in range(0, len(x), batch)])

def train(p, x, y, epochs=30, batch=64, lr=0.1, verbose=True):
    y = one_hot(y)
    for epoch in range(epochs):
        order = rng.permutation(len(x)) 
        xs, ys = x[order], y[order] #shuffles the data for each epoch
        loss, nb =0.0,0
        for i in range(0, len(x), batch):
            xb, yb = xs[i:i+batch], ys[i:i+batch]
            c = forward(p, xb)
            loss += cross_entropy(c["a3"], yb)
            for k, g in backward(p, c, yb).items():
                p[k] -= lr * g #newparameters = old parameters - learning rate * gradient
            nb += 1
        if verbose and (epoch+1) % 5 == 0 or epoch == 1: # for every 1st of 5th epoch  the results are printed
            print(f"epoch{epoch:3d}"
                  f"  loss {loss/nb:.4f}"
                  f"  train_acc {(predict(p, x) == np.argmax(y, axis=1)).mean():.4f}")
    return p

def load_csv(path):
    first = open(path).readline().split(",")[0]
    if first.strip().lstrip("-").isdigit():
        skip =0
    else:
        skip =1
    raw = np.loadtxt(path, delimiter=",", skiprows=skip)
    return raw[:, 1:]/255.0, raw[:, 0].astype(int)

def split(x, y, test_frac = 0.2):
    tr, te = [], []
    for c in np.unique(y):
        idx = rng .permutation(np.where(y==c)[0])
        n = int(round(test_frac*len(idx)))
        te += list(idx[:n])
        tr += list(idx[n:])
    tr, te = rng.permutation(tr), rng.permutation(te)
    return x[tr], x[te], y[tr], y[te]

def load_data(csv = None, test_csv = None, test_frac = 0.2):
    if csv:
        x, y = load_csv(csv)
        if test_csv:
            x_test, y_test = load_csv(test_csv)
            return x, x_test, y, y_test
        return split(x, y, test_frac)
    from sklearn.datasets import load_digits
    d = load_digits()
    return split(d.data / 16.0, d.target, test_frac)

def hidden_sizes(n_features):
    if n_features >= 400:
        return (128,64)
    else:
        return (64,32)

def confusion (y_true, y_pred, k=10):
    cm = np.zeros((k,k), dtype= int)
    np.add.at(cm, (y_true, y_pred), 1)
    return cm

def report(y_true, y_pred):
    cm = confusion(y_true, y_pred)
    print ("\nconfusion matrix (rows = true, cols = predicted)")
    print("      " + " ".join(f"{j:6d}" for j in range(10)))
    for i in range(10):
        print(f"{i:5d} " + " ".join(f"{cm[i,j]:6d}" for j in range(10)))
    print("\nper-class accuracy")
    for i in range(10):
        correct, total = cm[i, i], cm[i].sum()
        print(f"   {i}: {correct:5d}/{total:5d} = {correct/total:.3f}")
    worst = min(range(10), key=lambda i: cm[i, i]/cm[i].sum())
    print(f"\nweakest class: {worst} ({cm[worst, worst]}/{cm[worst].sum()})")

def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--csv", help="MNIST training CSV (label + 784 pixels)")
    ap.add_argument("--test-csv", help="separate MNIST test CSV")
    ap.add_argument("--epochs", type=int, help="default 30 for MNIST, 60 for digits")
    ap.add_argument("--batch", type=int, help="default 64 for MNIST, 32 for digits")
    ap.add_argument("--lr", type=float, default=0.1)
    a = ap.parse_args()
 
    x_train, x_test, y_train, y_test = load_data(a.csv, a.test_csv)
    h1, h2 = hidden_sizes(x_train.shape[1])
 
    big = len(x_train) > 10000
    a.epochs = a.epochs or (30 if big else 60)
    a.batch = a.batch or (64 if big else 32)
 
    print(f"dataset: {a.csv if a.csv else 'sklearn digits (8x8)'}")
    print(f"train {x_train.shape}  test {x_test.shape}")
    print(f"architecture: {x_train.shape[1]} -> {h1} -> {h2} -> 10")
    print(f"epochs {a.epochs}  batch {a.batch}  lr {a.lr}\n")
 
    p = init_params((x_train.shape[1], h1, h2, 10))
    train(p, x_train, y_train, a.epochs, a.batch, a.lr)
 
    train_acc = (predict(p, x_train) == y_train).mean()
    test_acc = (predict(p, x_test) == y_test).mean()
    print(f"\ntrain accuracy: {train_acc:.4f}")
    print(f"test  accuracy: {test_acc:.4f}")
    print(f"gap:            {train_acc - test_acc:+.4f}")
 
    report(y_test, predict(p, x_test))
 
 
if __name__ == "__main__":
    main()    