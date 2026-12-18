XOR Neural Network (from scratch)

A tiny neural network that learns XOR, the classic problem a single neuron can't solve. I built it to understand what actually happens inside a network: the forward pass, the loss, and backpropagation, with nothing hidden behind a framework.

Why XOR?

XOR outputs 1 only when the two inputs are different:

x1	x2	XOR
0	0	0
0	1	1
1	0	1
1	1	0

If you plot these four points, you can't separate the 1s from the 0s with a single straight line. That's why a lone perceptron fails, and why we need a hidden layer to bend the space into something separable.

The setup
Architecture	2 inputs → hidden layer → 1 output
Hidden activation	tanh
Output activation	sigmoid
Loss	Binary Cross-Entropy (BCE)
Optimiser	Plain gradient descent
Why these choices?
tanh in the hidden layer: its output is centred around 0 (range -1 to 1), which tends to make learning smoother than sigmoid in hidden layers. Gradients also don't shrink quite as badly.
sigmoid at the output: XOR is a yes/no problem, so we want a number between 0 and 1 that we can read as a probability.
Binary cross-entropy: it's the natural loss when the output is a probability and the target is 0 or 1. It punishes confident wrong answers heavily.

OUTPUT

Final Loss: 0.017472083948474625

[[0.  ]
 [0.98]
 [0.98]
 [0.03]]

[[0]
 [1]
 [1]
 [0]]