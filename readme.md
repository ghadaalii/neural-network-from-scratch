# Neural Network from Scratch

A simple implementation of a feedforward neural network with backpropagation, built from scratch using NumPy.

## Features

- Feedforward neural network with configurable architecture
- Backpropagation algorithm for training
- Support for multiple activation functions:
  - Polynomial activation: `f(x) = x**2`
  - Sigmoid activation: `f(x) = 1 / (1 + e^(-x))`
- Detailed training step visualization with delta values and weight updates

## Requirements

- Python 3.6+
- NumPy

## Installation

```bash
pip install numpy
```

## Usage

The implementation includes two example configurations:

### 1. Polynomial Activation Network (2-2-2 architecture)

```python
python neural_network.py
```

This runs a network with:

- 2 input neurons
- 2 hidden neurons with polynomial activation
- 2 output neurons
- Input: `[1, 1]`
- Target: `[290, 14]`

### 2. Sigmoid Activation Network (2-4-3 architecture)

Uncomment the `sigm()` call in the main block:

```python
if __name__ == '__main__':
    # poly()
    sigm()
```

This runs a network with:

- 2 input neurons
- 4 hidden neurons with sigmoid activation
- 3 output neurons
- Input: `[1, 2]`
- Target: `[0.4, 0.7, 0.6]`

## Network Architecture

The neural network consists of:

- **Input Layer**: Accepts input features
- **Hidden Layer**: Processes inputs with specified activation function
- **Output Layer**: Produces final predictions

## Code Structure

- `NeuralNetwork`: Main class that orchestrates the network

  - `feed_forward()`: Forward pass through the network
  - `compute_delta()`: Calculates error gradients (backpropagation)
  - `update_weights()`: Updates weights using gradient descent
  - `train_step()`: Performs one complete training iteration

- `NeuronLayer`: Represents a layer of neurons

  - `feed_forward()`: Processes inputs through all neurons in the layer

- `Neuron`: Individual neuron unit
  - `calc_net_out()`: Calculates weighted sum and applies activation
  - `activation()`: Applies activation function
  - `activation_derv()`: Computes derivative for backpropagation

## Example Output

```
network output: [289, 16]
Delta o[0]: -34.0
Delta o[1]: 16.0
Delta h[0]: -208.0
Delta h[1]: -204.0
node o: 0 - w_ho: 0: Delata -136.0 => new w = 70.0
node o: 0 - w_ho: 1: Delata -306.0 => new w = 154.0
...
```

## Learning Parameters

- Learning rate: 0.5 (configurable in `NeuralNetwork.__init__()`)

## How It Works

1. **Forward Pass**: Input propagates through hidden layer to output layer
2. **Error Calculation**: Computes difference between prediction and target
3. **Backpropagation**: Calculates gradients using chain rule
4. **Weight Update**: Adjusts weights using gradient descent

## Customization

You can customize the network by:

- Modifying weight matrices in `poly()` or `sigm()` functions
- Changing the learning rate in `NeuralNetwork.__init__()`
- Adding new activation functions in `Neuron.activation()` and `Neuron.activation_derv()`
- Adjusting network architecture by changing weight matrix dimensions

## Contributing

Feel free to open issues or submit pull requests for improvements!

**Note**: This is an educational implementation for understanding neural network fundamentals. For production use, consider using established frameworks like TensorFlow or PyTorch.
