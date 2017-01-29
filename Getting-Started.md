This section walks through using TinyNet to build a simple neural network for handwritten digit recognition in about 20 lines of code while introducing the user to the basic usage of this package. We will use the [MNIST handwritten digits][1] dataset for training and evaluating our network.

## Obtaining the dataset

The dataset can be obtained by either downloading the train and test csv files or by using the [PyData][2] package which does all the boilerplate stuff for loading the data. We will be using the PyData package for this tutorial. Please follow the instructions for installing [PyData][2].

## Training the network

We need to import the package and necessary components in python before we can begin writing the training code. For this, clone this repository using `git clone https://github.com/lakshayg/tiny-net` anywhere you like, for this tutorial clone the repository into your home directory. Now add the following lines to your python script

```python
import sys
sys.path.append('/path/to/tiny-net/') # substitute appropriately
from tinynet.net import Sequential
from tinynet.layers import Dense
from tinynet.optimizers import SGD
from pydata import load_mnist
import numpy as np
import time
```

### Load the training and testing data

We will use the [PyData][2] package to load data for training the network

```python
x_train, y_train, _ = load_mnist(split='train') # 50000 x 784 array
x_test,  y_test,  _ = load_mnist(split='test')  # 10000 dim vector
```

This loads the [MNIST][1] data scaled to 0-1. We will convert the vector `y` to one-hot representation using the following code

```python
y_train_1h = np.ones(10)[y_train]
```

### Constructing the network

This is a classification problem with 10 possible classes of data, so we will train our network to output a probability distribution over the 10 classes and then use the class with the highest probability as our predicted class. We will use a shallow architecture for learning to classify handwritten digits. The architecture that we will use has a single hidden layer with 40 neurons. Here is how you build the network

```python
net = Sequential()
net.add(Dense(input_dim=784, output_dim=40, activation='tanh'))
net.add(Dense(input_dim=40, output_dim=10, activation='softmax'))
```

And it is that simple :wink: 

You can use a variety of activation functions in the layers like tanh, softmax, relu, sigmoid, softplus and identity. You can also add more layers in the same way, but ensure that the output_dim from one layer must match the input_dim for next layer.

### Training

Now we have set up the network and configure the learning parameters. This is done by using the `configure` method.

```python
sgd = SGD(lr=0.005, momentum=0.9, nesterov=True)
net.configure(optimizer=sgd, loss='sumsquared')
```

This line configures the network to minimize the squared norm of error between the target and output probability distributions using stochastic gradient descent. Now we can train the network

```python
net.fit(x_train, y_train_1h, epochs=2)
```

This will take some time to complete (approx. 2 minutes). To compute the prediction accuracy of the network, we will run the testing data through the network and compare the prediction with actual labels.

```python
yp = net.predict(x_test)
yp = np.argmax(yp, axis=1).ravel()
print 'Accuracy:', np.mean(yp == y_test)
```

This should give you around 95% accuracy. You can try to fiddle with the parameters and achieve a better accuracy. Also see the [[API Documentation]] to know all the available components and options.

[1]: http://yann.lecun.com/exdb/mnist/
[2]: https://github.com/lakshayg/pydata/