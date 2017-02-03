The TinyNet package consists of four modules which provide the components required for constructing a network.

* [tinynet.net](#tinynetnet)
* [tinynet.layers](#tinynetlayers)
* [tinynet.optimizers](#tinynetoptimizers)
* [tinynet.utils](#tinynetutils)

## tinynet.net

The tinynet.net package provides the wrapper around the network machinery. The user interacts with the network through one of the classes in this module. This module provides the following classes

* [Sequential](#class-sequential)

### class Sequential

A sequential network is a simple feed-forward neural network

#### `Sequential()`

> Constructs a feed forward neural network

> ***Parameters:*** *None*

> ***Returns:*** *None*

#### `Sequential.add(layer)`

> Adds a new layer to the neural network

> ***Parameters:***

> *layer*: The [layer](#tinynetlayers) which must be added to the top of the network. It is the responsibility of the user to ensure that the stacked layers have compatible input and output dimensions

> ***Returns:*** *None*

#### `Sequential.predict(x)`

> Computes the output of the neural network for the given input vector

> ***Parameters:***

> *x*: The vector to pass through the network. This can either be a 1-D or 2-D NumPy array. In the 1-D case, it is treated as a single input vector. In case of 2-D input, it must have dimensions (n_pts, input_dim) and is treated as several input vectors passed to the network at once.

> ***Returns:***

> *y*: The output from neural network, can either be a 1-D or 2-D NumPy array depending on the shape of the input to the function

#### `Sequential.get_params()`

> Returns all the parameters which have been learnt by the network

> ***Parameters:*** *None*

> ***Returns:***

> *params*: This is a dictionary object containing parameters from all the layers. Names of the layers are used as keys

#### `Sequential.configure(optimizer, loss)`

> Configure the network's training process

> ***Parameters:***

> *optimizer*: This parameter takes an [optimizer](#tinynetoptimizers) object and uses it to train the network

> *loss*: The loss function to minimize when training the network. The possible values for this parameter can be seen [here](#loss-functions)

> ***Returns:*** *None*

#### `Sequential.fit(x, y, display='progress', epochs=100)`

> ***Parameters:***

> *x*, *y*: Feature and label vectors to learn network parameters. These vectors must be 2-D NumPy arrays of shape (n_pts, input_dim) and (n_pts, output_dim) respectively

> *display*: The manner in which training progress should be displayed. The possible values are 'progress' for displaying a progress bar and 'log' to print output line-by-line

> *epochs*: Number of passes to make over the dataset

> ***Returns:*** *None*

## tinynet.layers

* [Dense](#class-dense)
* [RBF](#class-rbf)
* [Dropout](#class-dropout)

### class Dense
#### `Dense(input_dim, output_dim, activation='sigmoid', name=None)`

> A fully connected layer

> ***Parameters:***

> *input_dim, output_dim*: Dimentions of the input to and output from the layer. input_dim is equal to the number of neurons in previous layer and output_dim is the number of neurons in this layer

> *activation*: The activation function to apply to this layer. Possible values can be seen [here](#activation-functions)

> *name*: A name for this layer. If nothing is specified then a name is automatically generated

> ***Returns:*** *None*

#### `Dense.get_params()`

> ***Parameters:*** *None*

> ***Returns:***

> *params*: A dictionary object containing the learnt weights and biases for this layer

### class RBF
#### `RBF(input_dim, output_dim, init_centers, name=None)`

> ***Parameters:***

> *input_dim, output_dim*: Dimensions of the input and output from the layer. The number of outputs is equal to the number of cluster centers learnt by the network

> *init_centers*: Initial values for cluster centers. This is 2-D NumPy array of shape (n_output, n_input). The centers can be randomly initialized or picked from the data but the user is strongly advised to use some intelligent guess of the cetern so that the network can learn effectively

> *name*: Name for the layer. If nothing is specified then it is automatically generated

> ***Returns:*** *None*

#### `RBF.get_params()`

> ***Parameters:*** *None*

> ***Returns:***

> *params*: A dictionary object containing the parameters learnt by the network

### class Dropout
#### `Dropout(input_dim, output_dim, ratio=0.5, name=None)`

> Dropout layer for regularization

> ***Parameters:***

> *input_dim, output_dim*: Dimentions of the input to and output from the layer. input_dim is equal to output_dim

> *ratio*: The dropout ratio, fractions of neurons to kill in each pass

> *name*: A name for this layer. If nothing is specified then a name is automatically generated

> ***Returns:*** *None*

#### `Dropout.get_params()`

> ***Parameters:*** *None*

> ***Returns:***

> *params*: A dictionary object containing the dropout ratio

## tinynet.optimizers

* [SGD](#class-sgd)
* [AdaGrad](#class-adagrad)
* [RMSProp](#class-rmsprop)
* [Adam](#class-adam)

### class SGD
#### `SGD(lr=1e-2, momentum=0.0, nesterov=False)`

> ***Parameters:***

> *lr*: Learning rate

> *momentum*

> *nesterov*: If true then the Nesterov momentum update is used in place of the regular momentum update
 
> ***Returns:*** *None*

### class AdaGrad
#### `AdaGrad(lr=1e-1)`

> ***Parameters:***

> *lr*: Learning rate

> ***Returns:*** *None*

### class RMSProp
#### `RMSProp(lr=1e-3, decay=0.9)`

> ***Parameters:***

> *lr*: Learning rate

> *decay*: The decay factor to forget the accumulated gradient

> ***Returns:*** *None*

### class Adam
#### `Adam(lr=1e-3, beta1=0.9, beta2=0.999)`

> ***Parameters:***

> *lr*: Learning rate

> *beta1*:

> *beta2*:

> ***Returns:*** *None*

## tinynet.utils

### Activation functions

* sigmoid
* softmax
* identity
* relu
* tanh
* softplus

### Loss functions

* sumsquared (squared L2 norm of error)
* crossentropy
* absdeviation (L1 norm of error)
