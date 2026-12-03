import numpy as np
from typing import Callable
from deep_learning.tensor.neuron import Neuron
from deep_learning.tensor.op import Op
from deep_learning.tensor.tensor import Tensor
from deep_learning.tensor.util import random_uniform

class Layer:
  def __init__(
      self,
      neurons: list[Neuron],
  ):
    self.neurons = neurons
    
    assert len(neurons) > 0
    self.num_neuron_weights = neurons[0].tensor_weights.data.shape[0]
    
    for neuron in self.neurons:
      assert neuron.tensor_weights.data.shape[0] == self.num_neuron_weights
  
  def build_graph(
      self,
      input: Tensor,
  ) -> list[Tensor]:

    outputs: list[Tensor] = []
    for neuron in self.neurons:
      outputs.append(neuron.build_graph(input))
    return outputs

def get_layer(
    num_weights_per_neuron: int,
    num_neurons: int,
    activation: Op | None = None,
    fn_weight_initializer: Callable[[], float] | None = None
) -> Layer:
  '''
  num_weights_per_neuron is the number of *inputs* per neuron
  num_neurons is the number of *outputs* of the layer
  '''
  default_fn_weight_initializer = lambda: random_uniform(-1, 1)
  fn_weight_initializer = fn_weight_initializer or default_fn_weight_initializer

  neurons: list[Neuron] = []
  for _ in range(num_neurons):
    neurons.append(
        Neuron(
            weights=Tensor(data=np.array([[fn_weight_initializer() for _ in range(num_weights_per_neuron)]])),
            bias=0.0,
            activation=activation,
        )
    )
  return Layer(neurons)
