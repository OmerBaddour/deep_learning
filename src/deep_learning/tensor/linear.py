import numpy as np
from typing import Callable
from deep_learning.tensor.layer import Layer
from deep_learning.tensor.op import MULTIPLY
from deep_learning.tensor.op import PLUS
from deep_learning.tensor.tensor import Tensor
from deep_learning.tensor.util import xavier_uniform

class Linear(Layer):
  def __init__(
      self,
      num_weights_per_neuron: int,
      num_neurons: int,
      # called as fn(num_inputs, num_outputs). scales the weights to the layer's width
      fn_weight_initializer: Callable[[int, int], float] = xavier_uniform,
  ):
    assert num_weights_per_neuron > 0
    self.num_weights_per_neuron = num_weights_per_neuron

    assert num_neurons > 0
    self.num_neurons = num_neurons

    self.tensor_weights = Tensor(
        data=np.array([
            [fn_weight_initializer(num_weights_per_neuron, num_neurons) for _ in range(num_weights_per_neuron)]   # one neuron's weights
            for _ in range(num_neurons)                                                                           # across neurons
        ]).T,  # (num_neurons, num_inputs) -> (num_inputs, num_neurons)
    )

    self.tensor_bias = Tensor(np.zeros(num_neurons))


  def build_graph(
      self,
      input: Tensor,
  ) -> Tensor:
    tensor_multiply = Tensor(
        label='w@x',
        op=MULTIPLY,
        children=[input, self.tensor_weights],
    )
    tensor_plus = Tensor(
        label='w@x+b',
        op=PLUS,
        children=[tensor_multiply, self.tensor_bias],
    )
    return tensor_plus

  def get_parameters(self) -> list[Tensor]:
    return [self.tensor_weights, self.tensor_bias]
