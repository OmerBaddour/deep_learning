import numpy as np
from deep_learning.tensor.layer import Layer
from deep_learning.tensor.tensor import Tensor

class MultiLayerPerceptron:
  def __init__(
      self,
      layers: list[Layer],
  ):
    self.layers = layers

    assert len(self.layers) > 0
    for i in range(0, len(self.layers) - 1):
      assert len(self.layers[i].neurons) == self.layers[i+1].neurons[0].tensor_weights.data.shape[0], f'{len(self.layers[i].neurons)=} {self.layers[i+1].neurons[0].tensor_weights.data.shape[0]=}'

  def build_graph(
      self,
      input: Tensor,
  ) -> list[Tensor]:
    current_input = input
    for i in range(0, len(self.layers) - 1):
      current_input = self.layers[i].build_graph(current_input)
    return self.layers[-1].build_graph(current_input)
