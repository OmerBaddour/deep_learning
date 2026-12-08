import numpy as np
from deep_learning.tensor.linear import Layer
from deep_learning.tensor.tensor import Tensor

class Sequential:
  def __init__(
      self,
      layers: list[Layer],
  ):
    self.layers = layers

  def build_graph(
      self,
      input: Tensor,
  ) -> Tensor:
    current_input = input
    for i in range(0, len(self.layers) - 1):
      current_input = self.layers[i].build_graph(current_input)
    return self.layers[-1].build_graph(current_input)

  def get_parameters(self) -> list[Tensor]:
    parameters: list[Tensor] = []
    for layer in self.layers:
      parameters.extend(layer.get_parameters())
    return parameters
