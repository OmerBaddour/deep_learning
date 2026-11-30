from deep_learning.scalar.layer import Layer
from deep_learning.scalar.value import Value

class MultiLayerPerceptron:
  def __init__(
      self,
      layers: list[Layer],
  ):
    self.layers = layers

    assert len(self.layers) > 0
    for i in range(0, len(self.layers) - 1):
      assert len(self.layers[i].neurons) == len(self.layers[i+1].neurons[0].weights), f'{len(self.layers[i].neurons)=} {len(self.layers[i+1].neurons[0].weights)=}'

  def build_graph(
      self,
      inputs: list[float | Value],
  ) -> list[Value]:
    assert len(inputs) == len(self.layers[0].neurons[0].weights)

    current_input: list[float | Value] = inputs
    for i in range(0, len(self.layers) - 1):
      current_input = self.layers[i].build_graph(current_input)
    return self.layers[-1].build_graph(current_input)
