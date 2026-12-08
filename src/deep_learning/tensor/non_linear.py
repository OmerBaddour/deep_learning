from deep_learning.tensor.layer import Layer
from deep_learning.tensor.op import Op
from deep_learning.tensor.op import ReLU
from deep_learning.tensor.op import Tanh
from deep_learning.tensor.tensor import Tensor

class NonLinear(Layer):
  def __init__(
      self,
      op: Op,
  ):
    assert isinstance(op, ReLU) or isinstance(op, Tanh)
    self.op = op

  def build_graph(
      self,
      input: Tensor,
  ) -> Tensor:
    tensor_non_linear = Tensor(
        label=f'{self.op.to_string()}(x)',
        op=self.op,
        children=[input],
    )
    return tensor_non_linear

  def get_parameters(self) -> list[Tensor]:
    return []
