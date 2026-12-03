import numpy as np
from deep_learning.tensor.op import Op
from deep_learning.tensor.op import MULTIPLY
from deep_learning.tensor.op import PLUS
from deep_learning.tensor.tensor import Tensor

class Neuron:
  def __init__(
      self,
      weights: Tensor,
      bias: float,
      activation: Op | None = None,
  ):
    self.tensor_weights = Tensor(
        data=weights.data.T,
        label='w',
    )
    self.tensor_bias = Tensor(
        data=np.array([[bias]]),
        label='b',
    )

    self.label = 'neuron'

    self.activation = activation

  def build_graph(
      self,
      input: Tensor,
  ) -> Tensor:
    
    # TODO: make this assert better
    # assert tensor_inputs.data.shape[1] == self.tensor_weights.data.shape[0]

    # construct graph out of Tensors
    tensor_multiply = Tensor(
        label='w@x',
        op=MULTIPLY,
        children=[input, self.tensor_weights],
    )

    tensor_final = Tensor(
        label='w@x+b',
        op=PLUS,
        children=[tensor_multiply, self.tensor_bias],
    )

    if self.activation is not None:
      tensor_final = Tensor(
          label=self.activation.to_string(),
          op=self.activation,
          children=[tensor_final]
      )

    return tensor_final
