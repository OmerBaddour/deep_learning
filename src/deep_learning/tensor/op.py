from abc import ABC
from abc import abstractmethod
import numpy as np

class Op(ABC):
  '''
  Base class for all ops in the tensor engine.

  Conventions:
    - forward(inputs): return the op's output, given the children's data (in child order)
    - backward(inputs, output_gradient): return one gradient per input, in the same
      order as `inputs`. Each gradient has the same shape as the input it came from.
  '''
  @abstractmethod
  def to_string(self) -> str:
    raise NotImplementedError()
  
  @abstractmethod
  def forward(self, inputs: list[np.ndarray]) -> np.ndarray:
    raise NotImplementedError()

  @abstractmethod
  def backward(self, inputs: list[np.ndarray], output_gradient: np.ndarray) -> list[np.ndarray]:
    raise NotImplementedError()


class Plus(Op):
  '''
  n-ary `PLUS`, with numpy broadcasting (e.g. matrix + matrix, or (B, H) + (H,) bias)
  '''
  def to_string(self) -> str:
    return '+'

  def forward(self, inputs: list[np.ndarray]) -> np.ndarray:
    return sum(inputs)

  def backward(
      self,
      inputs: list[np.ndarray],
      output_gradient: np.ndarray,
  ) -> list[np.ndarray]:

    def sum_to_shape(gradient: np.ndarray, shape: tuple[int, ...]) -> np.ndarray:
      '''
      Sum `gradient` down to `shape`, undoing numpy broadcasting in the forward pass.

      If an input was broadcast (stretched) to a bigger shape, each of its entries was used
      several times, so its gradient is the sum of the gradients of all those copies.
      e.g. bias (H,) broadcast to (B, H): gradient (B, H) -> sum over axis 0 -> (H,)
      '''
      # sum away axes that numpy added on the left
      while gradient.ndim > len(shape):
        gradient = gradient.sum(axis=0)
      # sum (keeping the axis) wherever the input had size 1 but was stretched
      for axis, size in enumerate(shape):
        if size == 1:
          gradient = gradient.sum(axis=axis, keepdims=True)
      return gradient
    
    return [sum_to_shape(output_gradient, input_matrix.shape) for input_matrix in inputs]


class PlusAxis(Op):
  '''
  Sum over an axis
  '''
  arity = 1

  def __init__(self, axis: int):
      self.axis = axis

  def to_string(self) -> str:
      return f'+ (axis {self.axis})'
  
  def forward(self, inputs: list[np.ndarray]) -> np.ndarray:
    assert len(inputs) == self.arity
    return np.sum(inputs[0], axis=self.axis)

  def backward(
      self,
      inputs: list[np.ndarray],
      output_gradient: np.ndarray,
  ) -> list[np.ndarray]:
    assert len(inputs) == self.arity
    # every element summed into an output gets that output's gradient:
    # put the summed axis back as size 1, then smear it to the input's shape
    gradient = np.expand_dims(output_gradient, self.axis)
    return [np.broadcast_to(gradient, inputs[0].shape)]


# TODO: check
class Minus(Op):
  '''
  `MINUS`, with numpy broadcasting (e.g. matrix - matrix, or (B, H) - (H,) bias)
  '''
  arity = 2

  def to_string(self) -> str:
    return '-'

  def forward(self, inputs: list[np.ndarray]) -> np.ndarray:
    assert len(inputs) == self.arity
    return inputs[0] - inputs[1]

  def backward(
      self,
      inputs: list[np.ndarray],
      output_gradient: np.ndarray,
  ) -> list[np.ndarray]:
    assert len(inputs) == self.arity

    def sum_to_shape(gradient: np.ndarray, shape: tuple[int, ...]) -> np.ndarray:
      '''
      Sum `gradient` down to `shape`, undoing numpy broadcasting in the forward pass.

      If an input was broadcast (stretched) to a bigger shape, each of its entries was used
      several times, so its gradient is the sum of the gradients of all those copies.
      e.g. bias (H,) broadcast to (B, H): gradient (B, H) -> sum over axis 0 -> (H,)
      '''
      # sum away axes that numpy added on the left
      while gradient.ndim > len(shape):
        gradient = gradient.sum(axis=0)
      # sum (keeping the axis) wherever the input had size 1 but was stretched
      for axis, size in enumerate(shape):
        if size == 1:
          gradient = gradient.sum(axis=axis, keepdims=True)
      return gradient
    
    return [
        sum_to_shape(output_gradient, inputs[0].shape),
        -sum_to_shape(output_gradient, inputs[1].shape),
    ]


class Multiply(Op):
  '''
  Multiply two `np.ndarray`s together (matrix product)
  '''
  def to_string(self) -> str:
    return '*'
  
  def forward(self, inputs: list[np.ndarray]) -> np.ndarray:
    a, b = inputs
    # assert a.shape[1] == b.shape[0], f'{a.shape[1] == b.shape[0]}'
    return a @ b

  def backward(
      self,
      inputs: list[np.ndarray],
      output_gradient: np.ndarray,
  ) -> list[np.ndarray]:
    '''
    Return a.gradient, b.gradient given output_gradient that comes from backwards
    '''
    a, b = inputs
    assert a.shape[1] == b.shape[0]
    assert output_gradient.shape[0] == a.shape[0] and output_gradient.shape[1] == b.shape[1]

    return [
        output_gradient @ b.T,  # a.gradient
        a.T @ output_gradient,  # b.gradient
    ]


# TODO: check
class Power(Op):
  '''
  Raise a variable to a constant power
  '''

  arity = 1

  def __init__(self, exponent: float | int):
    self.exponent = exponent

  def to_string(self) -> str:
    return f'power({self.exponent})'
  
  def forward(self, inputs: list[np.ndarray]) -> np.ndarray:
    assert len(inputs) == self.arity
    return np.power(inputs[0], self.exponent)
  
  def backward(self, inputs: list[np.ndarray], output_gradient: np.ndarray) -> list[np.ndarray]:
    assert len(inputs) == self.arity
    return [output_gradient * (self.exponent * Power(self.exponent - 1).forward([inputs[0]]))]


# TODO: check
class MeanAxis(Op):
  
  arity = 1

  def __init__(self, axis: int):
      self.axis = axis

  def to_string(self) -> str:
    return f'mean axis {self.axis}'

  def forward(self, inputs: list[np.ndarray]) -> np.ndarray:
    assert len(inputs) == self.arity
    return np.mean(inputs[0], axis=self.axis)

  def backward(
      self,
      inputs: list[np.ndarray],
      output_gradient: np.ndarray,
  ) -> list[np.ndarray]:
    assert len(inputs) == self.arity
    # same as `PlusAxis`, but each element only counts 1/N towards its mean
    gradient = np.expand_dims(output_gradient, self.axis)
    return [np.broadcast_to(gradient, inputs[0].shape) / inputs[0].shape[self.axis]]


class Tanh(Op):
  def to_string(self) -> str:
    return 'tanh'

  def forward(self, inputs: list[np.ndarray]) -> np.ndarray:
    a = inputs[0]
    return np.tanh(a)

  def backward(
      self,
      inputs: list[np.ndarray],
      output_gradient: np.ndarray,
  ) -> list[np.ndarray]:
    a = inputs[0]
    return [output_gradient * (1 - np.tanh(a) ** 2)]

class ReLU(Op):
  def to_string(self) -> str:
    return 'relu'

  def forward(self, inputs: list[np.ndarray]) -> np.ndarray:
    a = inputs[0]
    return np.maximum(0, a)

  def backward(
      self,
      inputs: list[np.ndarray],
      output_gradient: np.ndarray,
  ) -> list[np.ndarray]:
    a = inputs[0]
    return [output_gradient * (a > 0)]

class SoftmaxCrossEntropyMean(Op):
  '''
  Fused Softmax -> CrossEntropy -> Mean (over the batch).

  forward: scalar loss, the mean of per-sample losses over the batch
  backward: one gradient per input, in child order
  '''
  def to_string(self) -> str:
    return 'softmax_cross_entropy_mean'

  def _softmax(self, a: np.ndarray) -> np.ndarray:
    ## trick: subtract the max from each value before exponentiation to prevent overflow
    exponentials = np.exp(a - a.max(axis=1, keepdims=True))
    exponentials_sum = np.sum(exponentials, axis=1, keepdims=True)
    return exponentials / exponentials_sum

  def forward(self, inputs: list[np.ndarray]) -> np.ndarray:
    a, distribution = inputs
    assert a.shape == distribution.shape

    # compute softmax
    predicted_distribution = self._softmax(a)

    # compute cross entropy, per sample, then average over the batch
    per_sample_loss = -np.sum(distribution * np.log(predicted_distribution), axis=1)
    return np.mean(per_sample_loss)

  def backward(
      self,
      inputs: list[np.ndarray],
      output_gradient: np.ndarray,
  ) -> list[np.ndarray]:
    a, distribution = inputs
    assert a.shape == distribution.shape

    # compute softmax
    predicted_distribution = self._softmax(a)

    batch_size = a.shape[0]
    return [
        output_gradient * (predicted_distribution - distribution) / batch_size,  # a.gradient
        output_gradient * (-np.log(predicted_distribution) / batch_size),        # distribution.gradient
    ]


PLUS = Plus()
MINUS = Minus()
MULTIPLY = Multiply()
TANH = Tanh()
RELU = ReLU()
SOFTMAX_CROSS_ENTROPY_MEAN = SoftmaxCrossEntropyMean()
