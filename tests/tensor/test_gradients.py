'''
Gradient checks: compare backward() with finite differences.

Nudge one input entry by +h and -h, and see how much the output moves. That slope is
the numeric gradient, and it should match what backward() says.
Explainer: https://claude.ai/artifact/EdNtKtRXfcM1dG2Nuc8Mdv
'''
import random
import numpy as np
import pytest
from deep_learning.tensor.linear import Linear
from deep_learning.tensor.non_linear import NonLinear
from deep_learning.tensor.op import MINUS, MULTIPLY, PLUS, RELU, SOFTMAX_CROSS_ENTROPY_MEAN, TANH
from deep_learning.tensor.op import MeanAxis, Op, PlusAxis, Power
from deep_learning.tensor.sequential import Sequential
from deep_learning.tensor.tensor import Tensor
from deep_learning.tensor.util import mean_squared_error

H = 1e-6


def numerical_gradient(f, x: np.ndarray) -> np.ndarray:
  '''
  Slope of f() as each entry of x is nudged by +H and -H. x is changed in place, then restored
  '''
  gradient = np.zeros_like(x)
  for i in np.ndindex(x.shape):
    old = x[i]
    x[i] = old + H
    plus = f()
    x[i] = old - H
    minus = f()
    x[i] = old
    gradient[i] = (plus - minus) / (2 * H)
  return gradient


rng = np.random.default_rng(0)
randn = rng.standard_normal

CASES: dict[str, tuple[Op, list[np.ndarray]]] = {
  'plus': (PLUS, [randn((4, 3)), randn((4, 3))]),
  'plus bias': (PLUS, [randn((4, 3)), randn(3)]),  # broadcast: checks sum_to_shape
  'minus': (MINUS, [randn((4, 3)), randn((4, 3))]),
  'minus bias': (MINUS, [randn((4, 3)), randn(3)]),
  'multiply': (MULTIPLY, [randn((2, 3)), randn((3, 4))]),  # non-square, so a missing .T fails
  'power': (Power(3), [randn((4, 3))]),
  'plus axis 0': (PlusAxis(0), [randn((4, 3))]),
  'plus axis 1': (PlusAxis(1), [randn((4, 3))]),
  'mean axis 0': (MeanAxis(0), [randn((4, 3))]),
  'mean axis 1': (MeanAxis(1), [randn((4, 3))]),
  'tanh': (TANH, [randn((4, 3))]),
  'relu': (RELU, [randn((4, 3))]),
  'softmax cross entropy': (SOFTMAX_CROSS_ENTROPY_MEAN, [randn((4, 3)), np.eye(3)[[0, 2, 1, 0]]]),
}


@pytest.mark.parametrize('name', CASES)
def test_op_gradient(name: str):
  op, inputs = CASES[name]

  # the output is a tensor, so collapse it to one number with a random upstream gradient G
  G = randn(np.shape(op.forward(inputs)))
  loss = lambda: np.sum(op.forward(inputs) * G)

  gradients = op.backward(inputs, G)
  for x, gradient in zip(inputs, gradients, strict=True):
    np.testing.assert_allclose(gradient, numerical_gradient(loss, x), rtol=1e-5, atol=1e-7)


def test_mlp_gradient():
  '''
  The whole graph: Tensor.backward() should give every parameter its numeric gradient
  '''
  random.seed(0)
  model = Sequential([Linear(3, 4), NonLinear(TANH), Linear(4, 2)])
  x = Tensor(randn((5, 3)))
  y = Tensor(randn((5, 2)))
  loss = mean_squared_error(y, model.build_graph(x))

  loss.forward().backward()
  for parameter in model.get_parameters():
    numeric = numerical_gradient(lambda: loss.forward().data, parameter.data)
    np.testing.assert_allclose(parameter.gradient, numeric, rtol=1e-5, atol=1e-7)
