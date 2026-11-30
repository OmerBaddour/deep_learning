import math
import random

import pytest

from src.deep_learning.scalar.layer import Layer
from src.deep_learning.scalar.layer import get_layer
from src.deep_learning.scalar.neuron import Neuron
from src.deep_learning.scalar.op import TANH
from src.deep_learning.scalar.value import Value


@pytest.fixture
def simple_layer() -> Layer:
  # Weights/biases are integers (not realistic init values) so the expected
  # dot products are checkable by eye. Sensible init lives in get_random_layer.
  return Layer(
      neurons=[
          Neuron(weights=[1.0, 2.0, 3.0], bias=5.0, activation=TANH),
          Neuron(weights=[3.0, 1.0, 2.0], bias=6.0, activation=TANH),
          Neuron(weights=[2.0, 3.0, 1.0], bias=-7.0, activation=TANH),
      ],
  )


def data(values: list[Value]) -> list[float]:
  '''forward() returns Values; tests care about the underlying floats.'''
  return [v.data for v in values]


# --- construction invariants ---

def test_empty_neurons_rejected():
  with pytest.raises(AssertionError):
    Layer(neurons=[])


def test_mismatched_weight_counts_rejected():
  with pytest.raises(AssertionError):
    Layer(
        neurons=[
            Neuron(weights=[1.0, 2.0], bias=0.0),
            Neuron(weights=[1.0, 2.0, 3.0], bias=0.0),
        ],
    )


def test_num_neuron_weights_inferred(simple_layer: Layer):
  assert simple_layer.num_neuron_weights == 3


# --- forward: shape contract ---

def test_forward_returns_one_value_per_neuron(simple_layer: Layer):
  outputs = simple_layer.build_graph([1.0, 2.0, 3.0])
  assert len(outputs) == 3
  assert all(isinstance(o, Value) for o in outputs)


def test_forward_rejects_wrong_input_length(simple_layer: Layer):
  with pytest.raises(AssertionError):
    simple_layer.build_graph([1.0, 2.0])  # layer expects 3 inputs


# --- forward: numerics ---

def test_zero_input_yields_tanh_of_bias(simple_layer: Layer):
  # w . 0 + b == b, so each output is tanh(bias)
  outputs = simple_layer.build_graph([0.0, 0.0, 0.0])
  for output in outputs:
    output.forward()
  assert data(outputs) == pytest.approx([
      TANH.forward([5.0]),
      TANH.forward([6.0]),
      TANH.forward([-7.0]),
  ])


def test_known_dot_products(simple_layer: Layer):
  outputs = simple_layer.build_graph([1.0, 2.0, 3.0])
  for output in outputs:
    output.forward()
  assert data(outputs) == pytest.approx([
      TANH.forward([1 + 4 + 9 + 5.0]),    # 19
      TANH.forward([3 + 2 + 6 + 6.0]),    # 17
      TANH.forward([2 + 6 + 3 - 7.0]),    # 4
  ])


def test_outputs_are_bounded_by_tanh_range(simple_layer: Layer):
  # Example of the saturated regime training wants to AVOID (gradients ~0),
  # here just to confirm tanh saturates rather than overflowing.
  outputs = simple_layer.build_graph([1e6, 1e6, 1e6])
  for output in outputs:
    output.forward()
    assert -1.0 <= output.data <= 1.0
    assert output.data == pytest.approx(1.0)  # all weights positive -> +1


def test_accepts_value_inputs(simple_layer: Layer):
  # forward should treat raw floats and Value inputs identically
  floats = simple_layer.build_graph([1.0, 2.0, 3.0])
  for output in floats:
    output.forward()

  values = simple_layer.build_graph([Value(1.0), Value(2.0), Value(3.0)])
  for output in values:
    output.forward()

  assert data(values) == pytest.approx(data(floats))


# --- get_random_layer ---

def test_random_layer_dimensions():
  layer = get_layer(num_weights_per_neuron=5, num_neurons=4)
  assert isinstance(layer, Layer)
  assert len(layer.neurons) == 4
  assert layer.num_neuron_weights == 5
  assert all(len(n.weights) == 5 for n in layer.neurons)


def test_random_layer_biases_zero():
  layer = get_layer(num_weights_per_neuron=4, num_neurons=3)
  assert all(n.bias == 0.0 for n in layer.neurons)


def test_random_layer_is_deterministic_under_seed():
  random.seed(0)
  a = get_layer(num_weights_per_neuron=3, num_neurons=2)
  random.seed(0)
  b = get_layer(num_weights_per_neuron=3, num_neurons=2)
  a_weights = [n.weights for n in a.neurons]
  b_weights = [n.weights for n in b.neurons]
  assert a_weights == b_weights
