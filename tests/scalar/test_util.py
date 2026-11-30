from typing import Callable
from src.deep_learning.scalar.value import Value
from src.deep_learning.scalar.op import MULTIPLY
from src.deep_learning.scalar.op import PLUS
from src.deep_learning.scalar.util import draw
from src.deep_learning.scalar.util import zero_all_gradients
from src.deep_learning.scalar.util import mean_squared_error
from src.deep_learning.scalar.util import softmax
from src.deep_learning.scalar.util import cross_entropy
import pytest


@pytest.fixture
def simple_value_graph() -> Value:
  a = Value(2, label='a')
  b = Value(3, label='b')
  c = Value(label='c', children=[a, b], op=PLUS)

  d = Value(5, label='d')
  e = Value(6, label='e')
  f = Value(label='f', children=[d, e], op=MULTIPLY)

  L = Value(label='L', children=[c, f], op=PLUS)
  return L


@pytest.fixture
def simple_value_list() -> list[Value]:
  return [
      Value(1.0, label='a'),
      Value(2.0, label='b'),
      Value(1.0, label='c'),
  ]

def test_draw(simple_value_graph: Value) -> None:
  draw(simple_value_graph)


def test_zero_all_gradients(simple_value_graph: Value) -> None:
  simple_value_graph.forward()
  simple_value_graph.gradient = 1.0
  simple_value_graph.backward()
  
  visited: set[Value] = set()
  def _assert_gradient_condition(root: Value, condition: Callable[[Value], bool], visited: set[Value]) -> None:
    if root in visited:
      return
    assert condition(root)
    visited.add(root)
    for child in root.children:
      _assert_gradient_condition(child, condition, visited)
  
  def gradient_is_set(value: Value) -> bool:
    return value.gradient != 0.0
  
  _assert_gradient_condition(simple_value_graph, gradient_is_set, visited)

  zero_all_gradients(simple_value_graph)

  def gradient_is_unset(value: Value) -> bool:
    return value.gradient == 0.0
  
  visited: set[Value] = set()
  _assert_gradient_condition(simple_value_graph, gradient_is_unset, visited)


def test_sum_mean_squared_error(simple_value_list: list[Value]) -> None:
  outputs = [Value(value.data + 1) for value in simple_value_list]
  predicted_outputs = simple_value_list
  error_value = mean_squared_error(
      outputs,
      predicted_outputs,
  )
  error_value.forward()
  assert error_value.data == 1.0


def test_softmax(simple_value_list: list[Value]) -> None:
  inputs = simple_value_list
  outputs = softmax(inputs)
  final = Value(
      label=PLUS.to_string(),
      op=PLUS,
      children=outputs,
  )
  final.forward()

  assert len(outputs) == len(inputs)
  assert sum([output.data for output in outputs]) == pytest.approx(1)
  for output in outputs:
    assert 0 <= output.data <= 1
  

def test_cross_entropy(simple_value_list: list[Value]) -> None:
  # self cross entropy should be the minimum
  distribution = softmax(simple_value_list)
  for value in distribution:
    value.forward()

  self_cross_entropy = cross_entropy(
      distribution=distribution,
      predicted_distribution=distribution,
  )
  self_cross_entropy.forward()

  other_distribution = softmax([Value(value.data ** 2) for value in simple_value_list])
  for value in other_distribution:
    value.forward()
  other_cross_entropy = cross_entropy(
      distribution=distribution,
      predicted_distribution=other_distribution,
  )
  other_cross_entropy.forward()

  assert self_cross_entropy.data < other_cross_entropy.data
