import math
import random
from graphviz import Digraph
from deep_learning.tensor.tensor import Tensor
from deep_learning.tensor.op import PlusAxis
from deep_learning.tensor.op import MINUS
from deep_learning.tensor.op import SOFTMAX_CROSS_ENTROPY_MEAN
from deep_learning.tensor.op import Power
from deep_learning.tensor.op import MeanAxis


def _escape(value: object) -> str:
  '''
  Escape characters graphviz `record` labels treat as syntax ({ } | < > ")
  '''
  text = str(value).replace('\\', '\\\\')
  for char in '{}|<>"':
    text = text.replace(char, '\\' + char)
  return text


def draw(root: Tensor) -> Digraph:
  '''
  Draw graph of Tensor nodes
  '''
  dot = Digraph(graph_attr={'rankdir': 'LR'})
  seen = set()
  def build(v: Tensor):
    if id(v) in seen:
      return
    seen.add(id(v))
    dot.node(str(id(v)), f'{_escape(v.label)} | data {_escape(v.data)} | gradient {_escape(v.gradient)}', shape='record')
    if v.op:
      dot.node(str(id(v)) + v.op.to_string(), v.op.to_string())
      dot.edge(str(id(v)) + v.op.to_string(), str(id(v)))
    for child in v.children:
      build(child)
      dot.edge(str(id(child)), str(id(v)) + v.op.to_string())
  build(root)
  return dot


def random_uniform(lower: float, upper: float) -> float:
  '''
  Random uniform float between specified bounds
  '''
  return random.uniform(lower, upper)


def xavier_uniform(num_inputs: float, num_outputs: float) -> float:
  '''
  Xavier uniform float given num_inputs and num_outputs
  '''
  bound = math.sqrt(6.0 / (num_inputs + num_outputs))
  return random_uniform(-bound, bound)


def zero_all_gradients(root: Tensor) -> None:
  '''
  Zero (None) all gradients of all Tensors recursing from the root
  '''
  visited: set[Tensor] = set()
  
  def _traverse(root: Tensor, visited: set[Tensor]) -> None:
    if root in visited:
      return
    root.gradient = None
    visited.add(root)
    for child in root.children:
      _traverse(child, visited)
  
  _traverse(root, visited)

def mean_squared_error(
    outputs: Tensor,
    predicted_outputs: Tensor,
) -> Tensor:
  '''
  Build Tensor graph for mean squared error
  '''  
  tensor_minus = Tensor(
      label='MSE_minus',
      op=MINUS,
      children=[outputs, predicted_outputs],
  )

  tensor_squared = Tensor(
      label='MSE_squared',
      op=Power(2),
      children=[tensor_minus],
  )

  tensor_plus = Tensor(
      label='MSE_plus',
      op=PlusAxis(1),
      children=[tensor_squared],
  )

  tensor_mean = Tensor(
      label='MSE_mean',
      op=MeanAxis(0),
      children=[tensor_plus],
  )

  return tensor_mean

def softmax_cross_entropy_mean(
    outputs: Tensor,
    predicted_outputs: Tensor,
) -> Tensor:
  return Tensor(
      label='softmax_cross_entropy_mean',
      op=SOFTMAX_CROSS_ENTROPY_MEAN,
      children=[predicted_outputs, outputs],
  )
