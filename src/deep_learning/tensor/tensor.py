from __future__ import annotations
from deep_learning.tensor.op import Op
import numpy as np

class Tensor:
  def __init__(
      self,
      data: np.ndarray | None = None,  # None for op nodes, populated by `forward()`
      label: str = '',
      op: Op | None = None,
      children: list[Tensor] | None = None,
  ):
    self.data = data
    self.label = label
    self.op = op
    self.children = [] if children is None else children

    # PyTorch style: None means "no gradient has flowed here yet". the first incoming
    # gradient in `backward()` defines the shape, so op nodes needn't know their shape
    # at construction. zero gradients between steps by setting them back to None
    self.gradient: np.ndarray | None = None

  def __repr__(self) -> str:
    return f'{self.__class__.__name__}({self.__dict__})'

  def forward(self) -> Tensor:
    visited: set[Tensor] = set()

    def _traverse(node: Tensor, visited: set[Tensor]) -> None:
      if node in visited:
        return
      elif len(node.children) == 0:
        visited.add(node)
        return
      else:
        for child in node.children:
          _traverse(child, visited)
        node.data = node.op.forward([child.data for child in node.children])
        visited.add(node)
    
    _traverse(self, visited)
    return self

  def backward(self) -> None:
    # topologically sort graph
    topologically_sorted_graph: list[Tensor] = []
    visited: set[Tensor] = set()
    
    def _traverse(
        node: Tensor,
        topologically_sorted_graph: list[Tensor],
        visited: set[Tensor],
    ) -> None:
      # NOTE: assume acyclic for simplicity
      if node in visited:
        return
      elif len(node.children) == 0:
        visited.add(node)
        topologically_sorted_graph.append(node)
      else:
        for child in node.children:
          _traverse(child, topologically_sorted_graph, visited)
        visited.add(node)
        topologically_sorted_graph.append(node)
    _traverse(self, topologically_sorted_graph, visited)

    # seed the root: d(root)/d(root) = 1, same shape as root
    if self.gradient is None:
      self.gradient = np.ones_like(self.data)

    for node in reversed(topologically_sorted_graph):
      if len(node.children) > 0:
        children_gradients = node.op.backward([child.data for child in node.children], node.gradient)
        zipped: list[tuple[Tensor, np.ndarray]] = zip(node.children, children_gradients, strict=True)
        for child, child_gradient in zipped:
          if child.gradient is None:
            # copy: ops may return an array they don't own (e.g. `Plus` returns
            # `output_gradient` itself), and a later `+=` would mutate it in place
            child.gradient = child_gradient.copy()
          else:
            child.gradient += child_gradient
