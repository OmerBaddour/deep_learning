from abc import ABC
from abc import abstractmethod
from deep_learning.tensor.tensor import Tensor

class Layer(ABC):
  @abstractmethod
  def build_graph(self, input: Tensor) -> Tensor:
    raise NotImplementedError()

  @abstractmethod
  def get_parameters(self) -> list[Tensor]:
    raise NotImplementedError()
