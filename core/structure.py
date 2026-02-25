from typing import List, Iterable, Union
from .layers import AnisotropicLayer


class Structure:
    def __init__(self):
        self.layers: List[AnisotropicLayer] = []

    def add(self, layers: Union[AnisotropicLayer, Iterable[AnisotropicLayer]]):
        """
        Add one layer or an iterable of layers.
        """
        if isinstance(layers, Iterable):
            self.layers.extend(layers)
        else:
            self.layers.append(layers)
        return self

    def repeat(self, N: int):
        self.layers = self.layers * N
        return self
    
    def reverse(self):
        """
        Returns a new Structure with reversed layer order.
        """
        s = Structure()
        s.layers = list(reversed(self.layers))
        return s

    def __reversed__(self):
        return self.reverse()

    def __invert__(self):
        """
        Allows:  new_struct = ~structure
        """
        return self.reverse()
    
    def __iter__(self):
        return iter(self.layers)

    def __len__(self):
        return len(self.layers)
