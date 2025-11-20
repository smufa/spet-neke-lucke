import jax.numpy as jnp

class Group:
    def __init__(self, *elements, style='parallel'):
        self.elements = list(elements)
        self.style = style

    def send(self, data):
        if self.style == 'parallel':
            for el in self.elements:
                el.send(data)
        elif self.style == 'sequential':
            for el, chunk in zip(self.elements, jnp.array_split(data, len(self.elements), axis=1)):
                el.send(chunk)
