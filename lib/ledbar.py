import jax.numpy as jnp
from matplotlib.colors import hsv_to_rgb
import sacn

sender: sacn.sACNsender = sacn.sACNsender(
    bind_address="0.0.0.0", source_name="Best lighting software",
    bind_port=1234
)
sender.start()
# sender.manual_flush = True

class LedBar:
    def __init__(self, universe: int, length: int, offset: int = 0):
        self.universe = universe
        sender.activate_output(universe)
        sender[universe].multicast = True
        self.length = length
        self.offset = offset

    @property
    def empty(self):
        return jnp.zeros((3, self.length))

    def send(self, data):
        if data.shape[0] != self.length:
            # Interpolate data to self.length
            in_hsv = jnp.linspace(0, 1, data.shape[1])
            out_hsv = jnp.linspace(0, 1, self.length)
            # Interpolate each column (HSV component) separately
            data = jnp.stack([jnp.interp(out_hsv, in_hsv, row) for row in data], axis=0)

        sender[self.universe].dmx_data = (jnp.pad(
                (hsv_to_rgb(jnp.clip(data, 0.0, 1.0).T).flatten() * 255).astype(
                    jnp.uint8
                ),
                (self.offset, 512 - 3 * self.length - self.offset),
                mode="constant",
                constant_values=0,
            )
        ).tobytes()
        # sender.flush()
