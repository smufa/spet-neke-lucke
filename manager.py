from lib.timing import fps
from lib.ledbar import LedBar
from lib.group import Group
import jax.numpy as jnp
import jax.lax as lax
from lib.media import MicGain, MicFourier

ledbars = [
    # LedBar(1, 100),
    # LedBar(2, 100),
    LedBar(3, 100),
    # LedBar(5, 100),
    # LedBar(6, 100),
    LedBar(7, 100),
    LedBar(4, 100),
    # LedBar(8, 100),
    # LedBar(9, 100),
    ]

all = Group(*ledbars, style='sequential')

mic = MicFourier(300)
# data = jnp.zeros((3,400), dtype=int)
data = jnp.ones((3,30), dtype=float)
# lin = jnp.linspace(0,1,300)

@fps(30) 
def main_loop():
    # print("buu")
    global data
    # print()
    data = data.at[2].set((mic()[:30]+60)/60)
    # print("a")
    all.send(data)