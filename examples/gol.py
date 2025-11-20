from lib.timing import fps
from lib.ledbar import LedBar
from lib.group import Group
import jax.numpy as jnp
from jax.scipy.signal import convolve
import jax.lax as lax

ledbars = [
    # LedBar(1, 100),
    # LedBar(2, 100),
    LedBar(4, 100),
    LedBar(3, 100),
    # LedBar(5, 100),
    # LedBar(6, 100),
    LedBar(7, 100),
    # LedBar(8, 100),
    # LedBar(9, 100),
    ]

all = Group(*ledbars, style='sequential')


data = jnp.zeros((3,300), dtype=int)
# data = jnp.ones((3,300), dtype=float)
lin = jnp.linspace(0,1,300)
data = data.at[2, 50].set(1)

@fps(10) 
def main_loop():
    global data
    left = convolve(jnp.pad(data[2], (1,1)).at[0].set(data[2, -1]).at[-1].set(data[2, 0]), jnp.array([1, 0, 0]), mode='valid').astype(int)
    center = data[2]
    right = convolve(jnp.pad(data[2], (1,1)).at[0].set(data[2, -1]).at[-1].set(data[2, 0]), jnp.array([0, 0, 1]), mode='valid').astype(int)
    out = data[2].copy()
    out = jnp.where((left==1).astype(int) + (center==1).astype(int) + (right==1).astype(int) == 3, 0, out)
    out = jnp.where((left==1).astype(int) + (center==1).astype(int) + (right==0).astype(int) == 3, 1, out)
    out = jnp.where((left==1).astype(int) + (center==0).astype(int) + (right==1).astype(int) == 3, 0, out)
    out = jnp.where((left==1).astype(int) + (center==0).astype(int) + (right==0).astype(int) == 3, 1, out)
    out = jnp.where((left==0).astype(int) + (center==1).astype(int) + (right==1).astype(int) == 3, 0, out)
    out = jnp.where((left==0).astype(int) + (center==1).astype(int) + (right==0).astype(int) == 3, 1, out)
    out = jnp.where((left==0).astype(int) + (center==0).astype(int) + (right==1).astype(int) == 3, 1, out)
    out = jnp.where((left==0).astype(int) + (center==0).astype(int) + (right==0).astype(int) == 3, 0, out)
    data = data.at[2].set(out)
    print("bu")
    
    # data = data.at[0].set(convolve(data[0], jnp.array([0, 0.4, 0]), mode='same'))
    data = data.at[1].set(0)
    # data = data.at[2].set(0.1)
    all.send(data)