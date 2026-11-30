from dataclasses import asdict
import json

import numpy as np

from .model import make_grid


def save_history(path, states, p):
    np.savez(path, x=make_grid(p), times=np.arange(p.steps + 1) * p.dt,
             states=states, dx=p.dx, parameters=json.dumps(asdict(p)))
