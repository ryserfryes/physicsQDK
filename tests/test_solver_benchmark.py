import unittest

import numpy as np

from tunneling.benchmark import spectral_state_error
from tunneling.model import Parameters, initial_amplitudes


class SolverBenchmarkTests(unittest.TestCase):
    def test_one_qubit_split_step_and_global_phase(self):
        p = Parameters(n_qubits=1, x_min=-2, x_max=2, x0=-1.5, dt=0.4,
                       steps=1, mass=0.7, hbar=1.3, barrier_height=2)
        initial = initial_amplitudes(p)
        half_phase = np.array([1, np.exp(-0.5j * p.dt * p.barrier_height / p.hbar)])
        a, b = initial * half_phase
        odd_phase = np.exp(-0.5j * p.dt * p.hbar * (np.pi / p.dx) ** 2 / p.mass)
        even, odd = (a + b) / 2, odd_phase * (a - b) / 2
        final = np.array([even + odd, even - odd]) * half_phase
        self.assertLess(spectral_state_error([initial, 1j * final], p), 1e-12)
        self.assertGreater(spectral_state_error([initial, final[::-1]], p), 0.1)
