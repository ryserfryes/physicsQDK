from dataclasses import replace
from pathlib import Path
import unittest

import numpy as np

from tunneling.analysis import region_probabilities, scattering_coefficients
from tunneling.model import Parameters, initial_amplitudes, load_parameters, make_grid, potential
from tunneling.reference import simulate
from tunneling.theory import packet_transmission


class DoubleBarrierTests(unittest.TestCase):
    pair = Parameters(n_qubits=5, x_min=-8, x_max=8, x0=-2, second_barrier_center=2,
                      mass=0.8, hbar=1.2, dt=0.05, steps=12)

    def test_mask_and_evolution_match_a_two_barrier_hamiltonian(self):
        p = self.pair
        v = np.zeros(32)
        v[[15, 16, 19, 20]] = p.barrier_height
        np.testing.assert_array_equal(potential(p), v)
        identity = np.eye(32)
        laplacian = np.roll(identity, 1, axis=0) + np.roll(identity, -1, axis=0) - 2 * identity
        hamiltonian = -p.hbar ** 2 / (2 * p.mass * p.dx ** 2) * laplacian + np.diag(v)
        step = 0.5j * p.dt / p.hbar * hamiltonian
        propagator = np.linalg.solve(identity + step, identity - step)
        expected = np.linalg.matrix_power(propagator, p.steps) @ initial_amplitudes(p)
        np.testing.assert_allclose(simulate(p)[-1], expected, atol=1e-12, rtol=0)

    def test_requires_two_resolved_barriers_and_a_gap(self):
        for center in (0, 0.5, 1, 7.5, np.nan, True):
            with self.subTest(center=center), self.assertRaises(ValueError):
                replace(self.pair, second_barrier_center=center)
        for values in ({"barrier_width": 0.1, "second_barrier_center": 2.25},
                       {"barrier_width": 0.1, "barrier_center": 0.25},
                       {"barrier_width": 0.8, "second_barrier_center": 0.85}):
            with self.subTest(values=values), self.assertRaisesRegex(ValueError, "grid points"):
                simulate(replace(self.pair, **values))

    def test_cavity_probability_is_not_transmission(self):
        p = self.pair
        state = np.zeros(p.size)
        state[[14, 18, 21]] = np.sqrt([0.1, 0.7, 0.2])
        parts = region_probabilities(state, p)
        np.testing.assert_allclose([parts["left"], parts["inside"], parts["right"]], [0.1, 0.7, 0.2])
        with self.assertRaisesRegex(ValueError, "single rectangular barrier"):
            packet_transmission(p)
        np.testing.assert_array_equal(potential(replace(p, barrier_height=0)), np.zeros(p.size))

    def test_separated_packet_is_measured_beyond_the_outer_edges(self):
        p = load_parameters(Path(__file__).resolve().parents[1] / "config/double_barrier.toml")
        states = simulate(p)
        self.assertEqual(scattering_coefficients(states, p, at_step=round(8 / p.dt))["status"], "unavailable")
        result = scattering_coefficients(states, p, at_step=p.steps)
        self.assertEqual(result["status"], "estimated")
        x = make_grid(p)
        probability = abs(states[-1]) ** 2
        self.assertAlmostEqual(result["T"], probability[x >= 2.5].sum())
        self.assertAlmostEqual(result["R"], probability[x < -0.5].sum())
        self.assertLess(result["inside"], 1e-3)
        np.testing.assert_allclose(np.sum(abs(states) ** 2, axis=1), 1, rtol=0, atol=1e-10)
