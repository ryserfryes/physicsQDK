from dataclasses import replace
from pathlib import Path
from statistics import NormalDist
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from tunneling.analysis import scattering_coefficients
from tunneling.compare import compare_histories
from tunneling.history import save_history
from tunneling.model import Parameters
from tunneling.reference import simulate
from tunneling.theory import packet_transmission, plane_transmission


class StudyTests(unittest.TestCase):
    def test_stationary_barrier_limits_and_resonance(self):
        p = Parameters(mass=1.3, hbar=0.8, barrier_width=1.5, barrier_height=2)
        v, a = p.barrier_height, p.barrier_width
        resonance = v + (np.pi * p.hbar / a) ** 2 / (2 * p.mass)
        energies = [0, v / 2, v, resonance]
        expected = [0, np.cosh(a * np.sqrt(p.mass * v) / p.hbar) ** -2,
                    1 / (1 + p.mass * v * a ** 2 / (2 * p.hbar ** 2)), 1]
        np.testing.assert_allclose(plane_transmission(energies, p), expected)

    def test_packet_weights_only_the_incident_momenta(self):
        p = Parameters(p0=0.3, sigma_x=1, hbar=1, barrier_height=0)
        self.assertAlmostEqual(packet_transmission(p), NormalDist().cdf(0.6), delta=1e-7)
        narrow = replace(p, sigma_x=1000, barrier_height=1)
        self.assertAlmostEqual(packet_transmission(narrow),
                               plane_transmission(p.p0 ** 2 / (2 * p.mass), narrow), delta=1e-6)

    def test_fixed_time_rejects_incoming_packet_and_periodic_return(self):
        p = Parameters(n_qubits=9, x_min=-48, x_max=48, x0=-10,
                       sigma_x=2.2, p0=1.4, dt=0.05, steps=1000, barrier_height=0)
        states = simulate(p)
        self.assertEqual(scattering_coefficients(states, p, at_step=10)["status"], "unavailable")
        self.assertGreater(scattering_coefficients(states, p, at_step=400)["T"], 0.999)
        self.assertIn("boundary", scattering_coefficients(states, p, at_step=1000)["reason"])

    def test_matching_times_and_phase_sensitive_comparison(self):
        with TemporaryDirectory() as tmp:
            a, b = Path(tmp) / "a.npz", Path(tmp) / "b.npz"
            p = Parameters(n_qubits=4, steps=2, dt=0.1)
            q = replace(p, steps=4, dt=0.05)
            states = np.zeros((p.steps + 1, p.size), complex)
            states[:, 3:5] = 1 / np.sqrt(2)
            save_history(a, states, p)
            fine = np.repeat(states[:1], q.steps + 1, axis=0) * 1j
            save_history(b, fine, q)
            self.assertLess(compare_histories(a, b, 0.2)["max_infidelity"], 1e-12)
            fine[-1, 3] *= -1
            save_history(b, fine, q)
            result = compare_histories(a, b, 0.2)
            self.assertEqual(result["snapshots"], 3)
            self.assertAlmostEqual(result["max_probability_distance"], 0)
            self.assertAlmostEqual(result["infidelity_at_time"], 1)
            with self.assertRaisesRegex(ValueError, "Measurement time"):
                compare_histories(a, b, 0.15)
            save_history(b, fine, replace(q, barrier_height=2))
            with self.assertRaisesRegex(ValueError, "barrier_height"):
                compare_histories(a, b, 0.2)
