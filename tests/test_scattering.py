from dataclasses import replace
import unittest

import numpy as np

from tunneling.analysis import region_probabilities, scattering_coefficients
from tunneling.model import Parameters, initial_amplitudes
from tunneling.reference import simulate


class ScatteringTests(unittest.TestCase):
    packet = Parameters(n_qubits=9, x_min=-48, x_max=48, x0=-10,
                        sigma_x=2.2, p0=1.4, dt=0.05, steps=1000)

    def test_free_and_high_barrier_limits_before_periodic_return(self):
        for height, expected_t in ((0, 1), (10, 0)):
            with self.subTest(height=height):
                p = replace(self.packet, barrier_height=height)
                states = simulate(p)
                result = scattering_coefficients(states, p)
                self.assertEqual(result["status"], "estimated")
                self.assertAlmostEqual(result["T"], expected_t, delta=0.002)
                self.assertAlmostEqual(result["R"], 1 - expected_t, delta=0.002)
                self.assertAlmostEqual(result["R"] + result["T"] + result["inside"], 1)
                self.assertGreaterEqual(result["t_end"] - result["t_start"], p.sigma_x * p.mass / p.p0)
                later = region_probabilities(states[-1], p)
                self.assertGreater(abs(later["right"] - result["T"]), 0.5)

    def test_incident_packet_cannot_be_reported_as_reflected(self):
        p = replace(self.packet, steps=35)
        result = scattering_coefficients(simulate(p), p)
        self.assertEqual(result["status"], "unavailable")
        self.assertNotIn("R", result)
        self.assertNotIn("T", result)

    def test_boundary_hit_disqualifies_even_later_clear_frames(self):
        p = replace(self.packet, x_min=-16, x_max=16, steps=600)
        result = scattering_coefficients(simulate(p), p)
        self.assertEqual(result["status"], "unavailable")
        self.assertIn("boundary", result["reason"])

    def test_overlapping_or_bidirectional_initial_packet_is_rejected(self):
        for p in (replace(self.packet, x0=-1, steps=2),
                  replace(self.packet, p0=0.1, steps=2)):
            with self.subTest(x0=p.x0, p0=p.p0):
                result = scattering_coefficients(simulate(p), p)
                self.assertEqual(result["status"], "unavailable")
                self.assertIn("incident", result["reason"])

    def test_window_requires_stable_probabilities_throughout(self):
        p = replace(self.packet, dt=0.5, steps=12)
        incident = initial_amplitudes(p)
        reflected = initial_amplitudes(replace(p, x0=-20, p0=-p.p0))
        transmitted = initial_amplitudes(replace(p, x0=20))
        history = [incident]
        for step in range(p.steps):
            t = (0.2, 0.5, 0.8, 0.5)[step % 4]
            history.append(np.sqrt(1 - t) * reflected + np.sqrt(t) * transmitted)
        self.assertEqual(scattering_coefficients(history, p)["status"], "unavailable")
        history[-5:] = [history[-1]] * 5
        result = scattering_coefficients(history, p)
        self.assertEqual(result["status"], "estimated")
        self.assertAlmostEqual(result["t_start"], 4.0)
        self.assertAlmostEqual(result["T"], 0.5)

    def test_rejects_invalid_history(self):
        p = replace(self.packet, steps=1)
        states = simulate(p)
        for invalid in (states[1:], 0.5 * states, np.full_like(states, np.nan)):
            with self.assertRaises(ValueError):
                scattering_coefficients(invalid, p)
