"""Offline, non-ROS regression tests for nominal UR16e and bed frame extraction."""
import ast
from pathlib import Path
import math
import unittest

import numpy as np

from bed_frame_from_axisforge import fit_axisforge_bed, CalibrationError, validate_provenance

ROOT = Path(__file__).resolve().parent


class BedFrameTests(unittest.TestCase):
    def test_rigid_tilt_and_translation(self):
        a = math.radians(3.0)
        b = math.radians(-2.0)
        rx = np.array([[1,0,0], [0,math.cos(a),-math.sin(a)],
                       [0,math.sin(a),math.cos(a)]])
        ry = np.array([[math.cos(b),0,math.sin(b)], [0,1,0],
                       [-math.sin(b),0,math.cos(b)]])
        r = ry @ rx
        shift = np.array([-650.0, 60.0, 190.0])
        records = []
        for x in (30.0, 100.0, 200.0):
            for y in (20.0, 120.0, 210.0):
                contact = r @ np.array([x, y, 0.0]) + shift
                nozzle = contact + np.array([0, 0, 0.1])
                records.append({'grid_xy': [x, y],
                                'nozzle_base_mm': nozzle.tolist(),
                                'bed_z_mm': float(contact[2])})
        result = fit_axisforge_bed({'points': records, 'paper_thickness_mm': .1})
        self.assertLess(result['rms_3d_mm'], 1e-8)
        self.assertLess(result['max_surface_mm'], 1e-8)
        self.assertTrue(np.allclose(result['translation_m'], shift / 1000, atol=1e-9))
        self.assertAlmostEqual(np.linalg.norm(result['rotation_xyzw']), 1, places=9)

    def test_reject_degenerate_or_untrusted(self):
        with self.assertRaises(CalibrationError):
            fit_axisforge_bed({'points': [{'grid_xy':[1,1], 'nozzle_base_mm':[0,0,0]}] * 4})
        with self.assertRaises(CalibrationError):
            validate_provenance({'points': [], 'robot_type':'ur16e'}, 'calib_example')

    def test_nominal_model_dimensions_present(self):
        tree = ast.parse((ROOT/'src/move_robot/move_robot/ur16e_kinematics.py').read_text())
        constants = [(-n.operand.value if isinstance(n, ast.UnaryOp) and isinstance(n.op, ast.USub) and isinstance(n.operand, ast.Constant) else n.value)
                     for n in ast.walk(tree)
                     if (isinstance(n, ast.Constant) or (isinstance(n, ast.UnaryOp) and isinstance(n.op, ast.USub) and isinstance(n.operand, ast.Constant)))]
        for dim in (-0.4784, -0.3600, 0.1807, 0.17415, 0.11985, 0.11655):
            self.assertTrue(any(isinstance(x,float) and abs(x-dim)<1e-10
                                for x in constants), f'missing nominal DH length {dim}')

        # Verify that UR16e support remains present.
        planner_path = (
            ROOT / "src/move_robot/move_robot/atomslicer_trajectory.py"
        )
        planner = planner_path.read_text()
        planner_ast = ast.parse(planner)

        self.assertIn('self.robot_model == "ur16e"', planner)

        # UR16e publication must be explicitly authorized.
        # The parameter must default to False.
        declarations = [
            node
            for node in ast.walk(planner_ast)
            if isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == "declare_parameter"
            and len(node.args) >= 2
            and isinstance(node.args[0], ast.Constant)
            and node.args[0].value == "ur16e_allow_trajectory_publication"
        ]

        self.assertEqual(len(declarations), 1)
        self.assertIsInstance(declarations[0].args[1], ast.Constant)
        self.assertIs(declarations[0].args[1].value, False)

        # Verify that publication still requires the opt-in flag.
        self.assertIn(
            "and not self.ur16e_allow_trajectory_publication",
            planner,
        )



if __name__ == '__main__':
    unittest.main(verbosity=2)
