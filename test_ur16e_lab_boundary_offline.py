#!/usr/bin/env python3
"""ROS-free regression tests for UR16e joint-only commissioning guard."""
import ast
import math
import time
from pathlib import Path
from types import SimpleNamespace
import numpy as np

p = Path(__file__).resolve().parent / 'src/move_robot/move_robot/move_ur.py'
tree = ast.parse(p.read_text())
clazz = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == 'URcontrol')
name = '_ur16e_lab_trajectory_ok'
fn = next(node for node in clazz.body if isinstance(node, ast.FunctionDef) and node.name == name)
# Extract just the production method; no ROS imports, graph or motors.
klass = ast.ClassDef(name='Guard', bases=[], keywords=[], body=[fn], decorator_list=[])
code = compile(ast.fix_missing_locations(ast.Module(body=[klass], type_ignores=[])), str(p), 'exec')
namespace = {'np': np, 'time': time, 'math': math, 'JointTrajectory': object}
exec(code, namespace)
class FakeLogger:
    def error(self, m): pass
class Fixture(namespace['Guard']):
    ur16e_joint_only = True
    has_joint_state = True
    current_q = np.zeros(6)
    ur16e_lab_max_joint_delta_rad = math.radians(1)
    joint_state_received_monotonic = time.monotonic()
    def get_logger(self): return FakeLogger()
    @staticmethod
    def _duration_to_seconds(d): return d.sec + d.nanosec*1e-9
class P:
    def __init__(self, q, t):
        self.positions = list(q)
        self.velocities = [0.0]*6
        self.time_from_start = SimpleNamespace(sec=t, nanosec=0)

def T(*points): return SimpleNamespace(points=list(points))
x = Fixture()
q0 = np.zeros(6)
q1 = q0.copy(); q1[5] = math.radians(0.5)
assert x._ur16e_lab_trajectory_ok(T(P(q0,1),P(q0,3)))
assert x._ur16e_lab_trajectory_ok(T(P(q0,1),P(q1,5)))
q_bad = q0.copy(); q_bad[5] = math.radians(2.0)
assert not x._ur16e_lab_trajectory_ok(T(P(q0,1),P(q_bad,5)))
assert not x._ur16e_lab_trajectory_ok(T(*[P(q0,i+1) for i in range(16081)]))
assert not x._ur16e_lab_trajectory_ok(T(P(q0,0),P(q1,5)))
p_bad = P(q1, 5); p_bad.velocities[5] = 1.0
assert not x._ur16e_lab_trajectory_ok(T(P(q0,1),p_bad))
x.joint_state_received_monotonic = time.monotonic()-2
assert not x._ur16e_lab_trajectory_ok(T(P(q0,1),P(q0,3)))
print('PASS: UR16e hold, tiny jog, stale states, wrong timing, long trajectory, wrong velocities')
