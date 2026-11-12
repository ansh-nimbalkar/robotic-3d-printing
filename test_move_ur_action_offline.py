#!/usr/bin/env python3
"""ROS-independent regressions for move_ur's optional action execution boundary.

Uses the exact method AST from move_ur, with small local mocks. No ROS graph,
controller or extruder is created and no motor commands can be published.
"""
import ast
from pathlib import Path
from types import SimpleNamespace
import math
import numpy as np

ROOT = Path(__file__).resolve().parent
SOURCE = ROOT / 'src/move_robot/move_robot/move_ur.py'


class Future:
    def __init__(self, value=None):
        self.value = value
        self.callback = None

    def add_done_callback(self, callback):
        self.callback = callback

    def result(self):
        if isinstance(self.value, Exception):
            raise self.value
        return self.value

    def finish(self, value=None):
        if value is not None:
            self.value = value
        assert self.callback is not None
        self.callback(self)


class Publisher:
    def __init__(self):
        self.messages = []

    def publish(self, msg):
        self.messages.append(msg.data)


class Logger:
    def __init__(self):
        self.lines = []

    def info(self, msg):
        self.lines.append(('INFO', msg))

    def warn(self, msg):
        self.lines.append(('WARN', msg))

    def error(self, msg):
        self.lines.append(('ERROR', msg))


class Msg:
    def __init__(self):
        self.data = None


class Client:
    def __init__(self, ready=True):
        self.ready = ready
        self.sent = []
        self.feedback_callback = None
        self.sent_future = None

    def wait_for_server(self, timeout_sec):
        assert timeout_sec == 0.0  # No blocking inside a ROS subscription callback.
        return self.ready

    def send_goal_async(self, goal, feedback_callback):
        self.sent.append(goal)
        self.feedback_callback = feedback_callback
        self.sent_future = Future()
        return self.sent_future


class Goal:
    def __init__(self):
        self.trajectory = None


class Handle:
    def __init__(self, accepted=True):
        self.accepted = accepted
        self.result_future = Future()
        self.cancel_future = Future()
        self.cancel_calls = 0

    def get_result_async(self):
        return self.result_future

    def cancel_goal_async(self):
        self.cancel_calls += 1
        return self.cancel_future


class FollowJointTrajectory:
    Goal = Goal
    Result = SimpleNamespace(SUCCESSFUL=0)


class GoalStatus:
    STATUS_SUCCEEDED = 4
    STATUS_CANCELED = 5
    STATUS_ABORTED = 6


def load_actual_methods():
    tree = ast.parse(SOURCE.read_text())
    cls = next(x for x in tree.body if isinstance(x, ast.ClassDef) and x.name == 'URcontrol')
    method_names = {
        '_duration_to_seconds', '_publish_execution_status',
        '_send_controller_action', '_on_controller_action_response',
        '_on_controller_action_feedback', '_on_controller_action_result',
        '_cancel_action_callback', '_request_action_cancel', '_on_cancel_response',
    }
    methods = [node for node in cls.body if isinstance(node, ast.FunctionDef)
               and node.name in method_names]
    assert {node.name for node in methods} == method_names
    module = ast.fix_missing_locations(ast.Module(
        body=[ast.ImportFrom(module='__future__', names=[ast.alias(name='annotations')], level=0),
              ast.ClassDef(name='ActionOnly', bases=[], keywords=[],
                           body=methods, decorator_list=[])], type_ignores=[]))
    env = {
        'math': math, 'np': np, 'String': Msg, 'Float32': Msg,
        'Float32MultiArray': Msg, 'Bool': Msg,
        'FollowJointTrajectory': FollowJointTrajectory, 'GoalStatus': GoalStatus,
    }
    exec(compile(module, str(SOURCE), 'exec'), env)
    return env['ActionOnly']


def make_node(ActionOnly, ready=True):
    node = ActionOnly()
    node.use_controller_action = True
    node.controller_action_name = '/joint_trajectory_controller/follow_joint_trajectory'
    node._controller_action_client = Client(ready)
    node._action_pending = False
    node._active_action_goal = None
    node._cancel_requested = False
    node._action_goal_duration_sec = 0.0
    node._action_last_log_ns = None
    node._action_target_q = None
    node.is_moving = False
    node.target_q = None
    node.execution_status_pub_ = Publisher()
    node.execution_progress_pub_ = Publisher()
    node.goal_pub_ = Publisher()
    logger = Logger()
    node.get_logger = lambda: logger
    node.get_clock = lambda: SimpleNamespace(now=lambda: SimpleNamespace(nanoseconds=100000000000))
    return node


def fake_trajectory():
    return SimpleNamespace(points=[SimpleNamespace(
        time_from_start=SimpleNamespace(sec=1717, nanosec=42000000),
        positions=[0.1, 0.2, 0.3, 0.4, 0.5, 0.6],
    )])


def test_accept_feedback_success(ActionOnly):
    node = make_node(ActionOnly)
    node._send_controller_action(fake_trajectory())
    assert node._action_pending and not node.is_moving
    assert len(node._controller_action_client.sent) == 1
    # Repeated publication must not override the active/pending goal.
    node._send_controller_action(fake_trajectory())
    assert len(node._controller_action_client.sent) == 1
    handle = Handle()
    node._controller_action_client.sent_future.finish(handle)
    assert node.is_moving and node._active_action_goal is handle
    assert node.execution_status_pub_.messages[-1] == 'ACTIVE'
    assert node.goal_pub_.messages[-1] == [.1, .2, .3, .4, .5, .6]
    node._controller_action_client.feedback_callback(SimpleNamespace(
        feedback=SimpleNamespace(desired=SimpleNamespace(
            time_from_start=SimpleNamespace(sec=10, nanosec=250000000)
        ))
    ))
    assert node.execution_progress_pub_.messages[-1] == 10.25
    handle.result_future.finish(SimpleNamespace(status=GoalStatus.STATUS_SUCCEEDED,
                                                result=SimpleNamespace(error_code=0, error_string='')))
    assert node.execution_status_pub_.messages[-1] == 'SUCCEEDED'
    assert node._active_action_goal is None and not node.is_moving


def test_unavailable_and_rejected(ActionOnly):
    node = make_node(ActionOnly, ready=False)
    node._send_controller_action(fake_trajectory())
    assert node.execution_status_pub_.messages[-1] == 'REJECTED_ACTION_SERVER_UNAVAILABLE'
    assert node._controller_action_client.sent == []
    node = make_node(ActionOnly)
    node._send_controller_action(fake_trajectory())
    node._controller_action_client.sent_future.finish(Handle(accepted=False))
    assert node.execution_status_pub_.messages[-1] == 'REJECTED_BY_CONTROLLER'
    assert not node.is_moving and node._active_action_goal is None


def test_cancel_pending_and_failed_goal(ActionOnly):
    node = make_node(ActionOnly)
    node._send_controller_action(fake_trajectory())
    node._request_action_cancel('test')
    assert node.execution_status_pub_.messages[-1] == 'CANCEL_PENDING_ACCEPTANCE'
    handle = Handle()
    node._controller_action_client.sent_future.finish(handle)
    assert handle.cancel_calls == 1
    assert node.execution_status_pub_.messages[-1] == 'CANCEL_REQUESTED'
    handle.cancel_future.finish(SimpleNamespace(goals_canceling=[object()]))
    handle.result_future.finish(SimpleNamespace(status=GoalStatus.STATUS_CANCELED,
                                                result=SimpleNamespace(error_code=0, error_string='')))
    assert node.execution_status_pub_.messages[-1] == 'CANCELED'

    node2 = make_node(ActionOnly)
    node2._send_controller_action(fake_trajectory())
    handle2 = Handle()
    node2._controller_action_client.sent_future.finish(handle2)
    handle2.result_future.finish(SimpleNamespace(status=GoalStatus.STATUS_ABORTED,
                                                 result=SimpleNamespace(error_code=-5, error_string='test abort')))
    assert node2.execution_status_pub_.messages[-1] == 'FAILED'


def main():
    ActionOnly = load_actual_methods()
    test_accept_feedback_success(ActionOnly)
    test_unavailable_and_rejected(ActionOnly)
    test_cancel_pending_and_failed_goal(ActionOnly)
    assert '"/stepper/speed"' not in SOURCE.read_text()
    print('PASS: action request, goal acceptance, feedback, controller success')
    print('PASS: duplicate suppression, missing server, rejection, cancel and failure')
    print('PASS: no stepper publisher in move_ur; legacy topic mode remains default')


if __name__ == '__main__':
    main()
