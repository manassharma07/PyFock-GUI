"""What visitors of one server share: each keeps the output of their own calculation, and only a few calculate at the same time."""
import io
import sys
import threading
import time
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import streamlit as st
from streamlit.testing.v1 import AppTest

import deployment
import shared_server
from shared_server import Ticket, Turn, capture_output
from test_home import PAGE, fake_scf
from test_mol_viewer import synthetic_cube


def together(*functions):
    failures = []

    def run(function):
        try:
            function()
        except BaseException as exc:  # shown by the test, not lost in the thread
            failures.append(exc)
    threads = [threading.Thread(target=run, args=(f,)) for f in functions]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(30)
    if failures:
        raise failures[0]


def while_waiting(act):
    """act() takes the place of the pause of those who wait in line."""
    return patch("shared_server.time", SimpleNamespace(monotonic=time.monotonic, sleep=lambda _: act()))


class CaptureTest(unittest.TestCase):
    def test_simultaneous_calculations_keep_their_own_output(self):
        gate, logs, server = threading.Barrier(5, timeout=20), [io.StringIO() for _ in range(4)], io.StringIO()

        def visitor(number):
            for _ in range(5):
                gate.wait()
                with capture_output(logs[number]):
                    for line in range(20):
                        print(f"visitor {number} line {line}")
                        print(f"visitor {number} warning", file=sys.stderr)
                        if line % 7 == 0:
                            time.sleep(0.001)

        def without_capture():
            for _ in range(5):
                gate.wait()
                for _ in range(20):
                    print("from the server")
                    time.sleep(0.0005)

        with patch("sys.stdout", server), patch("sys.stderr", server):
            together(*(lambda n=n: visitor(n) for n in range(4)), without_capture)
            self.assertIs(sys.stdout, server)  # as it was before
            self.assertIs(sys.stderr, server)
        for number, log in enumerate(logs):
            lines = log.getvalue().splitlines()
            self.assertEqual(len(lines), 200)
            self.assertEqual({line.split()[1] for line in lines}, {str(number)})
        self.assertEqual(server.getvalue(), "from the server\n" * 100)

    def test_the_one_who_came_first_may_leave_first(self):
        first_in, second_in, first_out = threading.Event(), threading.Event(), threading.Event()
        logs, before = [io.StringIO(), io.StringIO()], sys.stdout

        def first():
            with capture_output(logs[0]):
                first_in.set()
                second_in.wait(20)
                print("first")
            first_out.set()

        def second():
            first_in.wait(20)
            with capture_output(logs[1]):
                second_in.set()
                first_out.wait(20)
                print("second")
        together(first, second)
        self.assertEqual([log.getvalue() for log in logs], ["first\n", "second\n"])
        self.assertIs(sys.stdout, before)

    def test_captures_inside_each_other(self):
        outer, passed, kept = io.StringIO(), io.StringIO(), io.StringIO()
        with capture_output(outer):
            print("a")
            with capture_output(passed, pass_on=True):
                print("b")
            with capture_output(kept):
                print("c")
            with self.assertRaises(ValueError), capture_output(kept):
                raise ValueError
            print("d")
        self.assertEqual((outer.getvalue(), passed.getvalue(), kept.getvalue()), ("a\nb\nd\n", "b\n", "c\n"))


class TurnTest(unittest.TestCase):
    def tearDown(self):
        self.assertEqual((shared_server._running, shared_server._line), (0, []))

    def test_never_more_than_allowed_and_nobody_is_forgotten(self):
        now, most, done, lock = [0], [0], [], threading.Lock()

        def visitor(number):
            with Turn(3, pause=0.002) as turn:
                turn.take()
                turn.take()  # holds one already
                with lock:
                    now[0] += 1
                    most[0] = max(most[0], now[0])
                time.sleep(0.01)
                with lock:
                    now[0] -= 1
                    done.append(number)
        together(*(lambda n=n: visitor(n) for n in range(12)))
        self.assertEqual((most[0], sorted(done)), (3, list(range(12))))

    def test_in_the_order_of_arrival(self):
        started, places = [], {n: [] for n in range(4)}

        def visitor(number):
            with Turn(1, waiting=places[number].append, pause=0.005) as turn:
                turn.take()
                started.append(number)
        with Turn(1) as busy:
            busy.take()
            threads = []
            for number in range(4):
                threads.append(threading.Thread(target=visitor, args=(number,)))
                threads[-1].start()
                while len(shared_server._line) <= number:
                    time.sleep(0.001)
        for thread in threads:
            thread.join(20)
        self.assertEqual(started, [0, 1, 2, 3])
        self.assertEqual([places[n][0] for n in range(4)], [1, 2, 3, 4])
        for told in places.values():
            self.assertEqual(told, sorted(told, reverse=True))  # only ever forward
            self.assertEqual(told[-1], 0)  # the message is taken away

    def test_no_limit_on_your_own_computer(self):
        turns = [Turn(None, waiting=self.fail) for _ in range(9)]
        for turn in turns:
            turn.take()
        self.assertEqual(shared_server._running, 0)

    def test_a_restarted_page_keeps_its_place_and_one_that_left_loses_it(self):
        class Restarted(BaseException):  # like Streamlit's signals
            pass

        def interrupt(place):
            raise Restarted

        impatient, other = Ticket(), Ticket()
        with Turn(1) as busy:
            busy.take()
            for ticket in (impatient, other):
                with self.assertRaises(Restarted), Turn(1, ticket, interrupt) as turn:
                    turn.take()
            seen = []
            with self.assertRaises(Restarted), Turn(1, impatient, lambda place: (seen.append(place), interrupt(place))) as turn:
                turn.take()
            self.assertEqual(seen, [1])  # still before the other one
        with patch("shared_server.GRACE", 0.0), Turn(1, waiting=self.fail) as turn:
            turn.take()  # nobody waits for those who do not come back

    def test_the_second_half_of_a_calculation_goes_first(self):
        order = []

        def visitor(name, first):
            with Turn(1, waiting=lambda place: None, first=first, pause=0.005) as turn:
                turn.take()
                order.append(name)
        with Turn(1) as busy:
            busy.take()
            one = threading.Thread(target=visitor, args=("new", False))
            one.start()
            while not shared_server._line:
                time.sleep(0.001)
            two = threading.Thread(target=visitor, args=("continued", True))
            two.start()
            while len(shared_server._line) < 2:
                time.sleep(0.001)
        one.join(20)
        two.join(20)
        self.assertEqual(order, ["continued", "new"])


class PageTest(unittest.TestCase):
    """The Home page of the hosted app while other visitors take all places."""
    def setUp(self):
        for patcher in (patch.dict("os.environ", PYFOCK_GUI_MODE="hosted"), patch("calculation_workflow.run_scf", side_effect=fake_scf),
                        patch("calculation_workflow.generate_cube", return_value=synthetic_cube()[0]),
                        patch("calculation_workflow.calculate_dipole", return_value=np.array([0.0, 0.0, 0.7]))):
            started = patcher.start()
            self.addCleanup(patcher.stop)
            self.scf = getattr(self, "scf", None) or (started if hasattr(started, "call_count") else None)
        self.others = [Turn(deployment.limit("calculations_at_once")) for _ in range(deployment.limit("calculations_at_once"))]
        self.addCleanup(self.leave)

    def arrive(self):
        for turn in self.others:
            turn.take()

    def leave(self):
        for turn in self.others:
            turn.__exit__()
        shared_server._line.clear()

    def click(self, app, label):
        return next(b for b in app.button if b.label == label).click().run()

    def test_waits_with_a_message_and_then_calculates(self):
        app = AppTest.from_file(PAGE).run(timeout=60)
        self.arrive()
        with while_waiting(st.stop):  # freeze the page while it waits
            self.click(app, "Run SCF")
        self.assertFalse(app.exception, app.exception)
        self.assertEqual(self.scf.call_count, 0)
        message = next(i.value for i in app.info if "in line" in i.value)
        self.assertIn("next in line", message)
        self.assertIn("runs 3 calculations at a time", message)
        # The frozen page ends above its button, so press it again the way the button does.
        app.session_state.ds_pending = [{"kind": "run"}]
        with while_waiting(self.leave):  # the others finish
            app.run()
        self.assertFalse(app.exception, app.exception)
        self.assertEqual(self.scf.call_count, 1)
        self.assertIn("ds_result", app.session_state)
        self.assertFalse([i.value for i in app.info if "in line" in i.value])
        self.assertEqual(shared_server._running, 0)

    def test_what_is_there_already_needs_no_turn(self):
        app = AppTest.from_file(PAGE).run(timeout=60)
        self.click(app, "Run SCF")
        self.click(app, "HOMO & LUMO")
        self.arrive()
        with while_waiting(lambda: self.fail("waited")):
            self.click(app, "HOMO & LUMO")
        self.assertFalse(app.exception, app.exception)
        self.assertEqual(shared_server._line, [])


if __name__ == "__main__":
    unittest.main()
