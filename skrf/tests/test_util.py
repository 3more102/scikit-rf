import unittest

import skrf as rf


class HomoDictTest(unittest.TestCase):
    """ """

    def setUp(self):
        with self.assertWarns(FutureWarning):
            self.h = rf.util.HomoDict({"a": "asdf", "b": "ZZZZ"})

    def test_get_item(self):
        self.assertEqual(self.h["a"], "asdf")

    def test_call(self):
        with self.assertWarns(FutureWarning):
            self.assertEqual(self.h.upper()["a"], "ASDF")

    def test_boolean_mask(self):
        with self.assertWarns(FutureWarning):
            match_key = [key for key in self.h.keys() if self.h[key].startswith("a")]
            self.assertEqual(self.h[match_key], "asdf")


class HomoListTest(unittest.TestCase):
    """ """

    def setUp(self):
        with self.assertWarns(FutureWarning):
            self.h = rf.util.HomoList(["asdf", "ZZZZ"])

    def test_get_item(self):
        self.assertEqual(self.h[0], "asdf")

    def test_call(self):
        with self.assertWarns(FutureWarning):
            self.assertEqual(self.h.upper()[0], "ASDF")

    def test_boolean_mask(self):
        with self.assertWarns(FutureWarning):
            match_idx = [idx for idx in range(len(self.h)) if self.h.startswith("a")]
            self.assertEqual(self.h[match_idx], "asdf")


class UniqueNameTest(unittest.TestCase):
    def test_duplicate_at_first_index(self):
        self.assertEqual(rf.util.unique_name("trace", ["trace"]), "trace_01")

    def test_suffixed_duplicate_at_first_index(self):
        self.assertEqual(
            rf.util.unique_name("trace", ["trace_01", "trace"]), "trace_02"
        )

    def test_excluding_current_index(self):
        self.assertEqual(rf.util.unique_name("trace", ["trace"], 0), "trace")
        self.assertEqual(rf.util.unique_name("trace", ["trace", "trace"], 1), "trace_01")

    def test_all_two_digit_suffixes_are_taken(self):
        names = ["unrelated"] + [f"trace_{i:02d}" for i in range(1, 100)] + ["trace"]
        self.assertEqual(rf.util.unique_name("trace", names), "trace_100")
