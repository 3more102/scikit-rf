import os
import unittest
import warnings

import numpy as np
import pytest

import skrf as rf
from skrf.util import suppress_warning_decorator


class AgilentCSVTestCase(unittest.TestCase):
    """
    AgilentCSVTestCase tests the IO of agilent style CSV files
    """
    def setUp(self):
        """
        Sets up the test directory and the initializes the members.
        This method gets the current file path to this file, then gets the file
        name for pna_csv_reim.csv file, then reads it in.
        """
        self.test_dir = os.path.dirname(os.path.abspath(__file__))+'/'
        self.filename = os.path.join(self.test_dir, 'pna_csv_reim.csv')
        self.acsv = rf.io.csv.AgilentCSV(self.filename)

    def test_columns(self):
        """
        This tests reading of columns from the test file.
        """
        self.assertEqual(self.acsv.columns, ['Freq(Hz)', '"A,1"(REAL)',
                                             '"A,1"(IMAG)', '"R1,1"(REAL)',
                                             '"R1,1"(IMAG)'])

    @pytest.mark.skip(reason='unicode error with carriage returns for p3 vs p2')
    def test_comments(self):
        """
        This tests reading of comment lines in the test file.
        """
        self.assertEqual(self.acsv.comments.strip('\r'), 'this is a comment\nline\n')

    def test_data(self):
        """
        This tests reading in of the data of the test file.
        """
        self.assertTrue((self.acsv.data ==
                         np.array([[750000000000, 1, 2, 3, 4],
                                    [1100000000000, 5, 6, 7,8],
                                   ])).all())

    def test_frequency(self):
        """
        This tests the reading of frequency from the test file
        """
        self.assertEqual(self.acsv.frequency, rf.Frequency(750e9, 1100e9, 2, 'hz'))

    @suppress_warning_decorator("CSV format unrecognized")
    def test_networks(self):
        """
        This only tests for execution, not accuracy
        """
        a = self.acsv.networks

    def test_scalar_networks(self):
        """
        This only tests for execution, not accuracy
        """
        a = self.acsv.scalar_networks

    def test_read_pna_csv(self):
        """
        This tests reading of a csv file written by an Agilient PNA.
        """
        with warnings.catch_warnings(record=True) as w:
            with self.assertWarns(DeprecationWarning):
                header, comment, data = rf.io.csv.read_pna_csv(self.filename)

        self.assertEqual(header, 'Freq(Hz),"A,1"(REAL),"A,1"(IMAG),"R1,1"(REAL),"R1,1"(IMAG)')
        self.assertEqual(comment, 'this is a comment\nline\n')
        self.assertTrue((data == np.array([[750000000000, 1, 2, 3, 4],
                                    [1100000000000, 5, 6, 7,8],
                                ])).all())


@pytest.mark.parametrize("order", [(0, 1, 2, 3), (2, 0, 3, 1)])
def test_zva_dat_real_imag_two_port(tmp_path, order):
    names = ["S11", "S21", "S12", "S22"]
    f = np.array([1.1e9, 1.4e9, 2.8e9])
    values = np.array([[.1+.2j, .3-.2j, .4+.1j, -.1-.2j],
                       [.2-.1j, .4+.1j, .3-.2j, .1+.2j],
                       [-.1+.2j, .2+.3j, -.2+.1j, .2-.1j]])
    path = tmp_path / "synthetic.dat"
    path.write_text("%Freq(Hz)," + ",".join(
        f"{names[i]} Re,{names[i]} Im" for i in order) + "\n" +
        "\n".join(",".join(map(str, [freq] + [
            part for i in order for part in (row[i].real, row[i].imag)]))
            for freq, row in zip(f, values)) + "\n")
    network = rf.io.csv.zva_dat_2_ntwks(path)
    assert isinstance(network, rf.Network)
    np.testing.assert_array_equal(network.f, f)
    np.testing.assert_array_equal(network.s, values[:, [0, 2, 1, 3]].reshape(-1, 2, 2))
    np.testing.assert_array_equal(network.z0, np.full((len(f), 2), 50))
    assert network.name == "synthetic"
