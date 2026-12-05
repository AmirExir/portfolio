"""Guard the engineering boundaries of the checked RAW/DYR dynamic conversion."""
from __future__ import annotations

import unittest

from GNN.aeg_dynamic_case import _check_dynamic_raw, validate_dyr
from GNN.raw_interchange import _source_records
from GNN.tests.test_raw_interchange import tiny_raw


class DynamicInputTests(unittest.TestCase):
    def test_unsupported_exciter_switch(self) -> None:
        values = [".1"] * 16
        values[11] = "0"
        def source() -> bytes:
            return ("1 'GENCLS' 1 3 0 /\n1 'EXDC2' 1 " + " ".join(values) + " /").encode()
        self.assertEqual(validate_dyr(source(), {(1, "1")})["EXDC2"], 1)
        values[11] = "1"
        with self.assertRaisesRegex(ValueError, "Switch"):
            validate_dyr(source(), {(1, "1")})

    def test_reject_electrical_data_discarded_by_andes(self) -> None:
        _, tables = _source_records(tiny_raw())
        _check_dynamic_raw(tables)
        tables["generator"][0][12] = "0.1"
        with self.assertRaisesRegex(ValueError, "step-up transformer"):
            _check_dynamic_raw(tables)
        tables["generator"][0][12] = "0"
        tables["load"][0].extend(["1", "0", ".4", "0"])
        with self.assertRaisesRegex(ValueError, "distributed generation"):
            _check_dynamic_raw(tables)
