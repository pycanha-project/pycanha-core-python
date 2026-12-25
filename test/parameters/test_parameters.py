"""Test bindings for Parameters class."""

import numpy as np
import pytest

import pycanha_core as pcc

Parameters = pcc.parameters.Parameters


class TestParameters:
    def test_construction(self):
        params = Parameters()
        assert params.size() == 0

    def test_add_and_get_double(self):
        params = Parameters()
        params.add_parameter("k", 10.0)
        assert params.get_parameter("k") == pytest.approx(10.0)

    def test_add_and_get_int(self):
        params = Parameters()
        params.add_parameter("n", 42)
        assert params.get_parameter("n") == 42

    def test_add_and_get_bool(self):
        params = Parameters()
        params.add_parameter("flag", True)
        assert params.get_parameter("flag") is True

    def test_add_and_get_string(self):
        params = Parameters()
        params.add_parameter("label", "hello")
        assert params.get_parameter("label") == "hello"

    def test_add_and_get_numpy_double_matrix(self):
        params = Parameters()
        mat = np.array([[1.0, 2.0], [3.0, 4.0]])
        params.add_parameter("mat", mat)
        retrieved = params.get_parameter("mat")
        np.testing.assert_allclose(retrieved, mat)

    def test_set_parameter(self):
        params = Parameters()
        params.add_parameter("k", 10.0)
        params.set_parameter("k", 20.0)
        assert params.get_parameter("k") == pytest.approx(20.0)

    def test_contains(self):
        params = Parameters()
        params.add_parameter("x", 1.0)
        assert params.contains("x") is True
        assert params.contains("y") is False

    def test_remove_parameter(self):
        params = Parameters()
        params.add_parameter("x", 1.0)
        params.remove_parameter("x")
        assert params.contains("x") is False
        assert params.size() == 0

    def test_size(self):
        params = Parameters()
        params.add_parameter("a", 1.0)
        params.add_parameter("b", 2.0)
        assert params.size() == 2

    def test_data_property(self):
        params = Parameters()
        params.add_parameter("k", 10.0)
        params.add_parameter("name", "test")
        data = params.data
        assert isinstance(data, dict)
        assert "k" in data
        assert "name" in data

    def test_get_idx(self):
        params = Parameters()
        params.add_parameter("first", 1.0)
        params.add_parameter("second", 2.0)
        idx = params.get_idx("first")
        assert isinstance(idx, int)

    def test_get_size_of_parameter(self):
        params = Parameters()
        params.add_parameter("k", 10.0)
        size = params.get_size_of_parameter("k")
        assert isinstance(size, int)
        assert size > 0


class TestNumpyValues:
    @pytest.mark.parametrize(
        ("given", "stored"),
        [
            (np.int64(3), 3),
            (np.uint8(3), 3),
            (np.float32(2.5), 2.5),
            (np.float64(2.5), 2.5),
            (np.bool_(True), True),
            (np.array(3), 3),
            (np.array([2.5]), 2.5),
        ],
    )
    def test_one_number_is_stored_as_that_number(self, given, stored):
        params = Parameters()
        params.add_parameter("x", stored)
        params.set_parameter("x", given)
        value = params.get_parameter("x")
        assert type(value) is type(stored)
        assert value == stored

    @pytest.mark.parametrize("dtype", [np.int8, np.int16, np.int32, np.int64, np.uint16])
    def test_a_matrix_of_any_integers_stays_one_of_integers(self, dtype):
        params = Parameters()
        params.add_parameter("m", np.array([[1, 2], [3, 4]], dtype=dtype))
        value = params.get_parameter("m")
        assert value.dtype.kind == "i"
        np.testing.assert_array_equal(value, [[1, 2], [3, 4]])

    def test_a_read_only_matrix_is_accepted(self):
        matrix = np.eye(2)
        matrix.flags.writeable = False
        params = Parameters()
        params.add_parameter("m", matrix)
        np.testing.assert_array_equal(params.get_parameter("m"), np.eye(2))

    def test_integers_that_do_not_fit_are_refused(self):
        params = Parameters()
        with pytest.raises(OverflowError, match="32 bits"):
            params.add_parameter("m", np.array([[1, 2**40]]))
        with pytest.raises(OverflowError, match="64 bits"):
            params.add_parameter("n", 2**70)
        assert params.size() == 0

    @pytest.mark.parametrize(
        ("bad", "text"),
        [
            (np.zeros(3), r"ndarray of shape \(3,\)"),
            (np.zeros((2, 2, 2)), r"ndarray of shape \(2, 2, 2\)"),
            ([1.0, 2.0], "list"),
            (None, "NoneType"),
            (np.complex128(1j), "complex"),
            (np.longdouble(2.5), "longdouble"),
            (np.full((2, 2), 1j), "booleans, integers or floats"),
            (np.full((2, 2), None), "booleans, integers or floats"),
        ],
    )
    def test_anything_else_is_a_type_error(self, bad, text):
        params = Parameters()
        with pytest.raises(TypeError, match=text):
            params.add_parameter("x", bad)


class TestParameterHandle:
    def test_a_handle_follows_its_parameter(self):
        params = Parameters()
        params.add_parameter("k", 1.0)
        handle = params.get_parameter_handle("k")
        assert (handle.is_valid(), handle.get_idx()) == (True, params.get_idx("k"))
        handle.set_value(np.float32(2.5))
        handle.rename("conductivity")
        assert (handle.get_name(), handle.get_value()) == ("conductivity", 2.5)
        assert params.get_parameter("conductivity") == 2.5
        handle.remove()
        assert params.size() == 0
        assert not handle.is_valid()
        assert handle.get_name() is handle.get_value() is handle.get_idx() is None

    def test_a_missing_parameter_gives_a_handle_that_is_not_valid(self):
        assert not Parameters().get_parameter_handle("k").is_valid()

    def test_a_handle_keeps_the_store_alive(self):
        params = Parameters()
        params.add_parameter("k", 1.0)
        handle = params.get_parameter_handle("k")
        del params
        assert handle.get_value() == 1.0
