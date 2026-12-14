import pytest
import torch

from torch2trt.flattener import Flattener


def test_flattener_from_value():

    x = (torch.ones(3), torch.ones(3))

    flattener = Flattener.from_value(x)

    assert isinstance(flattener.schema, tuple)
    assert flattener.schema[0] == 0
    assert flattener.schema[1] == 1


def test_flattener_tuple():

    x = (torch.ones(3), torch.ones(3))

    flattener = Flattener.from_value(x)

    y = flattener.flatten(x)

    assert len(y) == len(x)
    assert y[0] is x[0]
    assert y[1] is x[1]

    z = flattener.unflatten(y)

    assert isinstance(z, tuple)
    assert z[0] is x[0]
    assert z[1] is x[1]


def test_flattener_list():

    x = [torch.ones(3), torch.ones(3)]

    flattener = Flattener.from_value(x)

    y = flattener.flatten(x)

    assert len(y) == len(x)
    assert y[0] is x[0]
    assert y[1] is x[1]

    z = flattener.unflatten(y)

    assert isinstance(z, list)
    assert z[0] is x[0]
    assert z[1] is x[1]


def test_flattener_dict():

    x = {"a": torch.ones(3), "b": torch.ones(3)}

    flattener = Flattener.from_value(x)

    y = flattener.flatten(x)

    assert len(y) == len(x)
    assert (y[0] is x["a"] and y[1] is x["b"]) or (y[1] is x["a"] and y[0] is x["b"])

    z = flattener.unflatten(y)

    assert isinstance(z, dict)
    assert z["a"] is x["a"]
    assert z["b"] is x["b"]


def test_flattener_nested_tuple():

    x = (torch.ones(1), (torch.ones(2), torch.ones(3)))

    flattener = Flattener.from_value(x)

    y = flattener.flatten(x)

    assert len(y) == 3

    z = flattener.unflatten(y)

    assert isinstance(z, tuple)
    assert isinstance(z[1], tuple)
    assert z[0] is x[0]
    assert z[1][0] is x[1][0]
    assert z[1][1] is x[1][1]


def test_flattener_nested_list():

    x = [torch.ones(1), [torch.ones(2), torch.ones(3)]]

    flattener = Flattener.from_value(x)

    y = flattener.flatten(x)

    assert len(y) == 3

    z = flattener.unflatten(y)

    assert isinstance(z, list)
    assert isinstance(z[1], list)
    assert z[0] is x[0]
    assert z[1][0] is x[1][0]
    assert z[1][1] is x[1][1]
    assert z[0] is x[0]
    assert z[1][0] is x[1][0]
    assert z[1][1] is x[1][1]


def test_flattener_nested_dict():

    x = {"a": torch.ones(1), "b": {"a": torch.ones(2), "b": torch.ones(3)}}

    flattener = Flattener.from_value(x)

    y = flattener.flatten(x)

    assert len(y) == 3

    z = flattener.unflatten(y)

    assert isinstance(z, dict)
    assert isinstance(z["b"], dict)
    assert z["a"] is x["a"]
    assert z["b"]["a"] is x["b"]["a"]
    assert z["b"]["b"] is x["b"]["b"]


def test_flattener_heterogeneous():

    # Named rather than inlined: what these assertions are really checking is
    # that unflatten hands back the *same tensor objects*, and naming them says
    # that directly instead of re-navigating the same path on both sides.
    t1, t2, t3, t4, t5, t6 = (torch.ones(n) for n in range(1, 7))
    x = {
        "a": (t1, {"a": t2}),
        "b": [t3, t4, (t5, {"a": t6})],
    }

    flattener = Flattener.from_value(x)

    y = flattener.flatten(x)

    assert len(y) == 6

    z = flattener.unflatten(y)

    assert isinstance(z, dict)
    assert isinstance(z["a"], tuple)
    assert z["a"][0] is t1
    assert isinstance(z["a"][1], dict)
    assert z["a"][1]["a"] is t2
    assert isinstance(z["b"], list)
    assert z["b"][0] is t3
    assert z["b"][1] is t4
    assert isinstance(z["b"][2], tuple)
    assert z["b"][2][0] is t5
    assert isinstance(z["b"][2][1], dict)
    assert z["b"][2][1]["a"] is t6


def test_flattener_keeps_integer_tensors():

    x = (
        torch.zeros(1, 1, dtype=torch.long),
        torch.ones(3),
        torch.zeros(2, dtype=torch.int32),
    )

    flattener = Flattener.from_value(x)

    y = flattener.flatten(x)

    assert flattener.size == 3
    assert y[0] is x[0]
    assert y[2] is x[2]


def test_calibration_arrays_rejects_scalar_inputs():
    from torch2trt.precision import calibration_arrays

    item = (torch.zeros(1, 3), torch.tensor(5, dtype=torch.int64))
    flattener = Flattener.from_value(item)

    with pytest.raises(ValueError, match=r"'tokens'.*0-d torch\.int64"):
        calibration_arrays([item], flattener, ["x", "tokens"])


def test_calibration_arrays_stacks_integer_inputs():
    from torch2trt.precision import calibration_arrays

    items = [
        (torch.zeros(1, 3), torch.full((1, 4), i, dtype=torch.int32)) for i in range(2)
    ]
    flattener = Flattener.from_value(items[0])

    arrays = calibration_arrays(items, flattener, ["x", "tokens"])

    assert arrays["x"].shape == (2, 3)
    assert arrays["tokens"].shape == (2, 4)
    assert arrays["tokens"].dtype.name == "int32"
