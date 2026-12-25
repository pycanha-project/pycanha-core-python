"""Python functions stored in a model live as long as the model, and no longer.

Python clears the weak references to a cycle before it frees the cycle, so a
dead weak reference does not prove that the memory came back. These tests count
the objects instead.
"""

import gc

import pycanha_core as pcc
import pytest

tmm = pcc.tmm


class Function:
    """A callback or a formula that refers to other objects."""

    test = 0  # counts the tests, so that one does not see what another left

    def __init__(self, *refers_to):
        self.test = Function.test
        self.refers_to = refers_to
        self.calls = 0

    def __call__(self, *_):
        self.calls += 1
        return 7.0


def calls_of_every_function():
    functions = [item for item in gc.get_objects() if isinstance(item, Function)]
    return [item.calls for item in functions if item.test == Function.test]


def count_objects():
    gc.collect()
    gc.collect()
    kinds = (
        Function,
        tmm.ThermalModel,
        tmm.ThermalMathematicalModel,
        pcc.parameters.Formulas,
        pcc.solvers.CallbackRegistry,
    )
    return sum(isinstance(item, kinds) for item in gc.get_objects())


@pytest.fixture(autouse=True)
def nothing_left_behind():
    Function.test += 1
    before = count_objects()
    yield
    assert count_objects() == before


class PythonModel(tmm.ThermalMathematicalModel):
    """Made from parts that are Python objects, and knows its ThermalModel."""

    def __init__(self):
        network = tmm.ThermalNetwork()
        parameters = pcc.parameters.Parameters()
        formulas = pcc.parameters.Formulas(network, parameters)
        super().__init__("model", network, parameters, formulas, tmm.ThermalData(network))
        self.python_formulas = formulas
        self.thermal_model = None


class PythonThermalModel(tmm.ThermalModel):
    def __init__(self):
        model = PythonModel()
        super().__init__("model", model, pcc.gmm.GeometryModel("geometry"))
        self.python_model = model
        model.thermal_model = self


def from_a_model_made_by_name():
    model = tmm.ThermalMathematicalModel("model")
    return tmm.ThermalModel("model", model, pcc.gmm.GeometryModel("geometry"))


def from_a_copied_model():
    copy = tmm.ThermalMathematicalModel("model").copy()
    return tmm.ThermalModel("model", copy, pcc.gmm.GeometryModel("geometry"))


MAKERS = {
    "ThermalModel": lambda: tmm.ThermalModel("model"),
    "copy": lambda: tmm.ThermalModel("model").copy(),
    "flattened": lambda: tmm.ThermalModel("model").flattened()[0],
    "from a model": from_a_model_made_by_name,
    "from a copied model": from_a_copied_model,
    "Python classes": PythonThermalModel,
}


def add_formula(tm, function):
    tm.tmm.formulas.add_callable_formula("QI1", function)


def add_extern_callback(tm, function):
    tm.tmm.python_extern_callback_solver_loop = function


def add_callback(tm, function):
    tm.callbacks.solver_loop = function


SLOTS = {
    "formula": (add_formula, lambda tm: tm.formulas.apply_formulas()),
    "extern callback": (
        add_extern_callback,
        lambda tm: tm.tmm.python_extern_callback_solver_loop(),
    ),
    "callback": (add_callback, lambda tm: tm.callbacks.invoke_solver_loop()),
}

REFERS_TO = {
    "nothing": lambda tm: (),
    "tm": lambda tm: (tm,),
    "tm.tmm": lambda tm: (tm.tmm,),
    "tm.solvers.tmm": lambda tm: (tm.solvers.tmm,),
    "tm.callbacks": lambda tm: (tm.callbacks,),
    "tm.formulas": lambda tm: (tm.formulas,),
    "tm.tmm.formulas": lambda tm: (tm.tmm.formulas,),
    "all": lambda tm: (tm.formulas, tm.solvers.tmm, tm.callbacks, tm.tmm, tm),
}


@pytest.mark.parametrize("make", MAKERS.values(), ids=MAKERS)
@pytest.mark.parametrize("refers_to", REFERS_TO.values(), ids=REFERS_TO)
@pytest.mark.parametrize(("add", "run"), SLOTS.values(), ids=SLOTS)
class TestThermalModel:
    def test_a_model_in_use_keeps_its_function(self, make, refers_to, add, run):
        """And once it is dropped, all of it is freed (see the fixture)."""
        tm = make()
        tm.tmm.add_node(1)
        add(tm, Function(*refers_to(tm)))
        gc.collect()
        run(tm)
        assert calls_of_every_function() == [1]


@pytest.mark.parametrize("make", MAKERS.values(), ids=MAKERS)
@pytest.mark.parametrize("part", ["tmm", "formulas", "callbacks"])
def test_a_part_in_use_keeps_the_function(make, part):
    tm = make()
    tm.tmm.add_node(1)
    kept = getattr(tm, part)
    if part == "callbacks":
        tm.callbacks.solver_loop = Function(tm)
    else:
        tm.tmm.formulas.add_callable_formula("QI1", Function(tm))
    del tm
    gc.collect()
    if part == "tmm":
        kept.formulas.apply_formulas()
    elif part == "formulas":
        kept.apply_formulas()
    else:
        kept.invoke_solver_loop()
    assert calls_of_every_function() == [1]


@pytest.mark.parametrize("make", MAKERS.values(), ids=MAKERS)
def test_the_model_of_a_callback_context(make):
    """A callback may keep the model it is given."""
    tm = make()
    tm.tmm.add_node(1)
    kept = []

    def callback(context):
        kept.append(context.tmm)

    tm.callbacks.solver_loop = callback
    tm.callbacks.invoke_solver_loop()
    gc.collect()
    tm.callbacks.invoke_solver_loop()
    assert len(kept) == 2
    assert kept[0] is tm.tmm


MODELS = {
    "by name": lambda: tmm.ThermalMathematicalModel("model"),
    "copy": lambda: tmm.ThermalMathematicalModel("model").copy(),
    "flattened": lambda: tmm.ThermalMathematicalModel("model").flattened()[0],
    "from parts": PythonModel,
}


@pytest.mark.parametrize("make", MODELS.values(), ids=MODELS)
@pytest.mark.parametrize("of", ["model", "formulas"])
def test_a_thermal_mathematical_model(make, of):
    model = make()
    model.add_node(1)
    refers_to = model if of == "model" else model.formulas
    model.formulas.add_callable_formula("QI1", Function(refers_to))
    model.python_extern_callback_solver_loop = Function(refers_to)
    del refers_to
    gc.collect()
    model.formulas.apply_formulas()
    model.python_extern_callback_solver_loop()
    assert model.nodes.get_qi(1) == 7.0


def test_formulas_in_use_after_their_model():
    model = PythonModel()
    model.add_node(1)
    formulas = model.formulas
    formulas.add_callable_formula("QI1", Function(model))
    del model
    gc.collect()
    formulas.apply_formulas()
    assert formulas.find("QI1").get_value() == 7.0


@pytest.mark.parametrize("dropped", [0, 1])
def test_a_formulas_shared_by_two_models(dropped):
    network = tmm.ThermalNetwork()
    parameters = pcc.parameters.Parameters()
    formulas = pcc.parameters.Formulas(network, parameters)
    models = [
        tmm.ThermalMathematicalModel(
            name, network, parameters, formulas, tmm.ThermalData(network)
        )
        for name in ("a", "b")
    ]
    models[0].add_node(1)
    formulas.add_callable_formula("QI1", Function(*models))
    models[0].python_extern_callback_solver_loop = Function(models[1])
    models[1].python_extern_callback_solver_loop = Function(models[0])
    del formulas
    del models[dropped]
    gc.collect()
    models[0].formulas.apply_formulas()
    models[0].python_extern_callback_solver_loop()
    assert sorted(calls_of_every_function()) == [0, 1, 1]


@pytest.mark.parametrize("dropped", [0, 1])
def test_a_model_given_to_two_thermal_models(dropped):
    model = PythonModel()
    model.add_node(1)
    thermal_models = [
        tmm.ThermalModel(name, model, pcc.gmm.GeometryModel(name)) for name in ("a", "b")
    ]
    model.formulas.add_callable_formula("QI1", Function(model, *thermal_models))
    for thermal_model in thermal_models:
        thermal_model.callbacks.solver_loop = Function(*thermal_models)
    del model, thermal_model
    del thermal_models[dropped]
    gc.collect()
    thermal_models[0].tmm.formulas.apply_formulas()
    thermal_models[0].callbacks.invoke_solver_loop()
    assert sorted(calls_of_every_function()) == [0, 1, 1]


def test_a_callback_acts_in_a_solve_after_a_collection():
    """2 W without the heater give 284 K, the 10 W of the heater 300 K."""
    tm = tmm.ThermalModel("model")
    tm.tmm.add_node(1)
    sink = tmm.Node(2)
    sink.type = pcc.NodeType.BOUNDARY
    sink.T = 280.0
    tm.tmm.add_node(sink)
    tm.tmm.add_conductive_coupling(1, 2, 0.5)
    tm.tmm.nodes.set_T(1, 280.0)
    tm.tmm.nodes.set_qi(1, 2.0)

    class Heater:
        def __init__(self, model):
            self.model = model

        def control(self):
            self.model.nodes.set_qi(1, 10.0)

    tm.tmm.python_extern_callback_solver_loop = Heater(tm.tmm).control
    gc.collect()
    solver = tm.solvers.steady.steady_state
    solver.max_iterations = 50
    solver.initialize()
    solver.solve()
    assert tm.tmm.nodes.get_T(1) == pytest.approx(300.0)
