"""Test that Python callbacks stored in C++ no longer create uncollectable cycles.

ThermalMathematicalModel and CallbackRegistry hold Python callables inside C++
std::function members. Their bindings implement tp_traverse/tp_clear so that
reference cycles through those members (callback -> ... -> model -> callback)
are visible to Python's cyclic garbage collector and get collected instead of
leaking until interpreter shutdown.
"""

import gc
import weakref

import pycanha_core as pcc


class Holder:
    """Refers to a model, as a bound method used as a callback or formula does."""

    def __init__(self, model):
        self.model = model

    def power(self):
        return 1.0

    def cb(self, *args):
        pass


class TestOwnership:
    """Each hidden reference is visited by the one Python object that owns it."""

    def test_a_formulas_shared_with_a_model_keeps_its_functions(self):
        network = pcc.tmm.ThermalNetwork()
        parameters = pcc.parameters.Parameters()
        formulas = pcc.parameters.Formulas(network, parameters)
        data = pcc.tmm.ThermalData(network)
        tmm = pcc.tmm.ThermalMathematicalModel("m", network, parameters, formulas, data)
        tmm.add_node(1)
        holder = Holder(tmm)
        formulas.add_callable_formula("QI1", holder.power)

        del tmm, holder
        gc.collect()

        # The model is still reachable through formulas: nothing was released.
        formulas.apply_formulas()
        assert formulas.find("QI1").get_value() == 1.0

    def test_a_formulas_created_from_python_collects_its_own_cycle(self):
        network = pcc.tmm.ThermalNetwork()
        parameters = pcc.parameters.Parameters()
        formulas = pcc.parameters.Formulas(network, parameters)
        data = pcc.tmm.ThermalData(network)
        tmm = pcc.tmm.ThermalMathematicalModel("m", network, parameters, formulas, data)
        tmm.add_node(1)

        class Owner:
            def __init__(self, formulas):
                self.formulas = formulas

            def power(self):
                return 2.0

        owner = Owner(formulas)
        formulas.add_callable_formula("QI1", owner.power)
        probe = weakref.ref(owner)

        del tmm
        del formulas, owner
        gc.collect()

        assert probe() is None

    def test_a_thermal_model_collects_the_formulas_of_its_model(self):
        tm = pcc.tmm.ThermalModel("model")
        tm.tmm.add_node(1)
        holder = Holder(tm)
        tm.tmm.formulas.add_callable_formula("QI1", holder.power)
        probe = weakref.ref(holder)

        del tm, holder
        gc.collect()

        assert probe() is None

    def test_a_thermal_model_collects_the_callbacks_of_its_model(self):
        tm = pcc.tmm.ThermalModel("model")
        holder = Holder(tm)
        tm.tmm.python_extern_callback_solver_loop = holder.cb
        probe = weakref.ref(holder)

        del tm, holder
        gc.collect()

        assert probe() is None

    def test_a_wrapper_of_the_model_releases_nothing(self):
        tm = pcc.tmm.ThermalModel("model")
        tm.tmm.add_node(1)
        tm.tmm.formulas.add_callable_formula("QI1", lambda: 4.0)
        wrapper = tm.tmm

        gc.collect()
        wrapper.formulas.apply_formulas()

        assert wrapper.nodes.get_qi(1) == 4.0
        del wrapper
        gc.collect()
        tm.tmm.formulas.apply_formulas()
        assert tm.tmm.nodes.get_qi(1) == 4.0


class TestTmmCallbackCycles:
    def test_callable_formula_cycle_is_collected(self):
        tmm = pcc.tmm.ThermalMathematicalModel("model")
        tmm.add_node(1)

        class Holder:
            def __init__(self, model):
                self.model = model

            def power(self):
                return 1.0

        holder = Holder(tmm)
        tmm.formulas.add_callable_formula("QI1", holder.power)
        probe = weakref.ref(holder)

        del tmm, holder
        gc.collect()

        assert probe() is None

    def test_callable_formula_added_by_copy_cycle_is_collected(self):
        tmm = pcc.tmm.ThermalMathematicalModel("model")
        tmm.add_node(1)

        class Holder:
            def __init__(self, model):
                self.model = model

            def power(self):
                return 1.0

        holder = Holder(tmm)
        entity = pcc.parameters.Entity.qi(tmm.network, 1)
        tmm.formulas.add_formula(pcc.parameters.CallableFormula(entity, holder.power))
        probe = weakref.ref(holder)

        del tmm, holder, entity
        gc.collect()

        assert probe() is None

    def test_callable_formula_without_cycle_still_runs(self):
        tmm = pcc.tmm.ThermalMathematicalModel("model")
        tmm.add_node(1)
        tmm.formulas.add_callable_formula("QI1", lambda: 3.0)

        gc.collect()
        tmm.formulas.apply_formulas()

        assert tmm.nodes.get_qi(1) == 3.0

    def test_extern_callback_cycles_are_collected(self):
        tmm = pcc.tmm.ThermalMathematicalModel("model")

        class Holder:
            def __init__(self, model):
                self.model = model

            def cb(self):
                pass

        holder = Holder(tmm)
        tmm.python_extern_callback_solver_loop = holder.cb
        tmm.python_extern_callback_transient_time_change = holder.cb
        tmm.python_extern_callback_transient_after_timestep = holder.cb
        probe = weakref.ref(holder)

        del tmm, holder
        gc.collect()

        assert probe() is None

    def test_assigned_callback_still_fires(self):
        tmm = pcc.tmm.ThermalMathematicalModel("model")
        hits = []
        tmm.python_extern_callback_solver_loop = lambda: hits.append(1)

        tmm.python_extern_callback_solver_loop()

        assert hits == [1]


class TestCallbackRegistryCycles:
    def test_registry_callback_cycle_is_collected(self):
        tm = pcc.tmm.ThermalModel("model")
        registry = tm.callbacks

        class Holder:
            def __init__(self, tm, registry):
                self.tm = tm
                self.registry = registry

            def cb(self, context):
                pass

        holder = Holder(tm, registry)
        registry.solver_loop = holder.cb
        registry.time_change = holder.cb
        registry.after_timestep = holder.cb
        probe = weakref.ref(holder)

        del tm, registry, holder
        gc.collect()

        assert probe() is None

    def test_registry_callback_still_fires(self):
        tm = pcc.tmm.ThermalModel("model")
        seen = []
        tm.callbacks.solver_loop = lambda context: seen.append(context.tm.name)

        tm.callbacks.invoke_solver_loop()

        assert seen == ["model"]
