# Moving from 0.24 to 0.25

pycanha-core 0.25 compiles all the formulas of a model into one program and
replaces the time and temperature variables with tables of the parameters.
The Python names that went with the old formula types are gone. This page
lists each one with what replaces it, then the changes of behaviour.

## Removed or changed names

| 0.24 | 0.25 |
|---|---|
| `formulas.add_parameter_formula(target, "k")`, `ParameterFormula(entity, parameters, "k")` | `formulas.add_formula(target, "k")` |
| `formulas.add_value_formula(target, 2.5)`, `ValueFormula(entity)` with `set_value` | `formulas.add_formula(target, 2.5)`; to change the value later, write it as a parameter (`add_formula(target, "q")`, then `parameters.set_parameter("q", ...)`) |
| `formulas.add_expression_formula(target, expression)` | `formulas.add_formula(target, expression)` |
| `formulas.create_parameter_formula(entity, "k")` | `formulas.create_formula(entity, "k")` |
| `formula.compile_formula()`, `formula.apply_formula()`, `formula.apply_compiled_formula()` | add the formula to a collection and call `formulas.apply_formulas()`; `formula.get_value()` gives its value without writing it |
| `formulas.apply_compiled_formulas()` | `formulas.apply_formulas()`, which compiles only when something changed |
| `formulas.add_formula(...)` returned the formula | it returns `None`; `formulas.find(target)` gives the formula |
| `formulas.parameter_dependencies` (parameter → formulas) | `formulas.dependencies().parameters` (parameter → targets); also `.entities` and `.tables` |
| `Parameters.get_memory_address(name)` | none: formulas no longer read values by address |
| `tmm.add_time_variable(name, x, y, interpolation, extrapolation)` | `tmm.parameters.add_table(name, LookupTable1D(x, y, interpolation, extrapolation), "time")`; formulas read `name` as a parameter |
| `tmm.add_temperature_variable(name, x, y, ...)` | `tmm.parameters.add_table(name, LookupTable1D(x, y, ...))`; formulas call it, e.g. `"0.01 * name((T1 + T2) / 2)"` |
| `tmm.has_time_variable`, `get_time_variable`, `remove_time_variable` and the temperature ones; `TimeVariable`, `TemperatureVariable` | `parameters.has_table(name)`, `parameters.table(name)` (a copy, class `Table`), `parameters.remove_table(name)` |
| `tmm.python_apply_formulas = function` | `formulas.add_callable_formula(target, function)`: the function takes no arguments and returns the target's value |
| `tmm.python_formulas_active` | `formulas.active` |
| `tmm.internal_callbacks_active` | none: the time, the tables and the formulas are updated in every callback; `callbacks_active` switches the user callbacks only |
| `Formula.entity` was a reference into the formula | it is a copy of the target entity |

## Changes of behaviour

- **Order of formulas written as functions.** A callable formula runs at its
  place in the insertion order, like any other formula; it counts as reading
  every entity, so a formula added after it reads its result. In 0.24 the
  functions of `python_apply_formulas` ran after all the other formulas. To
  get that order, add the callable formulas last, or move one there with
  `formulas.move_formula_to_end(target)` after adding other formulas.
- **Derivatives.** `Formulas.calculate_derivatives()` checks that every
  formula that reads only parameters has derivatives. The formula objects
  that `formulas.formulas` and `find()` return are built for each call; their
  `get_derivative_values()` gives the derivatives at the current parameter
  values.
- **Tables at `time` outside a solve.** The `time` parameter follows
  `tmm.time` in the callbacks only. After setting `tmm.time` outside a solve,
  `tmm.callback_solver_loop()` publishes the tables at that time and applies
  the formulas; `formulas.apply_formulas()` alone publishes them at the time
  of the last callback. `callbacks_active = False` no longer stops the
  formulas: use `formulas.active = False`.
- **Iteration defaults of the solvers.** The steady state and every time step
  now relax their iterations by default (`relaxation_mode = ADAPTIVE`). A
  loop whose changes shrink four times or more per iteration stays undamped
  and gives 0.24's iterations; a slower loop is damped, so its results can
  move within the tolerance. `relaxation_mode = RelaxationMode.FIXED` with
  `relaxation = 1.0` reproduces 0.24.
- **Capacities that change within a time step.** `capacity_scheme =
  AVERAGE_RATE` (the default) gives 0.24's steps when the capacities are
  constant. When a formula or a callback changes a capacity during a step,
  both schemes give results that differ from 0.24, which took the capacity of
  the start of the step on the right-hand side and the current one on the
  left; no setting reproduces that. `AVERAGE_CAPACITY` conserves energy
  exactly for a capacity linear in temperature.
- **`Table.lookup_table` is a copy.** A table keeps the slope of every
  segment, so its data changes only through
  `Parameters.set_table_values` / `set_table_x`, or by adding it again.
- **Loads** are stored per node or not at all; nothing changes in Python.
