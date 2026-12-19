import importlib

import pytest


def test_src_package_imports() -> None:
    module = importlib.import_module("src")
    assert module.__name__ == "src"


@pytest.mark.parametrize(
    "module_name",
    ["ortools", "pandas", "numpy", "sklearn", "streamlit", "plotly"],
)
def test_runtime_dependencies_import(module_name: str) -> None:
    module = importlib.import_module(module_name)
    assert module.__name__ == module_name


def test_cpsat_solves_single_variable_model() -> None:
    from ortools.sat.python import cp_model

    model = cp_model.CpModel()
    x = model.new_int_var(0, 10, "x")
    model.add(x >= 7)
    model.minimize(x)

    solver = cp_model.CpSolver()
    status = solver.solve(model)

    assert status == cp_model.OPTIMAL
    assert solver.value(x) == 7


def test_numpy_and_pandas_dataframe_sum() -> None:
    import numpy as np
    import pandas as pd

    values = np.array([10, 20, 30], dtype=np.int64)
    frame = pd.DataFrame({"amount": values})

    assert int(frame["amount"].sum()) == 60
