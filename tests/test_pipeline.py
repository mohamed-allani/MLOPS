# Exemple de test unitaire genere automatiquement par le pipeline Prefect.
import importlib

import pytest

ML_FUNCTIONS = (
    "prepare_data",
    "train_model",
    "save_model",
    "load_model",
    "evaluate_model",
)


def _find(name):
    for module_name in ("main", "model_pipeline"):
        module = importlib.import_module(module_name)
        if hasattr(module, name):
            return getattr(module, name)
    return None


@pytest.mark.parametrize("name", ML_FUNCTIONS)
def test_ml_function_is_available(name):
    function = _find(name)
    assert function is not None, f"{name} introuvable"
    assert callable(function)


def test_pipeline_flows_are_defined():
    module = pytest.importorskip("pipeline_prefect")
    expected = {
        "all_flow": "all",
        "train_flow": "train",
        "evaluate_flow": "evaluate",
        "code_flow": "code",
    }
    for attribute, flow_name in expected.items():
        assert getattr(module, attribute).name == flow_name
