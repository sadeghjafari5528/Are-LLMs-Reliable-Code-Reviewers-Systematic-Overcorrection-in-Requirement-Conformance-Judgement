import model


def test_model_module_imports_without_requiring_dotenv_at_runtime() -> None:
    assert callable(model.load_dotenv)
    assert model.OpenAIModel.__name__ == "OpenAIModel"
