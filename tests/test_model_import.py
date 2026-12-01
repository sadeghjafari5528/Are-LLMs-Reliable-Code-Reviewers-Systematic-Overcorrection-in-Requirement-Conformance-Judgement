import model


def test_model_module_imports_without_requiring_dotenv_at_runtime() -> None:
    assert callable(model.load_dotenv)
    assert model.OpenAIModel.__name__ == "OpenAIModel"


def test_gpt6_models_use_responses_api() -> None:
    class FakeResponses:
        def create(self, **kwargs):
            assert kwargs["model"] == "gpt-6.2-astra"
            assert kwargs["reasoning"] == {"effort": "medium"}
            return type("Response", (), {"output_text": "  YES  "})()

    wrapper = object.__new__(model.OpenAIModel)
    wrapper.model_name = "gpt-6.2-astra"
    wrapper.config = model.ModelCallConfig()
    wrapper.client = type("Client", (), {"responses": FakeResponses()})()
    assert wrapper.check_requirement("test") == "YES"
