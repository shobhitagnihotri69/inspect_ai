import os
import subprocess
import sys
from pathlib import Path
from typing import Any, Generator

import pytest
from tenacity import Future as AttemptFuture
from tenacity import RetryError

from inspect_ai import Task, eval
from inspect_ai._util.error import exception_message
from inspect_ai._util.registry import _registry
from inspect_ai.dataset import Sample
from inspect_ai.model import (
    ChatMessage,
    GenerateConfig,
    ModelAPI,
    ModelOutput,
    get_model,
    modelapi,
)
from inspect_ai.solver import generate
from inspect_ai.tool import ToolChoice, ToolInfo

# Extension tests install a startup hook into this interpreter's environment.
ISOLATE_EXTENSIONS = (
    "from unittest.mock import patch; "
    "patch('inspect_ai._util.entrypoints.entry_points', return_value=[]).start(); "
)
CLI_ARGS = [
    "-c",
    ISOLATE_EXTENSIONS + "import runpy; "
    "runpy.run_module('inspect_ai._cli.main', run_name='__main__')",
]


@pytest.mark.parametrize("entrypoint", ["cli", "environment", "python"])
def test_quiet_display_reports_prerequisite_errors(
    entrypoint: str, tmp_path: Path
) -> None:
    env = {**os.environ, "INSPECT_EVAL_CTL_SERVER": "false"}
    expected = "No inspect tasks were found"
    args = [
        *CLI_ARGS,
        "eval",
        "missing.py",
        "--model",
        "mockllm/model",
    ]
    if entrypoint == "cli":
        args.extend(["--display", "none"])
    elif entrypoint == "environment":
        env["INSPECT_DISPLAY"] = "none"
    else:
        args = [
            "-c",
            ISOLATE_EXTENSIONS + "from inspect_ai import Task, eval; "
            "from inspect_ai.dataset import Sample; "
            "eval(Task(dataset=[Sample(input='hi')]), "
            "model='mockllm/model[dev]', cost_limit=1, display='none')",
        ]
        expected = "mockllm/model[dev]"

    result = subprocess.run(
        [sys.executable, *args],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
    )

    assert result.returncode == 1
    assert result.stdout == ""
    assert expected in result.stderr
    assert "Traceback" not in result.stderr


def test_quiet_prerequisite_error_uses_current_stderr(tmp_path: Path) -> None:
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            ISOLATE_EXTENSIONS + "import sys; "
            "sys.stderr = open('errors.txt', 'w'); "
            "from inspect_ai import Task, eval; "
            "from inspect_ai.dataset import Sample; "
            "eval(Task(dataset=[Sample(input='hi')]), "
            "model='mockllm/model', cost_limit=1, display='none')",
        ],
        cwd=tmp_path,
        env={**os.environ, "INSPECT_EVAL_CTL_SERVER": "false"},
        capture_output=True,
        text=True,
        timeout=60,
    )

    assert result.returncode == 1
    assert result.stdout == result.stderr == ""
    assert "cost_limit requires cost data" in (tmp_path / "errors.txt").read_text()


@pytest.mark.parametrize("args", [["--display", "plain"], ["--no-ansi"]])
def test_nonquiet_prerequisite_error_keeps_rendering(
    args: list[str], tmp_path: Path
) -> None:
    result = subprocess.run(
        [
            sys.executable,
            *CLI_ARGS,
            "eval",
            "missing.py",
            "--model",
            "mockllm/model",
            *args,
        ],
        cwd=tmp_path,
        env={**os.environ, "INSPECT_EVAL_CTL_SERVER": "false"},
        capture_output=True,
        text=True,
        timeout=60,
    )

    assert result.returncode == 1
    assert "No inspect tasks were found" in result.stdout
    assert result.stderr == ""
    assert "\x1b" not in result.stdout


def test_successful_quiet_eval_stays_silent(tmp_path: Path) -> None:
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            ISOLATE_EXTENSIONS + "from inspect_ai import Task, eval; "
            "from inspect_ai.dataset import Sample; "
            "eval(Task(dataset=[Sample(input='hi')]), "
            "model='mockllm/model', display='none')",
        ],
        cwd=tmp_path,
        env={**os.environ, "INSPECT_EVAL_CTL_SERVER": "false"},
        capture_output=True,
        text=True,
        timeout=60,
    )

    assert result.returncode == 0, result.stderr
    assert result.stdout == result.stderr == ""


class _RateLimitedError(Exception):
    pass


def _retry_error(cause: BaseException, chain: bool) -> RetryError:
    attempt = AttemptFuture(attempt_number=3)
    attempt.set_exception(cause)
    retry_error = RetryError(attempt)
    if chain:
        retry_error.__cause__ = cause
    return retry_error


@pytest.mark.parametrize("chain", [True, False])
def test_exception_message_reports_retry_error_cause(chain: bool) -> None:
    cause = _RateLimitedError("429 RESOURCE_EXHAUSTED")
    assert exception_message(_retry_error(cause, chain)) == repr(cause)


def test_exception_message_unwraps_nested_retry_errors() -> None:
    cause = _RateLimitedError("429 RESOURCE_EXHAUSTED")
    outer = _retry_error(_retry_error(cause, chain=True), chain=True)
    assert exception_message(outer) == repr(cause)


def test_exception_message_keeps_retry_error_without_attempt_error() -> None:
    retry_error = RetryError(AttemptFuture(attempt_number=1))
    assert exception_message(retry_error) == repr(retry_error)


class _AlwaysRateLimitedAPI(ModelAPI):
    def __init__(
        self,
        model_name: str,
        base_url: str | None = None,
        api_key: str | None = None,
        config: GenerateConfig = GenerateConfig(),
        **model_args: Any,
    ) -> None:
        super().__init__(model_name, base_url, api_key, [], config)

    async def generate(
        self,
        input: list[ChatMessage],
        tools: list[ToolInfo],
        tool_choice: ToolChoice,
        config: GenerateConfig,
    ) -> ModelOutput:
        raise _RateLimitedError("429 RESOURCE_EXHAUSTED: quota exceeded")

    def should_retry(self, ex: Exception) -> bool:
        return isinstance(ex, _RateLimitedError)


@pytest.fixture
def always_rate_limited(monkeypatch: pytest.MonkeyPatch) -> Generator[None, None, None]:
    async def no_sleep(seconds: float) -> None:
        pass

    monkeypatch.setattr("inspect_ai.model._retry._sleep", no_sleep)

    @modelapi(name="alwaysratelimited")
    def alwaysratelimited() -> type[ModelAPI]:
        return _AlwaysRateLimitedAPI

    yield
    del _registry["modelapi:alwaysratelimited"]


def test_exhausted_model_retries_log_the_provider_error(
    always_rate_limited: None,
) -> None:
    model = get_model("alwaysratelimited/model", config=GenerateConfig(max_retries=2))
    log = eval(
        Task(dataset=[Sample(input="hi")], solver=generate()),
        model=model,
        display="none",
        retry_on_error=0,
    )[0]

    expected = "_RateLimitedError('429 RESOURCE_EXHAUSTED: quota exceeded')"
    assert log.error is not None
    assert log.error.message == expected
    assert log.samples is not None
    sample_error = log.samples[0].error
    assert sample_error is not None
    assert sample_error.message == expected
