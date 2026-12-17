"""Unit tests for `BaseModelManager` and `SelfDisposingModel`, with a stub model (no weights, no GPU).

Every call that could deadlock runs in a worker thread with a timeout, so a regression fails
the test instead of hanging the suite.
"""

from collections.abc import Callable
import threading

import pytest

from speaches.executors.shared.base_model_manager import BaseModelManager

MODEL_ID = "stub/model"
TIMEOUT_S = 5


class StubModel:
    pass


class StubModelManager(BaseModelManager[StubModel]):
    def __init__(self, ttl: int) -> None:
        super().__init__(ttl)
        self.loads = 0

    def _load_fn(self, model_id: str) -> StubModel:  # noqa: ARG002
        self.loads += 1
        return StubModel()


def run_with_timeout[R](fn: Callable[[], R]) -> R:
    """Run `fn` in a thread; fail if it doesn't return within TIMEOUT_S (a deadlock)."""
    result: list[R] = []
    error: list[BaseException] = []

    def target() -> None:
        try:
            result.append(fn())
        except BaseException as e:  # noqa: BLE001
            error.append(e)

    thread = threading.Thread(target=target, daemon=True)
    thread.start()
    thread.join(TIMEOUT_S)
    if thread.is_alive():
        pytest.fail(f"did not return within {TIMEOUT_S}s (deadlock?)")
    if error:
        raise error[0]
    return result[0]


def loaded(manager: BaseModelManager) -> list[str]:
    """What `GET /api/ps` reports: the models whose weights are in memory."""
    return [model_id for model_id, model in manager.loaded_models.items() if model.model is not None]


def test_unload_model_returns_and_frees_the_model() -> None:
    manager = StubModelManager(ttl=-1)
    with manager.load_model(MODEL_ID):
        pass
    assert loaded(manager) == [MODEL_ID]

    run_with_timeout(lambda: manager.unload_model(MODEL_ID))

    assert loaded(manager) == []
    # the manager's lock is free again: a later load doesn't hang
    run_with_timeout(lambda: manager.load_model(MODEL_ID).__enter__())
    assert loaded(manager) == [MODEL_ID]


def test_unload_model_of_an_unknown_model_raises_key_error() -> None:
    manager = StubModelManager(ttl=-1)
    with pytest.raises(KeyError):
        run_with_timeout(lambda: manager.unload_model(MODEL_ID))


def test_a_refused_unload_keeps_the_model_listed() -> None:
    manager = StubModelManager(ttl=-1)
    handle = manager.load_model(MODEL_ID)
    with handle:
        with pytest.raises(ValueError, match="still in use"):
            run_with_timeout(lambda: manager.unload_model(MODEL_ID))
        # the weights are still in memory, so the model must still be listed
        assert loaded(manager) == [MODEL_ID]
        # and a second request gets the same copy instead of loading another one
        with manager.load_model(MODEL_ID) as model:
            assert model is handle.model
    assert manager.loads == 1

    run_with_timeout(lambda: manager.unload_model(MODEL_ID))
    assert loaded(manager) == []


def test_a_model_reloaded_after_it_expired_is_listed_and_not_duplicated() -> None:
    # a request takes the handle from `load_model`, then the model expires (ttl=0 unloads as soon
    # as the last user leaves) before the request enters it
    manager = StubModelManager(ttl=0)
    handle = manager.load_model(MODEL_ID)
    with handle:
        pass
    assert loaded(manager) == []

    with handle as model:
        # the request reloads the weights: they're in memory, so they must be listed
        assert loaded(manager) == [MODEL_ID]
        # and a concurrent request shares that copy instead of loading a second one
        with manager.load_model(MODEL_ID) as other:
            assert other is model
    assert manager.loads == 2
