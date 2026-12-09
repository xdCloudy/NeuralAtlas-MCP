import pytest

from neuralatlas.config import Settings
from neuralatlas.schema import Experiment, Limits, ModelSpec
from neuralatlas.service import Service


@pytest.fixture
def settings(tmp_path):
    return Settings(
        tmp_path / "weights",
        tmp_path / "state",
        {"fixture": ModelSpec(backend="fixture")},
        Limits(),
    )


@pytest.fixture
def service(settings):
    app = Service(settings)
    yield app
    app.close()


@pytest.fixture
def design():
    return Experiment(
        hypothesis="Causal averaging carries the source token to the readout",
        dataset="analytic-transformer-heldout-v1",
        discovery=[[2, 0]],
        held_out=[[4, 0], [6, 0], [8, 0], [10, 0]],
        layer=0,
        site="attention",
        coordinate=0,
        control_coordinate=1,
        target_token=1,
        reference_token=0,
        min_effect=2,
        seed=7,
    )
