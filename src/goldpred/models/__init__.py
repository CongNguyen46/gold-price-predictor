from goldpred.models.base import Model
from goldpred.models.drift import DriftModel
from goldpred.models.lgbm import LgbmModel
from goldpred.models.lstm import LstmModel
from goldpred.models.naive import NaiveModel
from goldpred.models.ridge import RidgeModel
from goldpred.models.v1_linear import V1LinearModel

REGISTRY: dict[str, type[Model]] = {
    cls.name: cls
    for cls in (NaiveModel, DriftModel, V1LinearModel, RidgeModel, LgbmModel, LstmModel)
}

__all__ = ["REGISTRY", "Model"]
