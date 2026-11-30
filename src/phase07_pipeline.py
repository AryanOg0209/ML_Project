"""Serializable Phase 07 candidate with its fitted feature and target transforms."""
from dataclasses import dataclass

import numpy as np

from src.phase05_study import normalized
from src.phase07_tuning import dense, f32, prediction


def native_frame(X, fields):
    output = X.copy()
    output[list(fields)] = output[list(fields)].fillna("__MISSING__").astype(str)
    return output


@dataclass
class ValuationCandidate:
    model: object
    features: tuple
    categories: tuple
    preprocessor: object
    pca: object
    components: int
    boxcox_power: float
    max_train_price: float

    def predict(self, X):
        numeric = normalized(X.loc[:, list(self.features)],list(self.categories))
        data = (native_frame(numeric,self.categories) if self.preprocessor is None
                else f32(self.preprocessor.transform(numeric)))
        if self.pca is not None:
            data = f32(self.pca.transform(dense(data)))[:,:self.components]
        return prediction(self.model,data,self.boxcox_power,self.max_train_price)


def model_complexity(model):
    from sklearn.ensemble import AdaBoostRegressor, GradientBoostingRegressor, RandomForestRegressor

    if hasattr(model,"coef_"):
        return "coefficients",int(np.size(model.coef_))
    if hasattr(model,"tree_"):
        return "tree_nodes",int(model.tree_.node_count)
    if isinstance(model,(AdaBoostRegressor,GradientBoostingRegressor,RandomForestRegressor)):
        trees = np.asarray(model.estimators_,dtype=object).ravel()
        return "tree_nodes",sum(int(est.tree_.node_count) for est in trees)
    if hasattr(model,"tree_count_"):
        return "trees",int(model.tree_count_)
    if hasattr(model,"get_booster"):
        return "trees",int(model.get_booster().num_boosted_rounds())
    return "trees",int(model.booster_.num_trees())
