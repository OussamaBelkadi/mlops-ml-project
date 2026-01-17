from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, FunctionTransformer
from sklearn.impute import SimpleImputer


def _clip(X):
    return X.clip(-3, 3)


def build_numeric_preprocess():
    """
    Prétraitement enrichi :
    - imputation médiane
    - standardisation
    - clipping des valeurs
    """
    return Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("clip", FunctionTransformer(_clip)),
    ])
