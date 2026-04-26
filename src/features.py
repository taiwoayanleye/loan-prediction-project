import pandas as pd

def get_feature_importance(model, feature_names):
    coef = model.coef_[0]

    df = pd.DataFrame({
        "feature": feature_names,
        "coefficient": coef,
        "abs_coefficient": abs(coef)
    })

    return df.sort_values(by="abs_coefficient", ascending=False)