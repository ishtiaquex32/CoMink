import numpy as np
from xgboost import XGBClassifier


def fit_two_stage_xgb(X_train, y_train, X_val, y_val, X_test, xgb_cfg, seed=42, n_jobs=-1):
    common = dict(
        objective="binary:logistic",
        eval_metric="auc",
        tree_method="hist",
        device=xgb_cfg.get("device", "cpu"),
        random_state=seed,
        n_jobs=n_jobs,
    )

    selector = XGBClassifier(**xgb_cfg["selector"], **common)
    selector.fit(X_train, y_train)
    selected_idx = np.flatnonzero(selector.feature_importances_ > 0)
    if selected_idx.size == 0:
        raise RuntimeError("No nonzero-importance features selected.")

    model = XGBClassifier(**xgb_cfg["final"], **common)
    model.fit(
        X_train[:, selected_idx],
        y_train,
        eval_set=[(X_val[:, selected_idx], y_val)],
        verbose=False,
    )

    val_prob = model.predict_proba(X_val[:, selected_idx])[:, 1]
    test_prob = model.predict_proba(X_test[:, selected_idx])[:, 1]
    return model, selected_idx, val_prob, test_prob
