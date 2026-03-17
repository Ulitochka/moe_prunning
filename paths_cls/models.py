from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier


def build_logreg_pipeline(model_config):
    """Build LogisticRegression pipeline from config."""
    steps = [
        (
            "clf",
            # https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.LogisticRegression.html
            LogisticRegression(
                C=model_config.C,
                l1_ratio=model_config.l1_ratio,
                solver=model_config.solver,
                max_iter=model_config.max_iter,
                class_weight=model_config.class_weight,
                verbose=1,
            ),
        )
    ]
    return Pipeline(steps=steps)


def build_random_forest_pipeline(model_config):
    """Build RandomForestClassifier pipeline from config."""
    steps = [
        (
            "clf",
            # https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.RandomForestClassifier.html
            RandomForestClassifier(
                n_estimators=model_config.n_estimators,
                criterion=model_config.criterion,
                max_depth=model_config.max_depth,
                min_samples_split=model_config.min_samples_split,
                min_samples_leaf=model_config.min_samples_leaf,
                max_features=model_config.max_features,
                class_weight=model_config.class_weight,
                n_jobs=model_config.n_jobs,
                random_state=model_config.random_state,
                verbose=model_config.verbose,
            ),
        )
    ]
    return Pipeline(steps=steps)


def build_gradient_boosting_pipeline(model_config):
    """Build GradientBoostingClassifier pipeline from config."""
    steps = [
        (
            "clf",
            # https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.GradientBoostingClassifier.html
            GradientBoostingClassifier(
                loss=model_config.loss,
                learning_rate=model_config.learning_rate,
                n_estimators=model_config.n_estimators,
                subsample=model_config.subsample,
                criterion=model_config.criterion,
                min_samples_split=model_config.min_samples_split,
                min_samples_leaf=model_config.min_samples_leaf,
                max_depth=model_config.max_depth,
                max_features=model_config.max_features,
                random_state=model_config.random_state,
                verbose=model_config.verbose,
            ),
        )
    ]
    return Pipeline(steps=steps)
