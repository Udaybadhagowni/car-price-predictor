# 📄 preprocessing/transformers.py - CORRECTED VERSION
import pandas as pd
import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.impute import SimpleImputer, KNNImputer
from sklearn.preprocessing import OrdinalEncoder
from category_encoders import TargetEncoder
from sklearn.ensemble import IsolationForest
import logging

logger = logging.getLogger(__name__)


class FeatureSegregator(BaseEstimator, TransformerMixin):
    """Automatically segregate features by type and missing value patterns"""

    def __init__(self, config):
        self.config = config
        self.numerical_features_ = None
        self.categorical_features_ = None
        self.high_cardinality_features_ = None
        self.low_cardinality_features_ = None
        self.high_missing_features_ = None
        self.low_missing_features_ = None
        self.zero_missing_features_ = None
        self.is_fitted_ = False

    def fit(self, X, y=None):
        self.is_fitted_ = True
        X = pd.DataFrame(X) if not isinstance(X, pd.DataFrame) else X

        # 1. Identify feature types
        self.numerical_features_ = X.select_dtypes(include=[np.number]).columns.tolist()
        self.categorical_features_ = X.select_dtypes(include=['object', 'category']).columns.tolist()

        # 2. Calculate missing percentages for ALL columns
        missing_percentage = (X.isnull().sum() / len(X)) * 100

        # 3. Categorize based on missing values
        self.high_missing_features_ = missing_percentage[
            missing_percentage > self.config.features.high_missing_threshold
            ].index.tolist()

        self.low_missing_features_ = missing_percentage[
            (missing_percentage > 0) &
            (missing_percentage <= self.config.features.high_missing_threshold)
            ].index.tolist()

        self.zero_missing_features_ = missing_percentage[
            missing_percentage == 0
            ].index.tolist()

        # 4. Identify high/low cardinality categorical features
        if self.categorical_features_:
            cardinality = {}
            for col in self.categorical_features_:
                # Handle NaN values
                unique_count = X[col].dropna().nunique()
                cardinality[col] = unique_count

            self.high_cardinality_features_ = [
                col for col, n_unique in cardinality.items()
                if n_unique > self.config.preprocessing.high_cardinality_threshold
            ]
            self.low_cardinality_features_ = [
                col for col in self.categorical_features_
                if col not in self.high_cardinality_features_
            ]
        else:
            self.high_cardinality_features_ = []
            self.low_cardinality_features_ = []

        logger.info(f"Feature segregation:")
        logger.info(f"  - Numerical: {len(self.numerical_features_)} features")
        logger.info(f"  - Categorical: {len(self.categorical_features_)} features")
        logger.info(
            f"  - High missing (> {self.config.features.high_missing_threshold}%): {len(self.high_missing_features_)}")
        logger.info(f"  - Low missing: {len(self.low_missing_features_)}")
        logger.info(f"  - High cardinality: {len(self.high_cardinality_features_)}")

        return self

    def transform(self, X):
        return X

    def get_feature_info(self):
        """Return complete feature segregation information"""
        return {
            'numerical': self.numerical_features_,
            'categorical': self.categorical_features_,
            'high_cardinality': self.high_cardinality_features_,
            'low_cardinality': self.low_cardinality_features_,
            'high_missing': self.high_missing_features_,
            'low_missing': self.low_missing_features_,
            'zero_missing': self.zero_missing_features_
        }


class AdvancedImputer(BaseEstimator, TransformerMixin):
    """Smart imputation - KNN for numerical, Mode for categorical"""

    def __init__(self, config, feature_segregator):
        self.config = config
        self.feature_segregator = feature_segregator
        self.imputers_ = {}
        self.column_order_ = None

    def fit(self, X, y=None):
        X = pd.DataFrame(X) if not isinstance(X, pd.DataFrame) else X
        feature_info = self.feature_segregator.get_feature_info()

        # Store column order
        self.column_order_ = X.columns.tolist()

        # Debug info
        logger.info(f"Setting up imputers for {len(X.columns)} columns...")

        # Fit imputers based on data type and missing percentage
        for col in X.columns:
            is_numerical = col in feature_info['numerical']
            is_high_missing = col in feature_info['high_missing']
            is_low_missing = col in feature_info['low_missing']

            if is_high_missing:
                # HIGH missing (> threshold)
                if is_numerical:
                    # Numerical with high missing: Use KNN
                    n_neighbors = min(self.config.preprocessing.knn_neighbors, len(X))
                    self.imputers_[col] = KNNImputer(n_neighbors=n_neighbors)
                else:
                    # Categorical with high missing: Use mode
                    self.imputers_[col] = SimpleImputer(
                        strategy='most_frequent',
                        fill_value='missing'
                    )

            elif is_low_missing:
                # LOW missing (0 < missing <= threshold)
                if is_numerical:
                    # Numerical with low missing: Use mean/median
                    self.imputers_[col] = SimpleImputer(
                        strategy=self.config.preprocessing.numerical_imputer_strategy
                    )
                else:
                    # Categorical with low missing: Use mode
                    self.imputers_[col] = SimpleImputer(
                        strategy='most_frequent',
                        fill_value='missing'
                    )
            else:
                # ZERO missing: No imputer needed
                self.imputers_[col] = None

        # Fit each imputer
        fitted_count = 0
        for col, imputer in self.imputers_.items():
            if imputer is not None:
                try:
                    # Handle single column
                    col_data = X[[col]].values

                    # For KNN imputer on single column, reshape
                    if isinstance(imputer, KNNImputer):
                        col_data = col_data.reshape(-1, 1)

                    imputer.fit(col_data)
                    fitted_count += 1
                except Exception as e:
                    logger.error(f"Failed to fit imputer for {col}: {str(e)}")
                    # Fallback to simple imputer
                    if col in feature_info['numerical']:
                        self.imputers_[col] = SimpleImputer(strategy='mean')
                    else:
                        self.imputers_[col] = SimpleImputer(strategy='most_frequent', fill_value='missing')
                    self.imputers_[col].fit(X[[col]])
                    fitted_count += 1

        logger.info(f"✓ Fitted {fitted_count} imputers successfully")
        return self

    def transform(self, X):
        X = pd.DataFrame(X) if not isinstance(X, pd.DataFrame) else X
        X_transformed = X.copy()

        for col, imputer in self.imputers_.items():
            if col in X_transformed.columns and imputer is not None:
                try:
                    col_data = X_transformed[[col]].values

                    # Reshape for KNN
                    if isinstance(imputer, KNNImputer):
                        col_data = col_data.reshape(-1, 1)

                    imputed = imputer.transform(col_data)
                    X_transformed[col] = imputed.ravel()
                except Exception as e:
                    logger.warning(f"Failed to impute {col}: {str(e)}")
                    # Keep original values

        return X_transformed[self.column_order_]


class SmartEncoder(BaseEstimator, TransformerMixin):
    """Smart encoding - Target encoding for high cardinality, Ordinal for low"""

    def __init__(self, config, feature_segregator):
        self.config = config
        self.feature_segregator = feature_segregator
        self.target_encoder_ = None
        self.ordinal_encoder_ = None

    def fit(self, X, y=None):
        X = pd.DataFrame(X) if not isinstance(X, pd.DataFrame) else X
        feature_info = self.feature_segregator.get_feature_info()

        # Target encoding for high cardinality features
        if (self.config.preprocessing.use_target_encoding and
                y is not None and
                feature_info['high_cardinality']):

            try:
                self.target_encoder_ = TargetEncoder(
                    cols=feature_info['high_cardinality']
                )
                self.target_encoder_.fit(X[feature_info['high_cardinality']], y)
                logger.info(f"✓ Target encoder fitted for {len(feature_info['high_cardinality'])} features")
            except Exception as e:
                logger.error(f"Failed to fit target encoder: {str(e)}")
                self.target_encoder_ = None

        # Ordinal encoding for low cardinality features
        if feature_info['low_cardinality']:
            try:
                self.ordinal_encoder_ = OrdinalEncoder(
                    handle_unknown='use_encoded_value',
                    unknown_value=-1
                )
                self.ordinal_encoder_.fit(X[feature_info['low_cardinality']])
                logger.info(f"✓ Ordinal encoder fitted for {len(feature_info['low_cardinality'])} features")
            except Exception as e:
                logger.error(f"Failed to fit ordinal encoder: {str(e)}")
                self.ordinal_encoder_ = None

        return self

    def transform(self, X, y=None):
        X = pd.DataFrame(X) if not isinstance(X, pd.DataFrame) else X
        X_transformed = X.copy()
        feature_info = self.feature_segregator.get_feature_info()

        # Apply target encoding
        if self.target_encoder_ is not None:
            try:
                high_card_data = self.target_encoder_.transform(
                    X[feature_info['high_cardinality']]
                )
                X_transformed[feature_info['high_cardinality']] = high_card_data
            except Exception as e:
                logger.warning(f"Target encoding failed: {str(e)}")

        # Apply ordinal encoding
        if self.ordinal_encoder_ is not None:
            try:
                low_card_data = self.ordinal_encoder_.transform(
                    X[feature_info['low_cardinality']]
                )
                low_card_df = pd.DataFrame(
                    low_card_data,
                    columns=feature_info['low_cardinality'],
                    index=X.index
                )
                X_transformed[feature_info['low_cardinality']] = low_card_df
            except Exception as e:
                logger.warning(f"Ordinal encoding failed: {str(e)}")

        return X_transformed


class PreprocessingPipeline:
    """Main preprocessing pipeline"""

    def __init__(self, config):
        self.config = config
        self.feature_segregator = FeatureSegregator(config)
        self.imputer = AdvancedImputer(config, self.feature_segregator)
        self.encoder = SmartEncoder(config, self.feature_segregator)
        self.outlier_detector = None
        self.is_fitted_ = False

    def fit(self, X, y=None):
        """Fit the preprocessing pipeline"""
        logger.info("=" * 50)
        logger.info("FITTING PREPROCESSING PIPELINE")
        logger.info("=" * 50)

        # 1. Feature segregation
        logger.info("Step 1: Feature segregation...")
        self.feature_segregator.fit(X)

        # 2. Imputation
        logger.info("Step 2: Imputation...")
        self.imputer.fit(X)
        X_imputed = self.imputer.transform(X)

        # 3. Encoding
        logger.info("Step 3: Encoding...")
        self.encoder.fit(X_imputed, y)
        X_encoded = self.encoder.transform(X_imputed)

        # 4. Outlier detection
        logger.info("Step 4: Outlier detection...")
        if self.config.preprocessing.outlier_contamination > 0:
            try:
                self.outlier_detector = IsolationForest(
                    n_estimators=100,
                    contamination=min(self.config.preprocessing.outlier_contamination, 0.5),
                    random_state=self.config.model.random_state,
                    verbose=0
                )
                self.outlier_detector.fit(X_encoded)
                logger.info(f"✓ Outlier detector fitted")
            except Exception as e:
                logger.error(f"Failed to fit outlier detector: {str(e)}")
                self.outlier_detector = None

        self.is_fitted_ = True
        logger.info("=" * 50)
        logger.info("PREPROCESSING PIPELINE FITTED SUCCESSFULLY")
        logger.info("=" * 50)
        return self

    def transform(self, X, y=None, remove_outliers=True):
        """Transform data through pipeline"""
        if not self.is_fitted_:
            raise ValueError("Pipeline not fitted. Call fit() first.")

        # 1. Imputation
        X_imputed = self.imputer.transform(X)

        # 2. Encoding
        X_encoded = self.encoder.transform(X_imputed)

        # 3. Outlier handling
        if remove_outliers and y is not None and self.outlier_detector is not None:
            outliers = self.outlier_detector.predict(X_encoded)
            mask = outliers == 1
            return X_encoded[mask], y[mask]
        elif remove_outliers and self.outlier_detector is not None:
            outliers = self.outlier_detector.predict(X_encoded)
            mask = outliers == 1
            return X_encoded[mask]
        else:
            return X_encoded