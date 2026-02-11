# 📄 preprocessing/feature_engineering.py - CREATE NEW FEATURES
import pandas as pd
import numpy as np
import re


class FeatureEngineer:
    def __init__(self, config):
        self.config = config
        self.luxury_brands = set(config.features.luxury_brands)

    @staticmethod
    def extract_cylinders(engine_str: str) -> int:
        if pd.isna(engine_str):
            return 4

        patterns = [
            r'(\d+)\s*Cyl',
            r'V(\d+)[^\d]',
            r'I(\d+)[^\d]',
            r'Inline\s*(\d+)'
        ]

        for pattern in patterns:
            match = re.search(pattern, str(engine_str), re.IGNORECASE)
            if match:
                return int(match.group(1))
        return 4

    @staticmethod
    def accident_to_score(accident_str: str) -> int:
        if pd.isna(accident_str):
            return 1

        accident_str = str(accident_str).lower()
        if 'none' in accident_str:
            return 0
        elif 'at least 1' in accident_str:
            return 1
        else:
            return 2

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()

        # 1. Engine features
        df['cylinder_count'] = df['engine'].apply(self.extract_cylinders)

        if 'horsepower' in df.columns:
            df['hp_per_cylinder'] = (
                    df['horsepower'] / df['cylinder_count']
            ).replace([np.inf, -np.inf], np.nan)

        # 2. Brand features
        df['is_luxury'] = df['brand'].isin(self.luxury_brands).astype(int)

        # 3. Age features
        if 'model_year' in df.columns:
            df['vehicle_age'] = self.config.features.current_year - df['model_year']

        # 4. Accident score
        df['accident_score'] = df['accident'].apply(self.accident_to_score)

        return df