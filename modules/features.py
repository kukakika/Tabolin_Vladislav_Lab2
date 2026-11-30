"""Подготовка признаков, доступных в момент создания объявления."""

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

RAW_NUMERIC = [
    "year_built", "floors_total", "floor", "total_area", "living_area",
    "kitchen_area", "ceiling_height", "balcony", "metro_distance_m",
    "distance_to_center_km",
]
CATEGORICAL = [
    "district", "house_type", "elevator", "renovation", "furniture",
    "appliances", "parking", "pets_allowed", "seller_type",
]
NUMERIC = [
    *RAW_NUMERIC, "room_count", "floor_share", "is_first_floor", "is_top_floor",
    "metro_distance_sentinel",
]
AREA_SHIFT_MIN = 300
METRO_SENTINEL = 99999
DISTRICT_ALIASES = {
    "ж/д": "железнодорожный",
    "зареченский": "заречный",
    "кировскии": "кировский",
    "ленинскийй": "ленинский",
    "перво-майский": "первомайский",
    "центр.": "центральный",
    "пром.": "промышленный",
}


def normalize_district(series):
    return (series.str.strip().str.casefold()
            .str.replace(r"\s+(?:р-н|район|мкр\.)$", "", regex=True)
            .str.replace(r"^c", "с", regex=True)
            .replace(DISTRICT_ALIASES))


class RentFeatures(TransformerMixin, BaseEstimator):
    """Приводит сырой ввод к признакам по фиксированным правилам."""

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        features = X[RAW_NUMERIC].apply(pd.to_numeric, errors="coerce")
        features = features.replace([np.inf, -np.inf], np.nan)
        for column in ("floors_total", "floor", "total_area", "living_area", "kitchen_area"):
            features[column] = features[column].where(features[column] > 0)

        total = features["total_area"]
        components = features["living_area"].fillna(0) + features["kitchen_area"].fillna(0)
        shifted = total >= AREA_SHIFT_MIN
        plausible = components.gt(0) & total.div(10).ge(components - 1)
        features.loc[shifted & plausible, "total_area"] = total.div(10)
        features.loc[shifted & ~plausible, "total_area"] = np.nan
        inconsistent = components > features["total_area"] + 1
        features.loc[inconsistent, ["living_area", "kitchen_area"]] = np.nan

        invalid_floor = features["floor"].gt(features["floors_total"])
        features["floor"] = features["floor"].mask(invalid_floor)
        floor = features["floor"]
        features["floor_share"] = floor / features["floors_total"]
        features["is_first_floor"] = floor.eq(1).where(floor.notna()).astype(float)
        known_floor = floor.notna() & features["floors_total"].notna()
        features["is_top_floor"] = floor.eq(features["floors_total"]).where(known_floor).astype(float)

        metro = features["metro_distance_m"]
        features["metro_distance_sentinel"] = metro.eq(METRO_SENTINEL).astype(float)
        features["metro_distance_m"] = metro.where(metro.ge(0) & metro.ne(METRO_SENTINEL))
        features["room_count"] = pd.to_numeric(
            X["rooms"].str.strip().str.casefold().replace({"студия": "0"})
            .str.extract(r"^(\d+)(?:\s*-\s*комн\.?)?$", expand=False),
            errors="coerce",
        )
        for column in CATEGORICAL:
            cleaned = normalize_district(X[column]) if column == "district" else X[column].str.strip().str.casefold()
            features[column] = cleaned.replace("", np.nan)
        return features


def build_preprocessor():
    numeric = Pipeline([
        ("fill", SimpleImputer(strategy="median", keep_empty_features=True)),
        ("scale", StandardScaler()),
    ])
    categorical = Pipeline([
        ("fill", SimpleImputer(strategy="constant", fill_value="(пропуск)")),
        ("encode", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])
    return Pipeline([
        ("features", RentFeatures()),
        ("columns", ColumnTransformer([
            ("numeric", numeric, NUMERIC),
            ("category", categorical, CATEGORICAL),
        ])),
    ])
