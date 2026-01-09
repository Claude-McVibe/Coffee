"""
S-PATH (Surgical Personalized Anticipation of Transfusion Hazard) Model
Basiert auf dem publizierten S-PATH Algorithmus zur Vorhersage des Transfusionsrisikos.

Referenz: Lou SS et al., Anesthesiology 2022
"""

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
import xgboost as xgb
import joblib
from pathlib import Path
from typing import Optional, Dict, List, Tuple
import json


# S-PATH Feature-Definitionen basierend auf der Publikation
SPATH_FEATURES = {
    # Demografie
    'age': {'type': 'numeric', 'description': 'Alter (Jahre)', 'min': 0, 'max': 120},
    'sex': {'type': 'categorical', 'description': 'Geschlecht', 'values': ['M', 'F', 'male', 'female', 'männlich', 'weiblich', 'm', 'f', 'w']},
    'weight': {'type': 'numeric', 'description': 'Gewicht (kg)', 'min': 20, 'max': 300},
    'height': {'type': 'numeric', 'description': 'Größe (cm)', 'min': 100, 'max': 250},
    'bmi': {'type': 'numeric', 'description': 'BMI (kg/m²)', 'min': 10, 'max': 80},

    # Komorbiditäten
    'hypertension': {'type': 'binary', 'description': 'Hypertonie'},
    'diabetes': {'type': 'binary', 'description': 'Diabetes mellitus'},
    'chf': {'type': 'binary', 'description': 'Herzinsuffizienz (CHF)'},
    'copd': {'type': 'binary', 'description': 'COPD'},
    'smoking': {'type': 'binary', 'description': 'Raucher'},
    'dialysis': {'type': 'binary', 'description': 'Dialysepflichtig'},
    'bleeding_disorder': {'type': 'binary', 'description': 'Blutgerinnungsstörung'},
    'steroid_use': {'type': 'binary', 'description': 'Steroidtherapie'},
    'ascites': {'type': 'binary', 'description': 'Aszites'},

    # Laborwerte
    'hematocrit': {'type': 'numeric', 'description': 'Hämatokrit (%)', 'min': 10, 'max': 70},
    'hemoglobin': {'type': 'numeric', 'description': 'Hämoglobin (g/dL)', 'min': 3, 'max': 25},
    'platelet_count': {'type': 'numeric', 'description': 'Thrombozyten (×10³/µL)', 'min': 10, 'max': 1000},
    'inr': {'type': 'numeric', 'description': 'INR', 'min': 0.5, 'max': 10},
    'ptt': {'type': 'numeric', 'description': 'PTT (Sekunden)', 'min': 15, 'max': 150},
    'creatinine': {'type': 'numeric', 'description': 'Kreatinin (mg/dL)', 'min': 0.1, 'max': 20},
    'sodium': {'type': 'numeric', 'description': 'Natrium (mEq/L)', 'min': 100, 'max': 180},
    'albumin': {'type': 'numeric', 'description': 'Albumin (g/dL)', 'min': 1, 'max': 6},
    'bilirubin': {'type': 'numeric', 'description': 'Bilirubin (mg/dL)', 'min': 0, 'max': 30},

    # OP-Charakteristika
    'procedure_type': {'type': 'categorical', 'description': 'OP-Typ'},
    'elective': {'type': 'binary', 'description': 'Elektiver Eingriff'},
    'asa_class': {'type': 'numeric', 'description': 'ASA-Klasse', 'min': 1, 'max': 5},
    'procedure_transfusion_rate': {'type': 'numeric', 'description': 'Historische Transfusionsrate (%)', 'min': 0, 'max': 100},
}

# Minimale Features für Vorhersage
REQUIRED_FEATURES = ['age', 'sex', 'hematocrit']


class SPathModel:
    """S-PATH Modell für Transfusionsrisiko-Vorhersage."""

    def __init__(self):
        self.model: Optional[xgb.XGBClassifier] = None
        self.scaler: Optional[StandardScaler] = None
        self.imputer: Optional[SimpleImputer] = None
        self.feature_names: List[str] = []
        self.is_trained: bool = False
        self.model_path = Path("models")
        self.training_stats: Dict = {}

    def _standardize_column_names(self, df: pd.DataFrame) -> pd.DataFrame:
        """Standardisiere Spaltennamen (lowercase, underscore)."""
        df = df.copy()
        column_mapping = {}

        for col in df.columns:
            # Normalisiere zu lowercase mit underscore
            new_col = col.lower().strip()
            new_col = new_col.replace(' ', '_').replace('-', '_')
            new_col = new_col.replace('ä', 'ae').replace('ö', 'oe').replace('ü', 'ue')
            new_col = new_col.replace('ß', 'ss')

            # Bekannte Aliase
            aliases = {
                'alter': 'age',
                'geschlecht': 'sex',
                'gewicht': 'weight',
                'groesse': 'height',
                'größe': 'height',
                'haematokrit': 'hematocrit',
                'haemoglobin': 'hemoglobin',
                'thrombozyten': 'platelet_count',
                'blutplaettchen': 'platelet_count',
                'kreatinin': 'creatinine',
                'natrium': 'sodium',
                'bluthochdruck': 'hypertension',
                'herzinsuffizienz': 'chf',
                'raucher': 'smoking',
                'rauchen': 'smoking',
                'elektiv': 'elective',
                'asa': 'asa_class',
                'transfusion': 'transfusion',
                'transfused': 'transfusion',
                'transfundiert': 'transfusion',
            }

            if new_col in aliases:
                new_col = aliases[new_col]

            column_mapping[col] = new_col

        df.rename(columns=column_mapping, inplace=True)
        return df

    def _encode_sex(self, series: pd.Series) -> pd.Series:
        """Encodiere Geschlecht zu numerisch (0=F, 1=M)."""
        mapping = {
            'm': 1, 'male': 1, 'männlich': 1, 'maennlich': 1,
            'f': 0, 'w': 0, 'female': 0, 'weiblich': 0
        }
        return series.str.lower().map(mapping).fillna(0.5)

    def _encode_binary(self, series: pd.Series) -> pd.Series:
        """Encodiere binäre Variablen."""
        if series.dtype == 'bool':
            return series.astype(int)

        true_values = ['yes', 'ja', '1', 'true', 'y', 'j', 'wahr', 1, True]
        false_values = ['no', 'nein', '0', 'false', 'n', 'falsch', 0, False]

        def encode(val):
            if pd.isna(val):
                return np.nan
            val_lower = str(val).lower().strip()
            if val_lower in [str(v).lower() for v in true_values]:
                return 1
            elif val_lower in [str(v).lower() for v in false_values]:
                return 0
            return np.nan

        return series.apply(encode)

    def _prepare_features(self, df: pd.DataFrame, fit_preprocessors: bool = False) -> np.ndarray:
        """Bereite Features für das Modell vor."""
        df = self._standardize_column_names(df)

        # Verfügbare Features identifizieren
        available_features = []
        processed_data = {}

        for feature, config in SPATH_FEATURES.items():
            if feature in df.columns:
                available_features.append(feature)

                if config['type'] == 'numeric':
                    processed_data[feature] = pd.to_numeric(df[feature], errors='coerce')
                elif config['type'] == 'binary':
                    processed_data[feature] = self._encode_binary(df[feature])
                elif config['type'] == 'categorical':
                    if feature == 'sex':
                        processed_data[feature] = self._encode_sex(df[feature])
                    else:
                        # One-hot encoding für andere kategorische
                        processed_data[feature] = pd.to_numeric(
                            pd.factorize(df[feature])[0], errors='coerce'
                        )

        if not available_features:
            raise ValueError("Keine bekannten S-PATH Features in den Daten gefunden.")

        # BMI berechnen falls nicht vorhanden
        if 'bmi' not in available_features and 'weight' in available_features and 'height' in available_features:
            height_m = processed_data['height'] / 100
            processed_data['bmi'] = processed_data['weight'] / (height_m ** 2)
            available_features.append('bmi')

        # DataFrame erstellen
        X = pd.DataFrame(processed_data)

        if fit_preprocessors:
            self.feature_names = list(X.columns)
            self.imputer = SimpleImputer(strategy='median')
            self.scaler = StandardScaler()

            X_imputed = self.imputer.fit_transform(X)
            X_scaled = self.scaler.fit_transform(X_imputed)
        else:
            # Stelle sicher dass alle trainierten Features vorhanden sind
            for feature in self.feature_names:
                if feature not in X.columns:
                    X[feature] = np.nan

            X = X[self.feature_names]
            X_imputed = self.imputer.transform(X)
            X_scaled = self.scaler.transform(X_imputed)

        return X_scaled

    def train(self, df: pd.DataFrame, target_column: str = 'transfusion') -> Dict:
        """
        Trainiere das S-PATH Modell mit lokalen Daten.

        Args:
            df: DataFrame mit Patientendaten
            target_column: Name der Zielvariable (Transfusion ja/nein)

        Returns:
            Dictionary mit Trainingsstatistiken
        """
        df = self._standardize_column_names(df)

        if target_column not in df.columns:
            raise ValueError(f"Zielvariable '{target_column}' nicht in den Daten gefunden.")

        # Zielvariable extrahieren
        y = self._encode_binary(df[target_column]).values

        # Zeilen mit fehlender Zielvariable entfernen
        valid_mask = ~np.isnan(y)
        df_valid = df[valid_mask].copy()
        y = y[valid_mask].astype(int)

        # Features vorbereiten
        X = self._prepare_features(df_valid, fit_preprocessors=True)

        # XGBoost Modell trainieren
        self.model = xgb.XGBClassifier(
            n_estimators=100,
            max_depth=6,
            learning_rate=0.1,
            subsample=0.8,
            colsample_bytree=0.8,
            random_state=42,
            use_label_encoder=False,
            eval_metric='logloss'
        )

        self.model.fit(X, y)
        self.is_trained = True

        # Statistiken berechnen
        y_pred_proba = self.model.predict_proba(X)[:, 1]
        y_pred = (y_pred_proba >= 0.5).astype(int)

        from sklearn.metrics import accuracy_score, roc_auc_score, precision_score, recall_score

        self.training_stats = {
            'n_samples': len(y),
            'n_positive': int(sum(y)),
            'n_negative': int(len(y) - sum(y)),
            'transfusion_rate': float(sum(y) / len(y) * 100),
            'features_used': self.feature_names,
            'n_features': len(self.feature_names),
            'accuracy': float(accuracy_score(y, y_pred)),
            'auc_roc': float(roc_auc_score(y, y_pred_proba)) if len(np.unique(y)) > 1 else None,
            'precision': float(precision_score(y, y_pred, zero_division=0)),
            'recall': float(recall_score(y, y_pred, zero_division=0)),
        }

        return self.training_stats

    def predict(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Vorhersage des Transfusionsrisikos für neue Daten.

        Args:
            df: DataFrame mit Patientendaten

        Returns:
            DataFrame mit Vorhersagen und Risikokategorien
        """
        if not self.is_trained:
            raise RuntimeError("Modell muss zuerst trainiert werden.")

        X = self._prepare_features(df, fit_preprocessors=False)

        # Vorhersage
        probabilities = self.model.predict_proba(X)[:, 1]

        # Risikokategorien
        def categorize_risk(prob):
            if prob < 0.05:
                return 'Sehr niedrig'
            elif prob < 0.15:
                return 'Niedrig'
            elif prob < 0.30:
                return 'Moderat'
            elif prob < 0.50:
                return 'Erhöht'
            else:
                return 'Hoch'

        results = pd.DataFrame({
            'patient_index': range(len(df)),
            'transfusion_probability': probabilities,
            'transfusion_probability_percent': probabilities * 100,
            'risk_category': [categorize_risk(p) for p in probabilities],
            'recommend_type_screen': probabilities >= 0.10  # T&S empfohlen ab 10%
        })

        return results

    def predict_single(self, patient_data: Dict) -> Dict:
        """
        Vorhersage für einen einzelnen Patienten.

        Args:
            patient_data: Dictionary mit Patientendaten

        Returns:
            Dictionary mit Vorhersage
        """
        df = pd.DataFrame([patient_data])
        result = self.predict(df)

        return {
            'probability': float(result['transfusion_probability'].iloc[0]),
            'probability_percent': float(result['transfusion_probability_percent'].iloc[0]),
            'risk_category': result['risk_category'].iloc[0],
            'recommend_type_screen': bool(result['recommend_type_screen'].iloc[0])
        }

    def get_feature_importance(self) -> Dict[str, float]:
        """Gibt Feature-Wichtigkeiten zurück."""
        if not self.is_trained:
            return {}

        importance = self.model.feature_importances_
        return dict(zip(self.feature_names, importance.tolist()))

    def save(self, path: Optional[str] = None):
        """Speichere das trainierte Modell."""
        if not self.is_trained:
            raise RuntimeError("Kein trainiertes Modell zum Speichern.")

        save_path = Path(path) if path else self.model_path
        save_path.mkdir(parents=True, exist_ok=True)

        # Modell speichern
        joblib.dump(self.model, save_path / 'spath_model.joblib')
        joblib.dump(self.scaler, save_path / 'scaler.joblib')
        joblib.dump(self.imputer, save_path / 'imputer.joblib')

        # Metadaten speichern
        metadata = {
            'feature_names': self.feature_names,
            'training_stats': self.training_stats
        }
        with open(save_path / 'metadata.json', 'w') as f:
            json.dump(metadata, f, indent=2)

        return str(save_path)

    def load(self, path: Optional[str] = None):
        """Lade ein gespeichertes Modell."""
        load_path = Path(path) if path else self.model_path

        if not (load_path / 'spath_model.joblib').exists():
            raise FileNotFoundError(f"Kein Modell gefunden in {load_path}")

        self.model = joblib.load(load_path / 'spath_model.joblib')
        self.scaler = joblib.load(load_path / 'scaler.joblib')
        self.imputer = joblib.load(load_path / 'imputer.joblib')

        with open(load_path / 'metadata.json', 'r') as f:
            metadata = json.load(f)

        self.feature_names = metadata['feature_names']
        self.training_stats = metadata.get('training_stats', {})
        self.is_trained = True

        return self


def get_feature_definitions() -> Dict:
    """Gibt die Feature-Definitionen für die API zurück."""
    return SPATH_FEATURES
