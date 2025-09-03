#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
ONCF Monitoring System - Refactored Architecture
Version: 2.0
Architecture modulaire avec responsabilité unique et validation robuste
"""

from __future__ import annotations

import abc
import logging
from dataclasses import dataclass, field, asdict
from datetime import datetime, timedelta
from enum import Enum
from pathlib import Path
from typing import List, Dict, Tuple, Optional, Any, Protocol, TypeVar, Generic
import json
import hashlib

import numpy as np
import pandas as pd
from pydantic import BaseModel, Field, validator, ValidationError
import joblib


# ========================
# Configuration & Domain Models
# ========================

class EtatEssieu(str, Enum):
    """États possibles d'un essieu"""
    OK = "OK"
    SURVEILLANCE = "SURVEILLANCE"
    CRITIQUE = "CRITIQUE"


class SeverityLevel(str, Enum):
    """Niveaux de sévérité pour les alertes"""
    INFO = "INFO"
    WARNING = "WARNING"
    CRITICAL = "CRITICAL"
    EMERGENCY = "EMERGENCY"


# Validation Models using Pydantic
class MesureCapteur(BaseModel):
    """Modèle validé pour une mesure de capteur"""
    timestamp: datetime
    train_id: str = Field(..., min_length=1, max_length=50)
    voiture: int = Field(..., ge=1, le=20)
    essieu: int = Field(..., ge=1, le=100)
    temp_essieu: float = Field(..., ge=-50, le=200)
    temp_ambiante: float = Field(..., ge=-50, le=60)
    vitesse_kmh: float = Field(..., ge=0, le=350)
    comptage_rsr180: Optional[int] = Field(None, ge=0)
    etat_frein: Optional[str] = None

    @validator('temp_essieu')
    def validate_temperature_coherence(cls, v, values):
        """Vérifie la cohérence de la température"""
        if 'temp_ambiante' in values and v < values['temp_ambiante'] - 10:
            raise ValueError(f"Température essieu ({v}°C) incohérente avec température ambiante")
        return v

    class Config:
        json_encoders = {
            datetime: lambda v: v.isoformat()
        }


class Alerte(BaseModel):
    """Modèle validé pour une alerte"""
    id: Optional[str] = None
    timestamp: datetime
    train_id: str
    essieu: int
    type_alerte: str
    niveau: SeverityLevel
    temperature: float
    delta_temp: Optional[float] = None
    action_requise: str
    acquittee: bool = False
    metadata: Dict[str, Any] = Field(default_factory=dict)

    def __init__(self, **data):
        super().__init__(**data)
        if not self.id:
            self.id = self._generate_id()

    def _generate_id(self) -> str:
        """Génère un ID unique pour l'alerte"""
        content = f"{self.timestamp}{self.train_id}{self.essieu}{self.type_alerte}"
        return hashlib.md5(content.encode()).hexdigest()[:12]


@dataclass
class SystemConfig:
    """Configuration centralisée du système"""
    # Seuils
    seuil_ok: float = 60.0
    seuil_surveillance: float = 80.0
    seuil_critique: float = 100.0
    delta_temp_anormal: float = 15.0

    # Paramètres temporels
    delta_temps_minutes: int = 5
    window_size: int = 20
    prediction_horizon: int = 5

    # Chemins
    db_path: Path = Path("oncf_monitoring.db")
    models_path: Path = Path("models")
    logs_path: Path = Path("logs")

    # Paramètres ML
    max_samples: int = 1000
    min_samples_training: int = 50
    anomaly_contamination: float = 0.05
    model_version: str = "2.0"

    # Features
    feature_names: List[str] = field(default_factory=lambda: [
        'temp_actuelle', 'temp_moyenne', 'temp_max', 'temp_std',
        'tendance', 'delta_max', 'delta_moyen', 'ratio_ambiante'
    ])

    def __post_init__(self):
        """Crée les répertoires nécessaires"""
        self.models_path.mkdir(exist_ok=True)
        self.logs_path.mkdir(exist_ok=True)


# ========================
# Repository Pattern for Data Access
# ========================

class IDataRepository(Protocol):
    """Interface pour l'accès aux données"""

    def save_measurement(self, measurement: MesureCapteur) -> None:
        """Sauvegarde une mesure"""
        ...

    def save_measurements_batch(self, measurements: List[MesureCapteur]) -> None:
        """Sauvegarde plusieurs mesures en batch"""
        ...

    def get_recent_measurements(
            self, train_id: str, essieu: int, minutes: int = 30
    ) -> pd.DataFrame:
        """Récupère les mesures récentes"""
        ...

    def save_alert(self, alert: Alerte) -> None:
        """Sauvegarde une alerte"""
        ...

    def get_active_alerts(self, train_id: Optional[str] = None) -> List[Alerte]:
        """Récupère les alertes actives"""
        ...


class SQLiteRepository(IDataRepository):
    """Implémentation SQLite du repository"""

    def __init__(self, config: SystemConfig):
        self.config = config
        self.logger = logging.getLogger(self.__class__.__name__)
        self._init_database()

    def _init_database(self):
        """Initialise la base de données avec les tables nécessaires"""
        import sqlite3

        with sqlite3.connect(self.config.db_path) as conn:
            conn.execute("""
                CREATE TABLE IF NOT EXISTS measurements (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    timestamp DATETIME NOT NULL,
                    train_id TEXT NOT NULL,
                    voiture INTEGER NOT NULL,
                    essieu INTEGER NOT NULL,
                    temp_essieu REAL NOT NULL,
                    temp_ambiante REAL NOT NULL,
                    vitesse_kmh REAL NOT NULL,
                    comptage_rsr180 INTEGER,
                    etat_frein TEXT,
                    created_at DATETIME DEFAULT CURRENT_TIMESTAMP
                )
            """)

            conn.execute("""
                CREATE TABLE IF NOT EXISTS alerts (
                    id TEXT PRIMARY KEY,
                    timestamp DATETIME NOT NULL,
                    train_id TEXT NOT NULL,
                    essieu INTEGER NOT NULL,
                    type_alerte TEXT NOT NULL,
                    niveau TEXT NOT NULL,
                    temperature REAL NOT NULL,
                    delta_temp REAL,
                    action_requise TEXT,
                    acquittee INTEGER DEFAULT 0,
                    metadata TEXT,
                    created_at DATETIME DEFAULT CURRENT_TIMESTAMP
                )
            """)

            # Indices pour optimisation
            conn.execute("CREATE INDEX IF NOT EXISTS idx_measurements_train ON measurements(train_id, timestamp)")
            conn.execute("CREATE INDEX IF NOT EXISTS idx_alerts_active ON alerts(acquittee, train_id)")

            conn.commit()

    def save_measurement(self, measurement: MesureCapteur) -> None:
        """Sauvegarde une mesure avec validation"""
        import sqlite3

        try:
            with sqlite3.connect(self.config.db_path) as conn:
                conn.execute("""
                    INSERT INTO measurements 
                    (timestamp, train_id, voiture, essieu, temp_essieu, 
                     temp_ambiante, vitesse_kmh, comptage_rsr180, etat_frein)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """, (
                    measurement.timestamp, measurement.train_id,
                    measurement.voiture, measurement.essieu,
                    measurement.temp_essieu, measurement.temp_ambiante,
                    measurement.vitesse_kmh, measurement.comptage_rsr180,
                    measurement.etat_frein
                ))
                conn.commit()
        except Exception as e:
            self.logger.error(f"Erreur sauvegarde mesure: {e}")
            raise

    def save_measurements_batch(self, measurements: List[MesureCapteur]) -> None:
        """Sauvegarde en batch avec transaction"""
        import sqlite3

        if not measurements:
            return

        try:
            with sqlite3.connect(self.config.db_path) as conn:
                conn.executemany("""
                    INSERT INTO measurements 
                    (timestamp, train_id, voiture, essieu, temp_essieu, 
                     temp_ambiante, vitesse_kmh, comptage_rsr180, etat_frein)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """, [
                    (m.timestamp.isoformat() if hasattr(m.timestamp, 'isoformat') else str(m.timestamp),
                     m.train_id, m.voiture, m.essieu,
                     m.temp_essieu, m.temp_ambiante, m.vitesse_kmh,
                     m.comptage_rsr180, m.etat_frein)
                    for m in measurements
                ])
                conn.commit()
                self.logger.info(f"Batch de {len(measurements)} mesures sauvegardé")
        except Exception as e:
            self.logger.error(f"Erreur batch save: {e}")
            raise

    def get_recent_measurements(
            self, train_id: str, essieu: int, minutes: int = 30
    ) -> pd.DataFrame:
        """Récupère les mesures récentes avec cache"""
        import sqlite3

        with sqlite3.connect(self.config.db_path) as conn:
            query = """
                SELECT * FROM measurements
                WHERE train_id = ? AND essieu = ?
                AND datetime(timestamp) > datetime('now', ? || ' minutes')
                ORDER BY timestamp DESC
                LIMIT ?
            """
            df = pd.read_sql_query(
                query, conn,
                params=(train_id, essieu, f'-{minutes}', self.config.max_samples)
            )
        return df

    def save_alert(self, alert: Alerte) -> None:
        """Sauvegarde une alerte"""
        import sqlite3

        try:
            with sqlite3.connect(self.config.db_path) as conn:
                conn.execute("""
                    INSERT OR REPLACE INTO alerts 
                    (id, timestamp, train_id, essieu, type_alerte, niveau,
                     temperature, delta_temp, action_requise, acquittee, metadata)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """, (
                    alert.id, alert.timestamp, alert.train_id, alert.essieu,
                    alert.type_alerte, alert.niveau.value, alert.temperature,
                    alert.delta_temp, alert.action_requise, alert.acquittee,
                    json.dumps(alert.metadata)
                ))
                conn.commit()
        except Exception as e:
            self.logger.error(f"Erreur sauvegarde alerte: {e}")
            raise

    def get_active_alerts(self, train_id: Optional[str] = None) -> List[Alerte]:
        """Récupère les alertes actives"""
        import sqlite3

        with sqlite3.connect(self.config.db_path) as conn:
            if train_id:
                query = "SELECT * FROM alerts WHERE acquittee = 0 AND train_id = ?"
                cursor = conn.execute(query, (train_id,))
            else:
                query = "SELECT * FROM alerts WHERE acquittee = 0"
                cursor = conn.execute(query)

            alerts = []
            for row in cursor.fetchall():
                alert_data = dict(zip([col[0] for col in cursor.description], row))
                if alert_data.get('metadata'):
                    alert_data['metadata'] = json.loads(alert_data['metadata'])
                alerts.append(Alerte(**alert_data))

            return alerts


# ========================
# Feature Engineering Service
# ========================

class FeatureEngineer:
    """Service d'extraction et de transformation des features"""

    def __init__(self, config: SystemConfig):
        self.config = config
        self.logger = logging.getLogger(self.__class__.__name__)

    def extract_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Extrait les features depuis un DataFrame de mesures"""
        if df.empty:
            return pd.DataFrame(columns=self.config.feature_names)

        features = {}

        # Features de base
        features['temp_actuelle'] = df['temp_essieu'].iloc[-1]
        features['temp_moyenne'] = df['temp_essieu'].mean()
        features['temp_max'] = df['temp_essieu'].max()
        features['temp_std'] = df['temp_essieu'].std() if len(df) > 1 else 0.0

        # Tendance
        if len(df) > 1:
            x = np.arange(len(df))
            y = df['temp_essieu'].values
            try:
                slope = np.polyfit(x, y, 1)[0]
                features['tendance'] = slope
            except:
                features['tendance'] = 0.0
        else:
            features['tendance'] = 0.0

        # Delta température
        if 'delta_temp' not in df.columns:
            df['delta_temp'] = df['temp_essieu'].diff().fillna(0)

        features['delta_max'] = df['delta_temp'].abs().max()
        features['delta_moyen'] = df['delta_temp'].mean()

        # Ratio avec température ambiante
        temp_ambiante = df['temp_ambiante'].iloc[-1] if 'temp_ambiante' in df.columns else 25.0
        features['ratio_ambiante'] = features['temp_actuelle'] / max(temp_ambiante, 1.0)

        return pd.DataFrame([features])

    def validate_features(self, features: pd.DataFrame) -> bool:
        """Valide les features extraites"""
        required_features = set(self.config.feature_names)
        actual_features = set(features.columns)

        if not required_features.issubset(actual_features):
            missing = required_features - actual_features
            self.logger.warning(f"Features manquantes: {missing}")
            return False

        # Vérifier les valeurs aberrantes
        if features['temp_actuelle'].iloc[0] < -50 or features['temp_actuelle'].iloc[0] > 200:
            self.logger.warning("Température actuelle hors limites")
            return False

        return True


# ========================
# Model Management & Drift Detection
# ========================

class ModelDriftDetector:
    """Détecteur de dérive des modèles"""

    def __init__(self, threshold: float = 0.15):
        self.threshold = threshold
        self.baseline_stats: Optional[Dict[str, Any]] = None
        self.logger = logging.getLogger(self.__class__.__name__)

    def set_baseline(self, X: np.ndarray, y: np.ndarray):
        """Établit les statistiques de référence"""
        self.baseline_stats = {
            'X_mean': X.mean(axis=0),
            'X_std': X.std(axis=0),
            'y_distribution': pd.Series(y).value_counts(normalize=True).to_dict()
        }

    def detect_drift(self, X_new: np.ndarray, y_new: Optional[np.ndarray] = None) -> Dict[str, Any]:
        """Détecte la dérive des données"""
        if self.baseline_stats is None:
            return {'drift_detected': False, 'message': 'No baseline set'}

        drift_report = {
            'drift_detected': False,
            'feature_drift': [],
            'label_drift': None
        }

        # Dérive des features (KS test simplifié)
        X_mean_new = X_new.mean(axis=0)
        X_std_new = X_new.std(axis=0)

        mean_drift = np.abs(X_mean_new - self.baseline_stats['X_mean']) / (self.baseline_stats['X_std'] + 1e-6)

        for i, drift_val in enumerate(mean_drift):
            if drift_val > self.threshold:
                drift_report['feature_drift'].append({
                    'feature_index': i,
                    'drift_score': float(drift_val)
                })
                drift_report['drift_detected'] = True

        # Dérive des labels
        if y_new is not None:
            y_dist_new = pd.Series(y_new).value_counts(normalize=True).to_dict()
            label_drift = sum(
                abs(y_dist_new.get(k, 0) - v)
                for k, v in self.baseline_stats['y_distribution'].items()
            )
            drift_report['label_drift'] = float(label_drift)

            if label_drift > self.threshold:
                drift_report['drift_detected'] = True

        return drift_report


class ModelManager:
    """Gestionnaire des modèles ML avec versioning"""

    def __init__(self, config: SystemConfig):
        self.config = config
        self.logger = logging.getLogger(self.__class__.__name__)
        self.models: Dict[str, Any] = {}
        self.drift_detector = ModelDriftDetector()
        self.model_metadata: Dict[str, Any] = {}

    def train_model(self, X: np.ndarray, y: np.ndarray, model_type: str = "rf"):
        """Entraîne un modèle avec validation"""
        from sklearn.ensemble import RandomForestClassifier
        from sklearn.model_selection import cross_val_score
        from sklearn.preprocessing import StandardScaler, LabelEncoder

        # Validation des données
        if X.shape[0] < self.config.min_samples_training:
            raise ValueError(f"Pas assez de données: {X.shape[0]} < {self.config.min_samples_training}")

        # Préparation
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)

        label_encoder = LabelEncoder()
        y_encoded = label_encoder.fit_transform(y)

        # Entraînement avec validation croisée
        model = RandomForestClassifier(
            n_estimators=100,
            max_depth=10,
            random_state=42,
            n_jobs=-1
        )

        scores = cross_val_score(model, X_scaled, y_encoded, cv=5)
        self.logger.info(f"Cross-validation scores: {scores.mean():.3f} (+/- {scores.std():.3f})")

        model.fit(X_scaled, y_encoded)

        # Sauvegarde
        self.models[model_type] = {
            'model': model,
            'scaler': scaler,
            'label_encoder': label_encoder,
            'version': self.config.model_version,
            'trained_at': datetime.now(),
            'performance': {
                'cv_mean': float(scores.mean()),
                'cv_std': float(scores.std())
            }
        }

        # Configuration du détecteur de dérive
        self.drift_detector.set_baseline(X, y)

        return model

    def predict(self, X: np.ndarray, model_type: str = "rf") -> Tuple[np.ndarray, np.ndarray]:
        """Prédit avec gestion des erreurs"""
        if model_type not in self.models:
            raise ValueError(f"Modèle {model_type} non disponible")

        model_dict = self.models[model_type]

        # Vérification de la dérive
        drift_report = self.drift_detector.detect_drift(X)
        if drift_report['drift_detected']:
            self.logger.warning(f"Dérive détectée: {drift_report}")

        # Prédiction
        X_scaled = model_dict['scaler'].transform(X)
        predictions = model_dict['model'].predict(X_scaled)
        probabilities = model_dict['model'].predict_proba(X_scaled)

        # Décodage
        labels = model_dict['label_encoder'].inverse_transform(predictions)

        return labels, probabilities

    def save_models(self, path: Optional[Path] = None):
        """Sauvegarde tous les modèles avec métadonnées"""
        save_path = path or self.config.models_path
        save_path.mkdir(exist_ok=True)

        for name, model_dict in self.models.items():
            model_path = save_path / f"{name}_model.joblib"
            joblib.dump(model_dict, model_path)
            self.logger.info(f"Modèle {name} sauvegardé dans {model_path}")

        # Métadonnées
        metadata_path = save_path / "metadata.json"
        with open(metadata_path, 'w') as f:
            json.dump({
                'version': self.config.model_version,
                'models': list(self.models.keys()),
                'saved_at': datetime.now().isoformat()
            }, f, indent=2)

    def load_models(self, path: Optional[Path] = None):
        """Charge les modèles avec vérification de version"""
        load_path = path or self.config.models_path

        if not load_path.exists():
            self.logger.warning(f"Chemin {load_path} introuvable")
            return False

        # Vérification métadonnées
        metadata_path = load_path / "metadata.json"
        if metadata_path.exists():
            with open(metadata_path, 'r') as f:
                metadata = json.load(f)
                if metadata.get('version') != self.config.model_version:
                    self.logger.warning(
                        f"Version incompatible: {metadata.get('version')} != {self.config.model_version}")

        # Chargement des modèles
        for model_file in load_path.glob("*_model.joblib"):
            name = model_file.stem.replace("_model", "")
            try:
                self.models[name] = joblib.load(model_file)
                self.logger.info(f"Modèle {name} chargé")
            except Exception as e:
                self.logger.error(f"Erreur chargement {name}: {e}")

        return len(self.models) > 0


# ========================
# Analysis Engine
# ========================

class AnalysisEngine:
    """Moteur d'analyse principal"""

    def __init__(
            self,
            config: SystemConfig,
            repository: IDataRepository,
            model_manager: ModelManager,
            feature_engineer: FeatureEngineer
    ):
        self.config = config
        self.repository = repository
        self.model_manager = model_manager
        self.feature_engineer = feature_engineer
        self.logger = logging.getLogger(self.__class__.__name__)

    def analyze_measurement(self, measurement: MesureCapteur) -> Dict[str, Any]:
        """Analyse une mesure unique"""
        # Détermination état par seuils
        etat_seuil = self._determine_state_by_threshold(measurement.temp_essieu)

        # Récupération historique
        df_history = self.repository.get_recent_measurements(
            measurement.train_id,
            measurement.essieu,
            minutes=30
        )

        # Extraction features
        if not df_history.empty:
            features = self.feature_engineer.extract_features(df_history)

            # Prédiction ML si disponible
            if self.model_manager.models:
                try:
                    labels, probs = self.model_manager.predict(features.values)
                    etat_ml = labels[0]
                    confidence = float(probs.max())
                except Exception as e:
                    self.logger.warning(f"Erreur prédiction ML: {e}")
                    etat_ml = etat_seuil
                    confidence = 0.5
            else:
                etat_ml = etat_seuil
                confidence = 0.8
        else:
            etat_ml = etat_seuil
            confidence = 0.9

        # Calcul RUL simplifié
        rul = self._calculate_rul(measurement.temp_essieu, etat_seuil)

        # Détermination action
        action = self._determine_action(etat_seuil, etat_ml)

        return {
            'measurement': measurement,
            'etat_seuil': etat_seuil,
            'etat_ml': etat_ml,
            'confidence': confidence,
            'rul_hours': rul,
            'action': action,
            'timestamp': measurement.timestamp
        }

    def _determine_state_by_threshold(self, temperature: float) -> str:
        """Détermine l'état selon les seuils"""
        if temperature < self.config.seuil_ok:
            return EtatEssieu.OK
        elif temperature < self.config.seuil_surveillance:
            return EtatEssieu.SURVEILLANCE
        else:
            return EtatEssieu.CRITIQUE

    def _calculate_rul(self, temperature: float, state: str) -> float:
        """Calcule le Remaining Useful Life"""
        if state == EtatEssieu.OK:
            return 1000.0
        elif state == EtatEssieu.SURVEILLANCE:
            return max(10.0, (self.config.seuil_critique - temperature) * 2.0)
        else:
            return 0.0

    def _determine_action(self, etat_seuil: str, etat_ml: str) -> str:
        """Détermine l'action à entreprendre"""
        if etat_seuil == EtatEssieu.CRITIQUE or etat_ml == EtatEssieu.CRITIQUE:
            return "ARRÊT IMMÉDIAT - Frein serré détecté"
        elif etat_seuil == EtatEssieu.SURVEILLANCE or etat_ml == EtatEssieu.SURVEILLANCE:
            return "MAINTENANCE PRÉDICTIVE - Planifier intervention"
        else:
            return "RAS - Continuer surveillance"

    def generate_alert_if_needed(self, analysis: Dict[str, Any]) -> Optional[Alerte]:
        """Génère une alerte si nécessaire"""
        measurement = analysis['measurement']

        if analysis['etat_seuil'] == EtatEssieu.OK and analysis['etat_ml'] == EtatEssieu.OK:
            return None

        # Détermination du niveau
        if analysis['etat_seuil'] == EtatEssieu.CRITIQUE or analysis['etat_ml'] == EtatEssieu.CRITIQUE:
            niveau = SeverityLevel.CRITICAL
            type_alerte = "FREIN_SERRE"
        elif analysis['etat_seuil'] == EtatEssieu.SURVEILLANCE:
            niveau = SeverityLevel.WARNING
            type_alerte = "SURVEILLANCE"
        else:
            niveau = SeverityLevel.INFO
            type_alerte = "ANOMALIE"

        alert = Alerte(
            timestamp=measurement.timestamp,
            train_id=measurement.train_id,
            essieu=measurement.essieu,
            type_alerte=type_alerte,
            niveau=niveau,
            temperature=measurement.temp_essieu,
            action_requise=analysis['action'],
            metadata={
                'confidence': analysis['confidence'],
                'rul_hours': analysis['rul_hours'],
                'etat_ml': analysis['etat_ml'],
                'etat_seuil': analysis['etat_seuil']
            }
        )

        return alert


# ========================
# Monitoring Service (Main Orchestrator)
# ========================

class MonitoringService:
    """Service principal d'orchestration du monitoring"""

    def __init__(self, config: Optional[SystemConfig] = None):
        self.config = config or SystemConfig()
        self.repository = SQLiteRepository(self.config)
        self.feature_engineer = FeatureEngineer(self.config)
        self.model_manager = ModelManager(self.config)
        self.analysis_engine = AnalysisEngine(
            self.config,
            self.repository,
            self.model_manager,
            self.feature_engineer
        )
        self.logger = logging.getLogger(self.__class__.__name__)

        # Statistiques
        self.stats = {
            'measurements_processed': 0,
            'alerts_generated': 0,
            'errors': 0
        }

    def process_measurement(self, measurement: MesureCapteur) -> Dict[str, Any]:
        """Traite une mesure unique"""
        try:
            # Validation
            if not isinstance(measurement, MesureCapteur):
                measurement = MesureCapteur(**measurement)

            # Sauvegarde
            self.repository.save_measurement(measurement)

            # Analyse
            analysis = self.analysis_engine.analyze_measurement(measurement)

            # Génération alerte si nécessaire
            alert = self.analysis_engine.generate_alert_if_needed(analysis)
            if alert:
                self.repository.save_alert(alert)
                self.stats['alerts_generated'] += 1
                self.logger.warning(f"Alerte générée: {alert.type_alerte} pour essieu {alert.essieu}")

            self.stats['measurements_processed'] += 1

            return {
                'status': 'success',
                'analysis': analysis,
                'alert': alert.dict() if alert else None
            }

        except ValidationError as e:
            self.logger.error(f"Erreur validation: {e}")
            self.stats['errors'] += 1
            return {'status': 'error', 'message': str(e)}
        except Exception as e:
            self.logger.error(f"Erreur traitement: {e}")
            self.stats['errors'] += 1
            return {'status': 'error', 'message': str(e)}

    def process_batch(self, measurements: List[Dict[str, Any]]) -> Dict[str, Any]:
        """Traite un batch de mesures"""
        results = []
        alerts = []

        # Validation et conversion
        valid_measurements = []
        for m_data in measurements:
            try:
                measurement = MesureCapteur(**m_data)
                valid_measurements.append(measurement)
            except ValidationError as e:
                self.logger.warning(f"Mesure invalide ignorée: {e}")
                self.stats['errors'] += 1

        # Sauvegarde batch
        if valid_measurements:
            self.repository.save_measurements_batch(valid_measurements)

        # Analyse
        for measurement in valid_measurements:
            result = self.process_measurement(measurement)
            results.append(result)
            if result.get('alert'):
                alerts.append(result['alert'])

        return {
            'processed': len(valid_measurements),
            'alerts': alerts,
            'errors': len(measurements) - len(valid_measurements),
            'stats': self.stats
        }

    def train_models(self, training_data: Optional[pd.DataFrame] = None):
        """Entraîne ou réentraîne les modèles"""
        if training_data is None:
            # Générer des données synthétiques pour test
            training_data = self._generate_synthetic_training_data()

        # Extraction features
        X_list = []
        y_list = []

        for _, group in training_data.groupby('essieu'):
            if len(group) < 5:
                continue

            features = self.feature_engineer.extract_features(group)
            if self.feature_engineer.validate_features(features):
                X_list.append(features.values[0])

                # Détermination du label basé sur la température max
                temp_max = group['temp_essieu'].max()
                if temp_max < self.config.seuil_ok:
                    label = EtatEssieu.OK
                elif temp_max < self.config.seuil_surveillance:
                    label = EtatEssieu.SURVEILLANCE
                else:
                    label = EtatEssieu.CRITIQUE
                y_list.append(label)

        if len(X_list) < self.config.min_samples_training:
            self.logger.warning("Pas assez de données pour l'entraînement")
            return False

        X = np.array(X_list)
        y = np.array(y_list)

        # Entraînement
        self.model_manager.train_model(X, y)

        # Sauvegarde
        self.model_manager.save_models()

        return True

    def _generate_synthetic_training_data(self, n_samples: int = 1000) -> pd.DataFrame:
        """Génère des données d'entraînement synthétiques"""
        data = []
        np.random.seed(42)

        # Générer plus de données avec variation temporelle
        n_essieux = 20
        n_timesteps = max(10, n_samples // n_essieux)

        for t in range(n_timesteps):
            timestamp = datetime.now() - timedelta(minutes=t * 5)

            for essieu_id in range(1, n_essieux + 1):
                # Scénarios variés par essieu
                scenario = np.random.choice(['normal', 'degradation', 'critique'], p=[0.6, 0.3, 0.1])

                if scenario == 'normal':
                    temp = np.random.normal(50, 5)
                elif scenario == 'degradation':
                    temp = 60 + (t * 0.5) + np.random.normal(0, 5)
                else:
                    temp = np.random.normal(90, 10)

                data.append({
                    'timestamp': timestamp,
                    'train_id': f'TRAIN-{(essieu_id % 3) + 1:03d}',
                    'voiture': ((essieu_id - 1) // 4) + 1,
                    'essieu': essieu_id,
                    'temp_essieu': np.clip(temp, 20, 150),
                    'temp_ambiante': np.random.normal(25, 3),
                    'vitesse_kmh': np.random.uniform(60, 120),
                    'comptage_rsr180': np.random.randint(1000, 10000),
                    'etat_frein': scenario.upper()
                })

        return pd.DataFrame(data)

    def get_system_status(self) -> Dict[str, Any]:
        """Retourne le statut complet du système"""
        return {
            'config': {
                'seuils': {
                    'ok': self.config.seuil_ok,
                    'surveillance': self.config.seuil_surveillance,
                    'critique': self.config.seuil_critique
                },
                'model_version': self.config.model_version
            },
            'stats': self.stats,
            'models': {
                'loaded': len(self.model_manager.models),
                'types': list(self.model_manager.models.keys())
            },
            'active_alerts': len(self.repository.get_active_alerts())
        }


# ========================
# Test Suite
# ========================

import unittest
from unittest.mock import Mock, MagicMock, patch


class TestMesureCapteur(unittest.TestCase):
    """Tests pour le modèle MesureCapteur"""

    def test_valid_measurement(self):
        """Test création mesure valide"""
        measurement = MesureCapteur(
            timestamp=datetime.now(),
            train_id="TEST-001",
            voiture=1,
            essieu=1,
            temp_essieu=65.0,
            temp_ambiante=25.0,
            vitesse_kmh=80.0
        )
        self.assertEqual(measurement.train_id, "TEST-001")
        self.assertEqual(measurement.temp_essieu, 65.0)

    def test_invalid_temperature(self):
        """Test validation température"""
        with self.assertRaises(ValidationError):
            MesureCapteur(
                timestamp=datetime.now(),
                train_id="TEST-001",
                voiture=1,
                essieu=1,
                temp_essieu=250.0,  # Trop élevé
                temp_ambiante=25.0,
                vitesse_kmh=80.0
            )

    def test_temperature_coherence(self):
        """Test cohérence température essieu/ambiante"""
        with self.assertRaises(ValidationError):
            MesureCapteur(
                timestamp=datetime.now(),
                train_id="TEST-001",
                voiture=1,
                essieu=1,
                temp_essieu=10.0,  # Trop bas par rapport à ambiante
                temp_ambiante=30.0,
                vitesse_kmh=80.0
            )


class TestFeatureEngineer(unittest.TestCase):
    """Tests pour l'extraction de features"""

    def setUp(self):
        self.config = SystemConfig()
        self.engineer = FeatureEngineer(self.config)

    def test_extract_features_empty_df(self):
        """Test extraction sur DataFrame vide"""
        df = pd.DataFrame()
        features = self.engineer.extract_features(df)
        self.assertTrue(features.empty)
        self.assertEqual(list(features.columns), self.config.feature_names)

    def test_extract_features_valid_data(self):
        """Test extraction sur données valides"""
        df = pd.DataFrame({
            'temp_essieu': [50, 52, 54, 56, 58],
            'temp_ambiante': [25, 25, 26, 26, 27],
            'timestamp': pd.date_range(start='2024-01-01', periods=5, freq='min')
        })

        features = self.engineer.extract_features(df)

        self.assertFalse(features.empty)
        self.assertAlmostEqual(features['temp_actuelle'].iloc[0], 58.0)
        self.assertAlmostEqual(features['temp_moyenne'].iloc[0], 54.0)
        self.assertGreater(features['tendance'].iloc[0], 0)  # Tendance positive

    def test_validate_features(self):
        """Test validation des features"""
        valid_features = pd.DataFrame({
            col: [0.0] for col in self.config.feature_names
        })
        valid_features['temp_actuelle'] = 60.0

        self.assertTrue(self.engineer.validate_features(valid_features))

        # Test avec température invalide
        invalid_features = valid_features.copy()
        invalid_features['temp_actuelle'] = -100.0

        self.assertFalse(self.engineer.validate_features(invalid_features))


class TestModelDriftDetector(unittest.TestCase):
    """Tests pour la détection de dérive"""

    def setUp(self):
        self.detector = ModelDriftDetector(threshold=0.15)

    def test_set_baseline(self):
        """Test établissement de la baseline"""
        X = np.random.randn(100, 5)
        y = np.random.choice(['OK', 'SURVEILLANCE'], 100)

        self.detector.set_baseline(X, y)

        self.assertIsNotNone(self.detector.baseline_stats)
        self.assertIn('X_mean', self.detector.baseline_stats)
        self.assertIn('y_distribution', self.detector.baseline_stats)

    def test_detect_no_drift(self):
        """Test détection sans dérive"""
        X_base = np.random.randn(100, 5)
        y_base = np.random.choice(['OK', 'SURVEILLANCE'], 100)

        self.detector.set_baseline(X_base, y_base)

        # Données similaires
        X_new = np.random.randn(50, 5)
        y_new = np.random.choice(['OK', 'SURVEILLANCE'], 50)

        report = self.detector.detect_drift(X_new, y_new)

        self.assertFalse(report['drift_detected'])

    def test_detect_drift(self):
        """Test détection avec dérive"""
        X_base = np.random.randn(100, 5)
        y_base = ['OK'] * 100

        self.detector.set_baseline(X_base, y_base)

        # Données avec dérive
        X_new = np.random.randn(50, 5) + 3  # Décalage important
        y_new = ['CRITIQUE'] * 50  # Distribution complètement différente

        report = self.detector.detect_drift(X_new, y_new)

        self.assertTrue(report['drift_detected'])
        self.assertGreater(len(report['feature_drift']), 0)


class TestAnalysisEngine(unittest.TestCase):
    """Tests pour le moteur d'analyse"""

    def setUp(self):
        self.config = SystemConfig()
        self.repository = Mock(spec=IDataRepository)
        self.model_manager = Mock(spec=ModelManager)
        self.feature_engineer = Mock(spec=FeatureEngineer)

        self.engine = AnalysisEngine(
            self.config,
            self.repository,
            self.model_manager,
            self.feature_engineer
        )

    def test_determine_state_by_threshold(self):
        """Test détermination état par seuils"""
        self.assertEqual(
            self.engine._determine_state_by_threshold(50.0),
            EtatEssieu.OK
        )
        self.assertEqual(
            self.engine._determine_state_by_threshold(75.0),
            EtatEssieu.SURVEILLANCE
        )
        self.assertEqual(
            self.engine._determine_state_by_threshold(105.0),
            EtatEssieu.CRITIQUE
        )

    def test_calculate_rul(self):
        """Test calcul RUL"""
        rul_ok = self.engine._calculate_rul(50.0, EtatEssieu.OK)
        self.assertEqual(rul_ok, 1000.0)

        rul_surveillance = self.engine._calculate_rul(85.0, EtatEssieu.SURVEILLANCE)
        self.assertGreater(rul_surveillance, 0)
        self.assertLess(rul_surveillance, 1000)

        rul_critique = self.engine._calculate_rul(110.0, EtatEssieu.CRITIQUE)
        self.assertEqual(rul_critique, 0.0)

    def test_generate_alert_if_needed(self):
        """Test génération d'alerte"""
        measurement = MesureCapteur(
            timestamp=datetime.now(),
            train_id="TEST-001",
            voiture=1,
            essieu=1,
            temp_essieu=95.0,
            temp_ambiante=25.0,
            vitesse_kmh=80.0
        )

        analysis = {
            'measurement': measurement,
            'etat_seuil': EtatEssieu.SURVEILLANCE,
            'etat_ml': EtatEssieu.CRITIQUE,
            'confidence': 0.85,
            'rul_hours': 5.0,
            'action': "ARRÊT IMMÉDIAT"
        }

        alert = self.engine.generate_alert_if_needed(analysis)

        self.assertIsNotNone(alert)
        self.assertEqual(alert.niveau, SeverityLevel.CRITICAL)
        self.assertEqual(alert.type_alerte, "FREIN_SERRE")


class TestMonitoringService(unittest.TestCase):
    """Tests pour le service de monitoring"""

    def setUp(self):
        self.config = SystemConfig()
        self.service = MonitoringService(self.config)

    @patch.object(SQLiteRepository, 'save_measurement')
    def test_process_valid_measurement(self, mock_save):
        """Test traitement mesure valide"""
        measurement = MesureCapteur(
            timestamp=datetime.now(),
            train_id="TEST-001",
            voiture=1,
            essieu=1,
            temp_essieu=55.0,
            temp_ambiante=25.0,
            vitesse_kmh=80.0
        )

        result = self.service.process_measurement(measurement)

        self.assertEqual(result['status'], 'success')
        self.assertIn('analysis', result)
        mock_save.assert_called_once()

    def test_process_invalid_measurement(self):
        """Test traitement mesure invalide"""
        invalid_data = {
            'timestamp': datetime.now(),
            'train_id': "TEST-001",
            'voiture': 1,
            'essieu': 1,
            'temp_essieu': 300.0,  # Invalide
            'temp_ambiante': 25.0,
            'vitesse_kmh': 80.0
        }

        result = self.service.process_measurement(invalid_data)

        self.assertEqual(result['status'], 'error')
        self.assertIn('message', result)

    def test_train_models_synthetic(self):
        """Test entraînement avec données synthétiques"""
        success = self.service.train_models()

        # Avec données synthétiques, devrait réussir
        self.assertTrue(success)
        self.assertGreater(len(self.service.model_manager.models), 0)

    def test_get_system_status(self):
        """Test récupération statut système"""
        status = self.service.get_system_status()

        self.assertIn('config', status)
        self.assertIn('stats', status)
        self.assertIn('models', status)
        self.assertIn('active_alerts', status)


# ========================
# Example Usage
# ========================

def example_usage():
    """Exemple d'utilisation du système refactorisé"""

    # Configuration
    config = SystemConfig(
        seuil_ok=60,
        seuil_surveillance=80,
        seuil_critique=100,
        models_path=Path("models_v2")
    )

    # Initialisation du service
    service = MonitoringService(config)

    # Entraînement des modèles
    print("Entraînement des modèles...")
    service.train_models()

    # Simulation de mesures
    measurements = [
        {
            'timestamp': datetime.now(),
            'train_id': 'ONCF-2025-001',
            'voiture': 1,
            'essieu': i,
            'temp_essieu': np.random.normal(55 + i * 2, 5),
            'temp_ambiante': 25.0,
            'vitesse_kmh': 85.0,
            'comptage_rsr180': np.random.randint(1000, 5000)
        }
        for i in range(1, 13)
    ]

    # Traitement batch
    print("\nTraitement des mesures...")
    results = service.process_batch(measurements)

    print(f"Mesures traitées: {results['processed']}")
    print(f"Alertes générées: {len(results['alerts'])}")

    # Statut système
    status = service.get_system_status()
    print(f"\nStatut système: {json.dumps(status, indent=2, default=str)}")

    # Tests unitaires
    print("\nExécution des tests...")
    unittest.main(argv=[''], exit=False, verbosity=2)


if __name__ == "__main__":
    # Configure logging
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    )

    example_usage()