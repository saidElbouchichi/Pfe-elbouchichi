#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
main_oncf_system.py
Système ONCF complet intégré - Point d'entrée principal
Combine le traitement refactorisé avec la visualisation
"""

import argparse
import logging
from pathlib import Path
from datetime import datetime, timedelta
import numpy as np
import pandas as pd
from typing import Dict, Any, List, Optional

# ====================================
# IMPORTS DES MODULES
# ====================================

# Importer le système refactorisé (depuis oncf_refactored_system.py)
from oncf_refactored_system import (
    SystemConfig,
    MonitoringService,
    MesureCapteur,
    EtatEssieu,
    SeverityLevel
)

# Importer le module de visualisation amélioré (depuis oncf_enhanced_visualization.py)
from oncf_enhanced_visualization import (
    EnhancedVisualizationEngine as VisualizationEngine,
    calculate_extended_kpis
)


# ====================================
# CONFIGURATION LOGGING
# ====================================

def setup_logging(log_level: str = "INFO", log_file: Optional[Path] = None):
    """Configure le système de logging"""

    log_format = '%(asctime)s - %(name)s - %(levelname)s - %(message)s'

    handlers = [logging.StreamHandler()]
    if log_file:
        handlers.append(logging.FileHandler(log_file))

    logging.basicConfig(
        level=getattr(logging, log_level.upper()),
        format=log_format,
        handlers=handlers
    )

    return logging.getLogger("ONCF_MAIN")


# ====================================
# SIMULATEUR DE DONNÉES
# ====================================

class DataSimulator:
    """Simulateur de données pour tests et démonstrations"""

    def __init__(self, config: SystemConfig):
        self.config = config
        self.logger = logging.getLogger(self.__class__.__name__)

    def generate_realistic_data(
            self,
            n_trains: int = 2,
            n_voitures: int = 3,
            n_essieux_per_voiture: int = 4,
            duration_hours: int = 2,
            interval_minutes: int = 5
    ) -> pd.DataFrame:
        """Génère des données réalistes de capteurs"""

        data = []
        n_points = int(duration_hours * 60 / interval_minutes)

        # Définir quelques scénarios d'essieux problématiques
        problem_scenarios = {
            ('ONCF-2025-001', 5): 'degradation',  # Dégradation progressive
            ('ONCF-2025-001', 8): 'critique',  # État critique constant
            ('ONCF-2025-002', 3): 'intermittent',  # Problème intermittent
        }

        for t in range(n_points):
            timestamp = datetime.now() - timedelta(minutes=(n_points - t - 1) * interval_minutes)

            for train_num in range(1, n_trains + 1):
                train_id = f'ONCF-2025-{train_num:03d}'
                vitesse = np.random.uniform(70, 110)
                temp_ambiante = 20 + np.random.normal(0, 3)

                for voiture in range(1, n_voitures + 1):
                    for essieu_local in range(1, n_essieux_per_voiture + 1):
                        essieu_global = (voiture - 1) * n_essieux_per_voiture + essieu_local

                        # Déterminer le scénario pour cet essieu
                        scenario_key = (train_id, essieu_global)
                        scenario = problem_scenarios.get(scenario_key, 'normal')

                        # Générer température selon le scénario
                        if scenario == 'normal':
                            temp = 45 + vitesse * 0.1 + np.random.normal(0, 3)
                        elif scenario == 'degradation':
                            # Augmentation progressive
                            temp = 50 + (t * 2) + np.random.normal(0, 2)
                        elif scenario == 'critique':
                            # Température élevée constante
                            temp = 95 + np.random.normal(0, 5)
                        elif scenario == 'intermittent':
                            # Pics aléatoires
                            if t % 5 == 0:
                                temp = 85 + np.random.normal(0, 5)
                            else:
                                temp = 55 + np.random.normal(0, 3)
                        else:
                            temp = 50 + np.random.normal(0, 5)

                        # Ajout influence température ambiante
                        temp += temp_ambiante * 0.1

                        data.append({
                            'timestamp': timestamp,
                            'train_id': train_id,
                            'voiture': voiture,
                            'essieu': essieu_global,
                            'temp_essieu': np.clip(temp, 15, 130),
                            'temp_ambiante': temp_ambiante,
                            'vitesse_kmh': vitesse,
                            'comptage_rsr180': np.random.randint(1000, 10000),
                            'etat_frein': 'SERRE' if temp > 80 else 'NORMAL'
                        })

        df = pd.DataFrame(data)
        self.logger.info(f"Généré {len(df)} mesures pour {n_trains} trains")
        return df


# ====================================
# ORCHESTRATEUR PRINCIPAL
# ====================================

class ONCFSystemOrchestrator:
    """Orchestrateur principal du système ONCF complet"""

    def __init__(self, config: SystemConfig):
        self.config = config
        self.logger = logging.getLogger(self.__class__.__name__)

        # Initialisation des composants
        self.monitoring_service = MonitoringService(config)
        self.visualization_engine = VisualizationEngine(config.logs_path / "reports")
        self.data_simulator = DataSimulator(config)

        # Statistiques globales
        self.global_stats = {
            'start_time': datetime.now(),
            'total_measurements': 0,
            'total_alerts': 0,
            'critical_events': 0
        }

    def initialize_system(self):
        """Initialise le système complet"""
        self.logger.info("=" * 60)
        self.logger.info("INITIALISATION DU SYSTÈME ONCF")
        self.logger.info("=" * 60)

        # 1. Vérifier/créer les répertoires
        self.config.models_path.mkdir(exist_ok=True)
        self.config.logs_path.mkdir(exist_ok=True)

        # 2. Charger ou entraîner les modèles
        if not self._load_or_train_models():
            self.logger.warning("Modèles non disponibles - mode dégradé activé")

        # 3. Afficher la configuration
        self.logger.info(f"Configuration:")
        self.logger.info(f"  - Seuil OK: {self.config.seuil_ok}°C")
        self.logger.info(f"  - Seuil Surveillance: {self.config.seuil_surveillance}°C")
        self.logger.info(f"  - Seuil Critique: {self.config.seuil_critique}°C")
        self.logger.info(f"  - Chemin modèles: {self.config.models_path}")

        return True

    def _load_or_train_models(self) -> bool:
        """Charge les modèles existants ou en entraîne de nouveaux"""
        # Essayer de charger les modèles existants
        if self.monitoring_service.model_manager.load_models():
            self.logger.info("Modèles chargés avec succès")
            return True

        # Sinon, entraîner de nouveaux modèles
        self.logger.info("Entraînement de nouveaux modèles...")
        success = self.monitoring_service.train_models()

        if success:
            self.logger.info("Modèles entraînés et sauvegardés")
        else:
            self.logger.error("Échec de l'entraînement des modèles")

        return success

    def process_batch_with_visualization(
            self,
            measurements_df: pd.DataFrame,
            generate_report: bool = True
    ) -> Dict[str, Any]:
        """
        Traite un batch de mesures et génère les visualisations

        Args:
            measurements_df: DataFrame des mesures à traiter
            generate_report: Si True, génère les rapports visuels

        Returns:
            Dict contenant les résultats et chemins des rapports
        """

        self.logger.info(f"Traitement de {len(measurements_df)} mesures...")

        # Convertir timestamps pandas en datetime Python si nécessaire
        if 'timestamp' in measurements_df.columns:
            measurements_df['timestamp'] = pd.to_datetime(measurements_df['timestamp'])

        # 1. Traitement des mesures
        measurements_list = []
        for _, row in measurements_df.iterrows():
            # Convertir timestamp en datetime Python standard
            timestamp_val = row['timestamp']
            if hasattr(timestamp_val, 'to_pydatetime'):
                timestamp_val = timestamp_val.to_pydatetime()

            measurements_list.append({
                'timestamp': timestamp_val,
                'train_id': str(row['train_id']),
                'voiture': int(row['voiture']),
                'essieu': int(row['essieu']),
                'temp_essieu': float(row['temp_essieu']),
                'temp_ambiante': float(row['temp_ambiante']),
                'vitesse_kmh': float(row['vitesse_kmh']),
                'comptage_rsr180': int(row.get('comptage_rsr180', 0)) if pd.notna(row.get('comptage_rsr180')) else None,
                'etat_frein': row.get('etat_frein')
            })

        batch_results = self.monitoring_service.process_batch(measurements_list)

        # 2. Analyse des résultats
        analysis_results = []
        alerts = batch_results.get('alerts', [])

        # Retraiter pour obtenir les analyses détaillées
        for _, row in measurements_df.iterrows():
            measurement = MesureCapteur(
                timestamp=row['timestamp'],
                train_id=row['train_id'],
                voiture=int(row['voiture']),
                essieu=int(row['essieu']),
                temp_essieu=float(row['temp_essieu']),
                temp_ambiante=float(row['temp_ambiante']),
                vitesse_kmh=float(row['vitesse_kmh']),
                comptage_rsr180=int(row.get('comptage_rsr180', 0)) if pd.notna(row.get('comptage_rsr180')) else None
            )

            analysis = self.monitoring_service.analysis_engine.analyze_measurement(measurement)

            analysis_results.append({
                'timestamp': measurement.timestamp,
                'train_id': measurement.train_id,
                'essieu': measurement.essieu,
                'voiture': measurement.voiture,
                'temp_actuelle': measurement.temp_essieu,
                'etat_seuil': analysis['etat_seuil'],
                'etat_ml': analysis['etat_ml'],
                'confidence': analysis['confidence'],
                'rul_hours': analysis['rul_hours'],
                'action': analysis['action']
            })

        analysis_df = pd.DataFrame(analysis_results)

        # 3. Calcul des KPIs
        kpis = calculate_extended_kpis(measurements_df, analysis_df, alerts)

        # 4. Mise à jour des statistiques globales
        self.global_stats['total_measurements'] += len(measurements_df)
        self.global_stats['total_alerts'] += len(alerts)
        self.global_stats['critical_events'] += kpis.get('essieux_critiques', 0)

        # 5. Génération des visualisations si demandé
        visualization_results = None
        if generate_report:
            self.logger.info("Génération des visualisations...")
            visualization_results = self.visualization_engine.create_executive_dashboard(
                measurements=measurements_df,
                alerts=alerts,
                analysis_results=analysis_df,
                kpi_metrics=kpis
            )
            self.logger.info(f"Rapports sauvegardés dans: {self.visualization_engine.output_dir}")

        # 6. Affichage du résumé
        self._display_summary(kpis, alerts)

        return {
            'batch_results': batch_results,
            'analysis_df': analysis_df,
            'kpis': kpis,
            'visualization': visualization_results,
            'global_stats': self.global_stats
        }

    def _display_summary(self, kpis: Dict[str, Any], alerts: List[Dict]):
        """Affiche un résumé des résultats"""
        print("\n" + "=" * 60)
        print("RÉSUMÉ DE L'ANALYSE")
        print("=" * 60)

        # États des essieux
        print(f"\n📊 États des essieux:")
        print(f"   • Total: {kpis.get('total_essieux', 0)}")
        print(f"   • OK: {kpis.get('essieux_ok', 0)} ({kpis.get('pct_ok', 0):.1f}%)")
        print(f"   • Surveillance: {kpis.get('essieux_surveillance', 0)} ({kpis.get('pct_surveillance', 0):.1f}%)")
        print(f"   • Critiques: {kpis.get('essieux_critiques', 0)} ({kpis.get('pct_critique', 0):.1f}%)")

        # Températures
        print(f"\n🌡️ Températures:")
        print(f"   • Moyenne: {kpis.get('temp_moyenne', 0):.1f}°C")
        print(f"   • Maximum: {kpis.get('temp_max', 0):.1f}°C")
        print(f"   • Écart-type: {kpis.get('temp_std', 0):.1f}°C")

        # Alertes
        if alerts:
            print(f"\n⚠️ Alertes générées: {len(alerts)}")
            alert_types = {}
            for alert in alerts:
                alert_type = alert.get('type_alerte', 'UNKNOWN')
                alert_types[alert_type] = alert_types.get(alert_type, 0) + 1

            for alert_type, count in alert_types.items():
                print(f"   • {alert_type}: {count}")
        else:
            print(f"\n✅ Aucune alerte générée")

        # RUL
        print(f"\n⏱️ RUL moyen: {kpis.get('rul_moyen', 0):.1f} heures")

        print("=" * 60)

    def run_simulation_mode(
            self,
            duration_hours: int = 2,
            interval_minutes: int = 5,
            n_trains: int = 2
    ):
        """
        Execute le système en mode simulation

        Args:
            duration_hours: Durée de la simulation en heures
            interval_minutes: Intervalle entre les mesures en minutes
            n_trains: Nombre de trains à simuler
        """

        self.logger.info("Démarrage du mode simulation")

        # Générer les données simulées
        simulated_data = self.data_simulator.generate_realistic_data(
            n_trains=n_trains,
            duration_hours=duration_hours,
            interval_minutes=interval_minutes
        )

        # Traiter et visualiser
        results = self.process_batch_with_visualization(
            simulated_data,
            generate_report=True
        )

        return results

    def run_realtime_mode(self, data_source):
        """
        Execute le système en mode temps réel
        À implémenter selon votre source de données réelle
        """
        raise NotImplementedError("Mode temps réel à implémenter selon votre infrastructure")


# ====================================
# FONCTION PRINCIPALE
# ====================================

def main():
    """Point d'entrée principal du système ONCF"""

    # Parser les arguments
    parser = argparse.ArgumentParser(description="Système ONCF de Monitoring des Freins Serrés")
    parser.add_argument('--mode', choices=['simulation', 'batch', 'realtime'],
                        default='simulation', help='Mode d\'exécution')
    parser.add_argument('--duration', type=int, default=2,
                        help='Durée de la simulation en heures')
    parser.add_argument('--trains', type=int, default=2,
                        help='Nombre de trains à simuler')
    parser.add_argument('--log-level', default='INFO',
                        choices=['DEBUG', 'INFO', 'WARNING', 'ERROR'])
    parser.add_argument('--no-visualization', action='store_true',
                        help='Désactiver la génération des rapports visuels')
    parser.add_argument('--data-file', type=str,
                        help='Fichier CSV de données pour mode batch')

    args = parser.parse_args()

    # Configuration du logging
    logger = setup_logging(args.log_level)

    # Configuration du système
    config = SystemConfig(
        seuil_ok=60,
        seuil_surveillance=80,
        seuil_critique=100,
        models_path=Path("models"),
        logs_path=Path("logs")
    )

    # Création de l'orchestrateur
    orchestrator = ONCFSystemOrchestrator(config)

    # Initialisation
    if not orchestrator.initialize_system():
        logger.error("Échec de l'initialisation du système")
        return 1

    # Exécution selon le mode
    try:
        if args.mode == 'simulation':
            logger.info(f"Mode SIMULATION - {args.duration}h, {args.trains} trains")
            results = orchestrator.run_simulation_mode(
                duration_hours=args.duration,
                n_trains=args.trains
            )

        elif args.mode == 'batch':
            if not args.data_file:
                logger.error("Mode batch nécessite --data-file")
                return 1

            logger.info(f"Mode BATCH - Fichier: {args.data_file}")
            data = pd.read_csv(args.data_file)
            results = orchestrator.process_batch_with_visualization(
                data,
                generate_report=not args.no_visualization
            )

        elif args.mode == 'realtime':
            logger.info("Mode TEMPS RÉEL")
            logger.warning("Mode temps réel non implémenté - utilisation du mode simulation")
            results = orchestrator.run_simulation_mode()

        # Affichage des statistiques finales
        logger.info("\n" + "=" * 60)
        logger.info("STATISTIQUES GLOBALES")
        logger.info("=" * 60)
        logger.info(f"Durée d'exécution: {datetime.now() - orchestrator.global_stats['start_time']}")
        logger.info(f"Mesures traitées: {orchestrator.global_stats['total_measurements']}")
        logger.info(f"Alertes générées: {orchestrator.global_stats['total_alerts']}")
        logger.info(f"Événements critiques: {orchestrator.global_stats['critical_events']}")

        return 0

    except Exception as e:
        logger.exception(f"Erreur lors de l'exécution: {e}")
        return 1


if __name__ == "__main__":
    exit(main())