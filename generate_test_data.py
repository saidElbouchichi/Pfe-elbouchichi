#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
generate_test_data.py
Script pour générer des données de test CSV pour le système ONCF
"""

import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from pathlib import Path


def generate_realistic_test_data(
        filename: str = "mes_donnees.csv",
        n_trains: int = 3,
        n_voitures: int = 4,
        n_essieux_per_voiture: int = 4,
        duration_hours: int = 4,
        interval_minutes: int = 10
):
    """
    Génère un fichier CSV de données de test réalistes

    Args:
        filename: Nom du fichier CSV à créer
        n_trains: Nombre de trains
        n_voitures: Nombre de voitures par train
        n_essieux_per_voiture: Nombre d'essieux par voiture
        duration_hours: Durée de simulation en heures
        interval_minutes: Intervalle entre les mesures en minutes
    """

    data = []
    np.random.seed(42)  # Pour la reproductibilité

    # Calculer le nombre de points temporels
    n_points = int(duration_hours * 60 / interval_minutes)

    # Définir quelques scénarios problématiques
    problem_scenarios = {
        ('ONCF-2025-001', 3): 'degradation',  # Dégradation progressive
        ('ONCF-2025-001', 7): 'critique',  # État critique
        ('ONCF-2025-002', 5): 'intermittent',  # Problème intermittent
        ('ONCF-2025-003', 2): 'normale_haute',  # Température normale mais élevée
    }

    print(f"Génération de {n_points} points temporels sur {duration_hours}h...")

    for t in range(n_points):
        # Timestamp avec progression temporelle
        timestamp = datetime.now() - timedelta(minutes=(n_points - t - 1) * interval_minutes)

        for train_num in range(1, n_trains + 1):
            train_id = f'ONCF-2025-{train_num:03d}'

            # Vitesse variable selon l'heure
            base_speed = 80 + 20 * np.sin(t * 0.1)  # Variation sinusoïdale
            vitesse = max(50, base_speed + np.random.normal(0, 10))

            # Température ambiante avec variation journalière
            temp_ambiante = 22 + 5 * np.sin(t * 0.05) + np.random.normal(0, 2)

            for voiture in range(1, n_voitures + 1):
                for essieu_local in range(1, n_essieux_per_voiture + 1):
                    essieu_global = (voiture - 1) * n_essieux_per_voiture + essieu_local

                    # Déterminer le scénario pour cet essieu
                    scenario_key = (train_id, essieu_global)
                    scenario = problem_scenarios.get(scenario_key, 'normal')

                    # Génération de température selon le scénario
                    if scenario == 'normal':
                        # Température normale avec légère influence de la vitesse
                        temp_base = 45 + vitesse * 0.15
                        temp = temp_base + np.random.normal(0, 4)

                    elif scenario == 'degradation':
                        # Augmentation progressive avec le temps
                        temp_base = 50 + (t * 1.5)  # +1.5°C par point temporel
                        temp = temp_base + np.random.normal(0, 3)

                    elif scenario == 'critique':
                        # Température élevée constante avec variations
                        temp = 95 + np.random.normal(0, 8)

                    elif scenario == 'intermittent':
                        # Pics de température occasionnels
                        if t % 8 == 0:  # Pic toutes les 8 mesures
                            temp = 85 + np.random.normal(0, 5)
                        else:
                            temp = 55 + np.random.normal(0, 4)

                    elif scenario == 'normale_haute':
                        # Température dans la plage normale mais proche du seuil
                        temp = 58 + np.random.normal(0, 3)

                    else:
                        temp = 50 + np.random.normal(0, 5)

                    # Ajout de l'influence de la température ambiante
                    temp += temp_ambiante * 0.1

                    # S'assurer que la température reste dans une plage réaliste
                    temp = np.clip(temp, 15, 130)

                    # Générer comptage RSR180 (simulé)
                    comptage = np.random.randint(500, 8000)

                    # État du frein basé sur la température
                    if temp > 85:
                        etat_frein = 'SERRE'
                    elif temp > 70:
                        etat_frein = 'CHAUD'
                    else:
                        etat_frein = 'NORMAL'

                    # Ajouter les données
                    data.append({
                        'timestamp': timestamp,
                        'train_id': train_id,
                        'voiture': voiture,
                        'essieu': essieu_global,
                        'temp_essieu': round(temp, 2),
                        'temp_ambiante': round(temp_ambiante, 2),
                        'vitesse_kmh': round(vitesse, 1),
                        'comptage_rsr180': comptage,
                        'etat_frein': etat_frein
                    })

    # Créer le DataFrame
    df = pd.DataFrame(data)

    # Trier par timestamp pour avoir une progression temporelle cohérente
    df = df.sort_values(['timestamp', 'train_id', 'voiture', 'essieu'])

    # Sauvegarder le fichier CSV
    df.to_csv(filename, index=False, date_format='%Y-%m-%d %H:%M:%S')

    # Afficher les statistiques
    print(f"\n=== DONNÉES GÉNÉRÉES ===")
    print(f"Fichier créé: {filename}")
    print(f"Nombre total d'enregistrements: {len(df)}")
    print(f"Période: {df['timestamp'].min()} à {df['timestamp'].max()}")
    print(f"Trains: {df['train_id'].nunique()}")
    print(f"Essieux uniques: {df['essieu'].nunique()}")

    # Statistiques des températures
    print(f"\n=== STATISTIQUES TEMPÉRATURES ===")
    print(f"Température moyenne: {df['temp_essieu'].mean():.1f}°C")
    print(f"Température min: {df['temp_essieu'].min():.1f}°C")
    print(f"Température max: {df['temp_essieu'].max():.1f}°C")
    print(f"Écart-type: {df['temp_essieu'].std():.1f}°C")

    # Répartition par seuils
    ok_count = len(df[df['temp_essieu'] < 60])
    surveillance_count = len(df[(df['temp_essieu'] >= 60) & (df['temp_essieu'] < 80)])
    critique_count = len(df[df['temp_essieu'] >= 80])

    print(f"\n=== RÉPARTITION PAR SEUILS ===")
    print(f"OK (< 60°C): {ok_count} ({ok_count / len(df) * 100:.1f}%)")
    print(f"Surveillance (60-80°C): {surveillance_count} ({surveillance_count / len(df) * 100:.1f}%)")
    print(f"Critique (> 80°C): {critique_count} ({critique_count / len(df) * 100:.1f}%)")

    print(f"\n=== APERÇU DES DONNÉES ===")
    print(df.head(10).to_string(index=False))

    return df


def generate_multiple_test_files():
    """Génère plusieurs fichiers de test avec différents scénarios"""

    scenarios = [
        {
            'filename': 'mes_donnees.csv',
            'description': 'Données normales avec quelques anomalies',
            'n_trains': 3,
            'duration_hours': 4
        },
        {
            'filename': 'donnees_critique.csv',
            'description': 'Scénario avec nombreux essieux critiques',
            'n_trains': 2,
            'duration_hours': 2
        },
        {
            'filename': 'donnees_normale.csv',
            'description': 'Données entièrement normales',
            'n_trains': 1,
            'duration_hours': 1
        }
    ]

    for scenario in scenarios:
        print(f"\n{'=' * 60}")
        print(f"GÉNÉRATION: {scenario['description']}")
        print(f"{'=' * 60}")

        generate_realistic_test_data(
            filename=scenario['filename'],
            n_trains=scenario['n_trains'],
            duration_hours=scenario['duration_hours']
        )


def create_sample_config():
    """Crée un fichier de configuration d'exemple"""

    config_content = """# Configuration ONCF - Exemple
# Seuils de température (°C)
seuil_ok = 60
seuil_surveillance = 80
seuil_critique = 100

# Paramètres temporels
delta_temps_minutes = 5
window_size = 20

# Chemins
db_path = oncf_monitoring.db
models_path = models
logs_path = logs

# Paramètres ML
min_samples_training = 100
anomaly_contamination = 0.05
"""

    with open('config.txt', 'w', encoding='utf-8') as f:
        f.write(config_content)

    print("Fichier de configuration créé: config.txt")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Générateur de données de test ONCF")
    parser.add_argument('--filename', default='mes_donnees.csv',
                        help='Nom du fichier CSV à créer')
    parser.add_argument('--trains', type=int, default=3,
                        help='Nombre de trains')
    parser.add_argument('--duration', type=int, default=4,
                        help='Durée en heures')
    parser.add_argument('--multiple', action='store_true',
                        help='Générer plusieurs fichiers de test')
    parser.add_argument('--config', action='store_true',
                        help='Créer un fichier de configuration')

    args = parser.parse_args()

    if args.config:
        create_sample_config()

    if args.multiple:
        generate_multiple_test_files()
    else:
        generate_realistic_test_data(
            filename=args.filename,
            n_trains=args.trains,
            duration_hours=args.duration
        )

    print(f"\n{'=' * 60}")
    print("GÉNÉRATION TERMINÉE")
    print(f"{'=' * 60}")
    print("Vous pouvez maintenant utiliser:")
    print(f"python main_oncf_system.py --mode batch --data-file {args.filename}")
    print("=" * 60)