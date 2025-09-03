#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
oncf_enhanced_visualization.py
Module de visualisation amélioré avec mise en page professionnelle
Interface utilisateur claire et intuitive
"""

import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.patches import Rectangle, FancyBboxPatch
import seaborn as sns
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import pandas as pd
import numpy as np
from datetime import datetime
from pathlib import Path
from typing import List, Dict, Any, Optional
import json

# Configuration visuelle améliorée
plt.style.use('seaborn-v0_8-darkgrid')
sns.set_palette("husl")

# Palette de couleurs cohérente
COLOR_SCHEME = {
    'ok': '#2ecc71',  # Vert
    'surveillance': '#f39c12',  # Orange
    'critique': '#e74c3c',  # Rouge
    'background': '#ecf0f1',  # Gris clair
    'text': '#2c3e50',  # Gris foncé
    'accent': '#3498db'  # Bleu
}


class EnhancedVisualizationEngine:
    """Moteur de visualisation amélioré avec focus sur l'UX"""

    def __init__(self, output_dir: Path = Path("reports")):
        self.output_dir = output_dir
        self.output_dir.mkdir(exist_ok=True)
        self.timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    def create_executive_dashboard(
            self,
            measurements: pd.DataFrame,
            alerts: List[Dict],
            analysis_results: pd.DataFrame,
            kpi_metrics: Dict[str, Any]
    ) -> Dict[str, Any]:
        """Crée un dashboard exécutif structuré et lisible"""

        # 1. Dashboard principal avec mise en page claire
        fig_main = self._create_main_dashboard(measurements, analysis_results, kpi_metrics)

        # 2. Page détaillée des alertes
        fig_alerts = self._create_alerts_dashboard(alerts, analysis_results)

        # 3. Rapport HTML responsive
        html_report = self._generate_executive_html_report(
            measurements, alerts, analysis_results, kpi_metrics
        )

        # 4. Dashboard interactif Plotly
        fig_interactive = self._create_interactive_dashboard(
            measurements, alerts, analysis_results, kpi_metrics
        )

        # Sauvegarde
        outputs = self._save_all_outputs(fig_main, fig_alerts, fig_interactive, html_report)

        return {
            'main_dashboard': fig_main,
            'alerts_dashboard': fig_alerts,
            'interactive': fig_interactive,
            'html_report': html_report,
            'files': outputs
        }

    def _create_main_dashboard(self, measurements, analysis_results, kpi):
        """Dashboard principal avec mise en page structurée"""

        # Création figure avec ratio 16:10 pour présentation
        fig = plt.figure(figsize=(20, 12.5))

        # Titre principal avec style
        fig.suptitle('SYSTÈME DE MONITORING ONCF - DÉTECTION FREINS SERRÉS',
                     fontsize=20, fontweight='bold', y=0.98)

        # Sous-titre avec date/heure
        fig.text(0.5, 0.94, f'Rapport généré le {datetime.now().strftime("%d/%m/%Y à %H:%M")}',
                 ha='center', fontsize=12, style='italic')

        # Layout principal avec zones distinctes
        gs = gridspec.GridSpec(4, 4, figure=fig,
                               height_ratios=[0.8, 2, 2, 1.5],
                               width_ratios=[1, 1, 1, 1],
                               hspace=0.35, wspace=0.25,
                               top=0.90, bottom=0.05)

        # ============ SECTION 1 : KPIs PRINCIPAUX (Ligne du haut) ============
        self._add_kpi_cards(fig, gs, kpi)

        # ============ SECTION 2 : VUE D'ENSEMBLE (2ème ligne) ============
        # Carte thermique principale
        ax_heatmap = fig.add_subplot(gs[1, :2])
        self._create_enhanced_heatmap(ax_heatmap, measurements)

        # Répartition des états
        ax_states = fig.add_subplot(gs[1, 2])
        self._create_state_gauge(ax_states, analysis_results)

        # Alertes actives
        ax_alerts_summary = fig.add_subplot(gs[1, 3])
        self._create_alerts_summary(ax_alerts_summary, kpi)

        # ============ SECTION 3 : ANALYSES DÉTAILLÉES (3ème ligne) ============
        # Évolution temporelle
        ax_timeline = fig.add_subplot(gs[2, :2])
        self._create_timeline_analysis(ax_timeline, measurements)

        # Top essieux critiques
        ax_critical = fig.add_subplot(gs[2, 2:])
        self._create_critical_assets_view(ax_critical, analysis_results)

        # ============ SECTION 4 : PRÉDICTIONS & RECOMMANDATIONS (4ème ligne) ============
        ax_predictions = fig.add_subplot(gs[3, :])
        self._create_recommendations_panel(ax_predictions, analysis_results, kpi)

        return fig

    def _add_kpi_cards(self, fig, gs_section, kpi):
        """Ajoute des cartes KPI stylisées en haut du dashboard"""

        # Créer 4 sous-axes à partir de la section
        axes = []
        for i in range(4):
            ax = fig.add_subplot(gs_section[0, i])
            axes.append(ax)

        # Données des KPI
        kpi_data = [
            ('TOTAL\nESSIEUX', kpi.get('total_essieux', 0), COLOR_SCHEME['text']),
            ('ÉTAT\nNORMAL', f"{kpi.get('essieux_ok', 0)}\n({kpi.get('pct_ok', 0):.0f}%)", COLOR_SCHEME['ok']),
            ('SURVEILLANCE\nREQUISE', f"{kpi.get('essieux_surveillance', 0)}\n({kpi.get('pct_surveillance', 0):.0f}%)",
             COLOR_SCHEME['surveillance']),
            ('ACTION\nIMMÉDIATE', f"{kpi.get('essieux_critiques', 0)}\n({kpi.get('pct_critique', 0):.0f}%)",
             COLOR_SCHEME['critique'])
        ]

        # Appliquer le style à chaque carte
        for ax, (title, value, color) in zip(axes, kpi_data):
            ax.axis('off')

            # Carte avec bordure colorée
            rect = FancyBboxPatch((0.05, 0.15), 0.9, 0.7,
                                  boxstyle="round,pad=0.1",
                                  facecolor='white',
                                  edgecolor=color,
                                  linewidth=3)
            ax.add_patch(rect)

            # Titre
            ax.text(0.5, 0.65, title, ha='center', va='center',
                    fontsize=10, color='gray', fontweight='bold')

            # Valeur
            ax.text(0.5, 0.35, str(value), ha='center', va='center',
                    fontsize=16, color=color, fontweight='bold')

    def _create_enhanced_heatmap(self, ax, measurements):
        """Heatmap améliorée avec annotations claires"""

        if measurements.empty:
            ax.text(0.5, 0.5, 'Aucune donnée disponible',
                    ha='center', va='center', fontsize=14)
            ax.set_title('Vue Thermique des Essieux', fontsize=14, fontweight='bold')
            return

        # Préparer les données
        pivot = measurements.pivot_table(
            values='temp_essieu',
            index='voiture',
            columns='essieu',
            aggfunc='mean'
        )

        # Créer la heatmap avec annotations personnalisées
        im = ax.imshow(pivot.values, cmap='RdYlGn_r', aspect='auto',
                       vmin=30, vmax=100)

        # Annotations avec couleur adaptative
        for i in range(pivot.shape[0]):
            for j in range(pivot.shape[1]):
                val = pivot.values[i, j]
                if not np.isnan(val):
                    color = 'white' if val > 70 else 'black'
                    text = ax.text(j, i, f'{val:.0f}°', ha='center', va='center',
                                   color=color, fontweight='bold', fontsize=9)

                    # Ajouter indicateur visuel pour valeurs critiques
                    if val > 80:
                        ax.add_patch(Rectangle((j - 0.45, i - 0.45), 0.9, 0.9,
                                               fill=False, edgecolor='red', lw=2))

        # Labels et titre
        ax.set_xticks(range(pivot.shape[1]))
        ax.set_xticklabels([f'E{c}' for c in pivot.columns])
        ax.set_yticks(range(pivot.shape[0]))
        ax.set_yticklabels([f'Voiture {r}' for r in pivot.index])
        ax.set_xlabel('Essieux', fontsize=11)
        ax.set_ylabel('Voitures', fontsize=11)
        ax.set_title('Vue Thermique en Temps Réel (°C)', fontsize=14, fontweight='bold', pad=10)

        # Colorbar avec labels
        cbar = plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        cbar.set_label('Température (°C)', rotation=270, labelpad=20)

    def _create_state_gauge(self, ax, analysis_results):
        """Jauge circulaire pour la répartition des états"""

        if analysis_results.empty:
            ax.text(0.5, 0.5, 'Pas de données', ha='center', va='center')
            return

        # Compter les états
        states = analysis_results['etat_seuil'].value_counts()

        # Créer un donut chart
        colors = [COLOR_SCHEME.get(s.lower(), '#95a5a6') for s in states.index]
        wedges, texts, autotexts = ax.pie(
            states.values,
            labels=states.index,
            colors=colors,
            autopct='%1.0f%%',
            startangle=90,
            wedgeprops=dict(width=0.5)
        )

        # Style des textes
        for text in texts:
            text.set_fontsize(10)
        for autotext in autotexts:
            autotext.set_color('white')
            autotext.set_fontweight('bold')
            autotext.set_fontsize(11)

        # Centre du donut
        ax.text(0, 0, f'{len(analysis_results)}\nEssieux',
                ha='center', va='center', fontsize=12, fontweight='bold')

        ax.set_title('Répartition des États', fontsize=12, fontweight='bold')

    def _create_alerts_summary(self, ax, kpi):
        """Résumé visuel des alertes"""
        ax.axis('off')

        # Fond coloré selon criticité
        alert_level = 'normal'
        bg_color = COLOR_SCHEME['ok']
        if kpi.get('essieux_critiques', 0) > 0:
            alert_level = 'critique'
            bg_color = COLOR_SCHEME['critique']
        elif kpi.get('essieux_surveillance', 0) > 3:
            alert_level = 'attention'
            bg_color = COLOR_SCHEME['surveillance']

        # Boîte d'alerte
        rect = FancyBboxPatch((0.1, 0.2), 0.8, 0.6,
                              boxstyle="round,pad=0.05",
                              facecolor=bg_color,
                              alpha=0.2,
                              edgecolor=bg_color,
                              linewidth=2)
        ax.add_patch(rect)

        # Texte
        if alert_level == 'critique':
            text = f"⚠️ ALERTE\n{kpi.get('nombre_alertes', 0)} alertes actives\n{kpi.get('essieux_critiques', 0)} essieux critiques"
        elif alert_level == 'attention':
            text = f"⚡ ATTENTION\n{kpi.get('nombre_alertes', 0)} alertes\nSurveillance requise"
        else:
            text = f"✓ SYSTÈME OK\nAucune alerte\ncritique"

        ax.text(0.5, 0.5, text, ha='center', va='center',
                fontsize=11, fontweight='bold', color=bg_color)

        ax.set_title('Statut Système', fontsize=12, fontweight='bold')

    def _create_timeline_analysis(self, ax, measurements):
        """Analyse temporelle avec zones de risque"""

        if measurements.empty:
            ax.text(0.5, 0.5, 'Pas de données temporelles', ha='center', va='center')
            return

        # Zones de risque en arrière-plan
        ax.axhspan(0, 60, alpha=0.1, color=COLOR_SCHEME['ok'], label='Zone normale')
        ax.axhspan(60, 80, alpha=0.1, color=COLOR_SCHEME['surveillance'], label='Zone surveillance')
        ax.axhspan(80, 150, alpha=0.1, color=COLOR_SCHEME['critique'], label='Zone critique')

        # Tracer les températures par essieu (max 6 pour lisibilité)
        essieux_uniques = measurements['essieu'].unique()[:6]

        for essieu in essieux_uniques:
            data = measurements[measurements['essieu'] == essieu].sort_index()
            ax.plot(data.index, data['temp_essieu'],
                    marker='o', markersize=4, linewidth=2,
                    label=f'Essieu {essieu}', alpha=0.8)

        # Lignes de seuil
        ax.axhline(y=60, color=COLOR_SCHEME['ok'], linestyle='--', linewidth=1.5, alpha=0.5)
        ax.axhline(y=80, color=COLOR_SCHEME['surveillance'], linestyle='--', linewidth=1.5, alpha=0.5)
        ax.axhline(y=100, color=COLOR_SCHEME['critique'], linestyle='--', linewidth=1.5, alpha=0.5)

        # Labels et style
        ax.set_xlabel('Échantillons temporels', fontsize=11)
        ax.set_ylabel('Température (°C)', fontsize=11)
        ax.set_title('Évolution Temporelle des Températures', fontsize=14, fontweight='bold')
        ax.legend(loc='upper left', fontsize=9, framealpha=0.9)
        ax.grid(True, alpha=0.3, linestyle=':')
        ax.set_ylim([20, 120])

    def _create_critical_assets_view(self, ax, analysis_results):
        """Vue des essieux les plus critiques"""

        if analysis_results.empty or 'rul_hours' not in analysis_results.columns:
            ax.text(0.5, 0.5, 'Pas de données RUL', ha='center', va='center')
            return

        # Top 8 essieux avec RUL le plus faible
        critical = analysis_results.nsmallest(8, 'rul_hours')

        # Créer le graphique en barres horizontales
        y_pos = range(len(critical))
        colors = [COLOR_SCHEME['critique'] if r < 10 else
                  COLOR_SCHEME['surveillance'] if r < 50 else
                  COLOR_SCHEME['ok'] for r in critical['rul_hours']]

        bars = ax.barh(y_pos, critical['rul_hours'].values, color=colors, alpha=0.8)

        # Labels personnalisés
        labels = []
        for _, row in critical.iterrows():
            label = f"Essieu {row['essieu']} (V{row.get('voiture', '?')})"
            temp = row.get('temp_actuelle', 0)
            label += f"\n{temp:.0f}°C"
            labels.append(label)

        ax.set_yticks(y_pos)
        ax.set_yticklabels(labels, fontsize=9)
        ax.set_xlabel('Durée de vie restante (heures)', fontsize=11)
        ax.set_title('Essieux Nécessitant une Attention', fontsize=14, fontweight='bold')

        # Annotations sur les barres
        for i, (bar, val) in enumerate(zip(bars, critical['rul_hours'].values)):
            if val < 100:
                ax.text(val + 1, bar.get_y() + bar.get_height() / 2,
                        f'{val:.0f}h', va='center', fontsize=9, fontweight='bold')

        # Ligne de référence
        ax.axvline(x=10, color='red', linestyle='--', alpha=0.5, linewidth=1)
        ax.text(10, len(critical) - 0.5, 'Seuil critique', fontsize=8, color='red')

        ax.grid(True, axis='x', alpha=0.3, linestyle=':')

    def _create_recommendations_panel(self, ax, analysis_results, kpi):
        """Panneau de recommandations basées sur l'analyse"""
        ax.axis('off')

        # Analyser la situation
        recommendations = []
        priority = 'LOW'

        if kpi.get('essieux_critiques', 0) > 0:
            priority = 'HIGH'
            recommendations.append(
                f"🔴 URGENT: {kpi.get('essieux_critiques')} essieu(x) en état critique - Arrêt immédiat requis"
            )

        if kpi.get('essieux_surveillance', 0) > 0:
            if priority != 'HIGH':
                priority = 'MEDIUM'
            recommendations.append(
                f"🟠 SURVEILLANCE: {kpi.get('essieux_surveillance')} essieu(x) à surveiller - Maintenance préventive recommandée"
            )

        if kpi.get('temp_max', 0) > 90:
            recommendations.append(
                f"⚠️ Température maximale élevée ({kpi.get('temp_max', 0):.1f}°C) - Vérifier système de freinage"
            )

        if not recommendations:
            recommendations.append("✅ Système en bon état - Continuer la surveillance normale")

        # Afficher les recommandations
        y_position = 0.85

        # Titre avec priorité
        title_color = COLOR_SCHEME['critique'] if priority == 'HIGH' else \
            COLOR_SCHEME['surveillance'] if priority == 'MEDIUM' else \
                COLOR_SCHEME['ok']

        ax.text(0.02, 0.9, 'RECOMMANDATIONS D\'ACTION',
                fontsize=14, fontweight='bold', color=title_color)

        # Liste des recommandations
        for i, rec in enumerate(recommendations[:4]):  # Max 4 recommandations
            ax.text(0.02, y_position - (i + 1) * 0.18, rec,
                    fontsize=11, wrap=True, va='top')

        # Statistiques additionnelles
        stats_text = f"Température moyenne: {kpi.get('temp_moyenne', 0):.1f}°C | " \
                     f"RUL moyen: {kpi.get('rul_moyen', 0):.0f}h | " \
                     f"Alertes actives: {kpi.get('nombre_alertes', 0)}"

        ax.text(0.02, 0.05, stats_text, fontsize=9, style='italic', color='gray')

    def _create_alerts_dashboard(self, alerts, analysis_results):
        """Dashboard dédié aux alertes avec détails"""

        fig = plt.figure(figsize=(16, 10))
        fig.suptitle('TABLEAU DE BORD DES ALERTES', fontsize=18, fontweight='bold')

        gs = gridspec.GridSpec(3, 3, figure=fig, hspace=0.3, wspace=0.3)

        # Timeline des alertes
        ax1 = fig.add_subplot(gs[0, :])
        self._create_alerts_timeline(ax1, alerts)

        # Distribution par type
        ax2 = fig.add_subplot(gs[1, 0])
        self._create_alerts_by_type(ax2, alerts)

        # Alertes par essieu
        ax3 = fig.add_subplot(gs[1, 1])
        self._create_alerts_by_asset(ax3, alerts)

        # Tendance des alertes
        ax4 = fig.add_subplot(gs[1, 2])
        self._create_alerts_trend(ax4, alerts)

        # Détails des alertes critiques
        ax5 = fig.add_subplot(gs[2, :])
        self._create_critical_alerts_table(ax5, alerts)

        return fig

    def _create_alerts_timeline(self, ax, alerts):
        """Timeline détaillée des alertes"""

        if not alerts:
            ax.text(0.5, 0.5, 'Aucune alerte dans la période',
                    ha='center', va='center', fontsize=12)
            ax.set_title('Chronologie des Alertes', fontsize=14, fontweight='bold')
            return

        df_alerts = pd.DataFrame(alerts)
        df_alerts['timestamp'] = pd.to_datetime(df_alerts['timestamp'])

        # Grouper par niveau
        for niveau in df_alerts['niveau'].unique():
            subset = df_alerts[df_alerts['niveau'] == niveau]
            color = COLOR_SCHEME['critique'] if 'CRIT' in niveau else \
                COLOR_SCHEME['surveillance'] if 'WARN' in niveau else \
                    COLOR_SCHEME['ok']

            ax.scatter(range(len(subset)), subset['essieu'],
                       s=100, alpha=0.6, color=color, label=niveau)

        ax.set_xlabel('Index temporel', fontsize=11)
        ax.set_ylabel('Numéro d\'essieu', fontsize=11)
        ax.set_title('Chronologie des Alertes par Essieu', fontsize=14, fontweight='bold')
        ax.legend(loc='best', fontsize=10)
        ax.grid(True, alpha=0.3)

    def _create_alerts_by_type(self, ax, alerts):
        """Distribution des alertes par type"""

        if not alerts:
            ax.text(0.5, 0.5, 'Aucune alerte', ha='center', va='center')
            return

        df_alerts = pd.DataFrame(alerts)
        type_counts = df_alerts['type_alerte'].value_counts()

        colors = [COLOR_SCHEME['critique'] if 'FREIN' in t else
                  COLOR_SCHEME['surveillance'] for t in type_counts.index]

        bars = ax.bar(range(len(type_counts)), type_counts.values, color=colors, alpha=0.8)
        ax.set_xticks(range(len(type_counts)))
        ax.set_xticklabels(type_counts.index, rotation=45, ha='right')
        ax.set_ylabel('Nombre d\'alertes', fontsize=11)
        ax.set_title('Alertes par Type', fontsize=12, fontweight='bold')

        # Annotations
        for bar in bars:
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2., height,
                    f'{int(height)}', ha='center', va='bottom', fontsize=10)

    def _create_alerts_by_asset(self, ax, alerts):
        """Alertes par essieu"""

        if not alerts:
            ax.text(0.5, 0.5, 'Aucune alerte', ha='center', va='center')
            return

        df_alerts = pd.DataFrame(alerts)
        essieu_counts = df_alerts['essieu'].value_counts().head(10)

        ax.barh(range(len(essieu_counts)), essieu_counts.values,
                color=COLOR_SCHEME['accent'], alpha=0.8)
        ax.set_yticks(range(len(essieu_counts)))
        ax.set_yticklabels([f'Essieu {e}' for e in essieu_counts.index])
        ax.set_xlabel('Nombre d\'alertes', fontsize=11)
        ax.set_title('Top 10 Essieux - Alertes', fontsize=12, fontweight='bold')

    def _create_alerts_trend(self, ax, alerts):
        """Tendance des alertes"""

        if not alerts:
            ax.text(0.5, 0.5, 'Aucune tendance', ha='center', va='center')
            return

        # Simuler une tendance (dans un cas réel, utiliser les timestamps)
        trend_data = [len([a for a in alerts if 'CRITIQUE' in a.get('niveau', '')]),
                      len([a for a in alerts if 'WARNING' in a.get('niveau', '')]),
                      len([a for a in alerts if 'INFO' in a.get('niveau', '')])]

        labels = ['Critique', 'Attention', 'Info']
        colors = [COLOR_SCHEME['critique'], COLOR_SCHEME['surveillance'], COLOR_SCHEME['ok']]

        ax.pie(trend_data, labels=labels, colors=colors, autopct='%1.0f%%',
               startangle=90)
        ax.set_title('Répartition par Sévérité', fontsize=12, fontweight='bold')

    def _create_critical_alerts_table(self, ax, alerts):
        """Tableau des alertes critiques"""
        ax.axis('off')

        critical_alerts = [a for a in alerts if 'CRIT' in a.get('niveau', '')][:5]

        if not critical_alerts:
            ax.text(0.5, 0.5, 'Aucune alerte critique',
                    ha='center', va='center', fontsize=12)
            return

        # Créer un tableau
        headers = ['Essieu', 'Type', 'Température', 'Action Requise']
        cell_text = []

        for alert in critical_alerts:
            cell_text.append([
                f"E{alert.get('essieu', '?')}",
                alert.get('type_alerte', 'N/A'),
                f"{alert.get('temperature', 0):.1f}°C",
                alert.get('action_requise', 'N/A')[:40] + '...'
            ])

        table = ax.table(cellText=cell_text, colLabels=headers,
                         cellLoc='left', loc='center',
                         colWidths=[0.1, 0.2, 0.15, 0.55])

        table.auto_set_font_size(False)
        table.set_fontsize(10)
        table.scale(1, 2)

        # Style du tableau
        for i in range(len(headers)):
            table[(0, i)].set_facecolor(COLOR_SCHEME['critique'])
            table[(0, i)].set_text_props(weight='bold', color='white')

        ax.set_title('Détails des Alertes Critiques', fontsize=14, fontweight='bold', pad=20)

    def _create_interactive_dashboard(self, measurements, alerts, analysis_results, kpi):
        """Dashboard Plotly interactif amélioré"""

        # Créer une figure avec layout responsive
        fig = make_subplots(
            rows=3, cols=3,
            subplot_titles=(
                'Vue Thermique Interactive', 'Répartition des États', 'Évolution Temporelle',
                'Top Températures Critiques', 'Alertes par Type', 'Analyse RUL',
                'Distribution Températures', 'Corrélations', 'Indicateurs Clés'
            ),
            specs=[
                [{'type': 'heatmap'}, {'type': 'pie'}, {'type': 'scatter'}],
                [{'type': 'bar'}, {'type': 'bar'}, {'type': 'bar'}],
                [{'type': 'histogram'}, {'type': 'scatter'}, {'type': 'table'}]
            ],
            vertical_spacing=0.12,
            horizontal_spacing=0.15
        )

        # Ajouter les traces avec style amélioré
        if not measurements.empty:
            # 1. Heatmap interactive
            pivot = measurements.pivot_table(
                values='temp_essieu', index='voiture', columns='essieu', aggfunc='mean'
            )

            fig.add_trace(
                go.Heatmap(
                    z=pivot.values,
                    x=[f'E{c}' for c in pivot.columns],
                    y=[f'V{r}' for r in pivot.index],
                    colorscale=[
                        [0, COLOR_SCHEME['ok']],
                        [0.5, COLOR_SCHEME['surveillance']],
                        [1, COLOR_SCHEME['critique']]
                    ],
                    text=np.round(pivot.values, 1),
                    texttemplate='%{text}°C',
                    textfont={"size": 10},
                    colorbar=dict(title="Temp (°C)", len=0.5, y=0.85),
                    hovertemplate='Voiture: %{y}<br>Essieu: %{x}<br>Temp: %{z:.1f}°C<extra></extra>'
                ),
                row=1, col=1
            )

            # 3. Évolution temporelle
            for essieu in measurements['essieu'].unique()[:5]:
                data = measurements[measurements['essieu'] == essieu]
                fig.add_trace(
                    go.Scatter(
                        x=list(range(len(data))),
                        y=data['temp_essieu'],
                        mode='lines+markers',
                        name=f'Essieu {essieu}',
                        line=dict(width=2),
                        marker=dict(size=6),
                        hovertemplate='Essieu %{text}<br>Temp: %{y:.1f}°C<extra></extra>',
                        text=[f'{essieu}'] * len(data)
                    ),
                    row=1, col=3
                )

            # 4. Top températures
            top_temps = measurements.nlargest(10, 'temp_essieu')
            colors_top = [COLOR_SCHEME['critique'] if t > 80 else
                          COLOR_SCHEME['surveillance'] if t > 60 else
                          COLOR_SCHEME['ok'] for t in top_temps['temp_essieu']]

            fig.add_trace(
                go.Bar(
                    x=[f'E{e}' for e in top_temps['essieu']],
                    y=top_temps['temp_essieu'],
                    text=np.round(top_temps['temp_essieu'], 1),
                    textposition='outside',
                    marker_color=colors_top,
                    hovertemplate='Essieu: %{x}<br>Temp: %{y:.1f}°C<extra></extra>'
                ),
                row=2, col=1
            )

            # 7. Distribution des températures
            fig.add_trace(
                go.Histogram(
                    x=measurements['temp_essieu'],
                    nbinsx=30,
                    marker_color=COLOR_SCHEME['accent'],
                    opacity=0.7,
                    hovertemplate='Plage: %{x}<br>Nombre: %{y}<extra></extra>'
                ),
                row=3, col=1
            )

        if not analysis_results.empty:
            # 2. Répartition des états
            if 'etat_seuil' in analysis_results.columns:
                state_counts = analysis_results['etat_seuil'].value_counts()
                colors_pie = [COLOR_SCHEME.get(s.lower(), '#95a5a6') for s in state_counts.index]

                fig.add_trace(
                    go.Pie(
                        labels=state_counts.index,
                        values=state_counts.values,
                        marker_colors=colors_pie,
                        textinfo='label+percent',
                        hovertemplate='%{label}: %{value} (%{percent})<extra></extra>'
                    ),
                    row=1, col=2
                )

            # 6. Analyse RUL
            if 'rul_hours' in analysis_results.columns:
                rul_data = analysis_results.nsmallest(10, 'rul_hours')
                colors_rul = [COLOR_SCHEME['critique'] if r < 10 else
                              COLOR_SCHEME['surveillance'] if r < 50 else
                              COLOR_SCHEME['ok'] for r in rul_data['rul_hours']]

                fig.add_trace(
                    go.Bar(
                        x=rul_data['rul_hours'],
                        y=[f'E{e}' for e in rul_data['essieu']],
                        orientation='h',
                        text=np.round(rul_data['rul_hours'], 0),
                        textposition='outside',
                        marker_color=colors_rul,
                        hovertemplate='Essieu: %{y}<br>RUL: %{x:.0f}h<extra></extra>'
                    ),
                    row=2, col=3
                )

        if alerts:
            # 5. Alertes par type
            df_alerts = pd.DataFrame(alerts)
            alert_counts = df_alerts['type_alerte'].value_counts()

            fig.add_trace(
                go.Bar(
                    x=alert_counts.index,
                    y=alert_counts.values,
                    text=alert_counts.values,
                    textposition='outside',
                    marker_color=[COLOR_SCHEME['critique'] if 'FREIN' in t else
                                  COLOR_SCHEME['surveillance'] for t in alert_counts.index],
                    hovertemplate='Type: %{x}<br>Nombre: %{y}<extra></extra>'
                ),
                row=2, col=2
            )

        # 8. Corrélations (scatter plot temp vs vitesse si disponible)
        if not measurements.empty and 'vitesse_kmh' in measurements.columns:
            fig.add_trace(
                go.Scatter(
                    x=measurements['vitesse_kmh'],
                    y=measurements['temp_essieu'],
                    mode='markers',
                    marker=dict(
                        size=8,
                        color=measurements['temp_essieu'],
                        colorscale='RdYlGn_r',
                        showscale=False,
                        line=dict(width=1, color='white')
                    ),
                    hovertemplate='Vitesse: %{x:.0f} km/h<br>Temp: %{y:.1f}°C<extra></extra>'
                ),
                row=3, col=2
            )

        # 9. Tableau KPI
        kpi_data = [
            ['<b>Indicateur</b>', '<b>Valeur</b>'],
            ['Total Essieux', f"{kpi.get('total_essieux', 0)}"],
            ['État Normal', f"{kpi.get('essieux_ok', 0)} ({kpi.get('pct_ok', 0):.0f}%)"],
            ['Surveillance', f"{kpi.get('essieux_surveillance', 0)} ({kpi.get('pct_surveillance', 0):.0f}%)"],
            ['Critique', f"{kpi.get('essieux_critiques', 0)} ({kpi.get('pct_critique', 0):.0f}%)"],
            ['Temp Moyenne', f"{kpi.get('temp_moyenne', 0):.1f}°C"],
            ['Temp Max', f"{kpi.get('temp_max', 0):.1f}°C"],
            ['Alertes Actives', f"{kpi.get('nombre_alertes', 0)}"],
            ['RUL Moyen', f"{kpi.get('rul_moyen', 0):.0f}h"]
        ]

        fig.add_trace(
            go.Table(
                header=dict(
                    values=['<b>Indicateur</b>', '<b>Valeur</b>'],
                    fill_color=COLOR_SCHEME['accent'],
                    font=dict(color='white', size=12),
                    align='left'
                ),
                cells=dict(
                    values=list(zip(*kpi_data[1:])),
                    fill_color=['lightgray', 'white'],
                    font=dict(size=11),
                    align='left',
                    height=25
                )
            ),
            row=3, col=3
        )

        # Mise en forme globale
        fig.update_layout(
            title={
                'text': f"<b>ONCF - Dashboard Interactif de Monitoring</b><br><sub>Généré le {datetime.now().strftime('%d/%m/%Y à %H:%M')}</sub>",
                'x': 0.5,
                'xanchor': 'center',
                'font': {'size': 20}
            },
            showlegend=True,
            height=1200,
            template='plotly_white',
            font=dict(family="Arial, sans-serif"),
            hovermode='closest'
        )

        # Mise à jour des axes
        fig.update_xaxes(title_text="Essieux", row=2, col=1)
        fig.update_yaxes(title_text="Température (°C)", row=2, col=1)
        fig.update_xaxes(title_text="RUL (heures)", row=2, col=3)
        fig.update_xaxes(title_text="Température (°C)", row=3, col=1)
        fig.update_yaxes(title_text="Fréquence", row=3, col=1)
        fig.update_xaxes(title_text="Vitesse (km/h)", row=3, col=2)
        fig.update_yaxes(title_text="Température (°C)", row=3, col=2)

        return fig

    def _generate_executive_html_report(self, measurements, alerts, analysis_results, kpi):
        """Génère un rapport HTML exécutif avec design professionnel"""

        # Préparer les données pour l'affichage
        critical_count = kpi.get('essieux_critiques', 0)
        surveillance_count = kpi.get('essieux_surveillance', 0)

        # Déterminer le statut global
        if critical_count > 0:
            global_status = "CRITIQUE"
            status_color = "#e74c3c"
            status_icon = "⚠️"
            status_message = f"{critical_count} essieu(x) en état critique - Action immédiate requise"
        elif surveillance_count > 3:
            global_status = "ATTENTION"
            status_color = "#f39c12"
            status_icon = "⚡"
            status_message = f"{surveillance_count} essieu(x) sous surveillance - Maintenance préventive recommandée"
        else:
            global_status = "OPÉRATIONNEL"
            status_color = "#2ecc71"
            status_icon = "✅"
            status_message = "Système en bon état de fonctionnement"

        # Tableau des essieux critiques
        critical_table = ""
        if not analysis_results.empty:
            critical_df = analysis_results[analysis_results['etat_seuil'] == 'CRITIQUE'].head(10)
            if not critical_df.empty:
                critical_table = critical_df[['essieu', 'voiture', 'temp_actuelle', 'action']].to_html(
                    classes='table table-danger table-striped table-hover',
                    index=False,
                    float_format=lambda x: f'{x:.1f}'
                )

        # Tableau des alertes récentes
        alerts_table = ""
        if alerts:
            alerts_df = pd.DataFrame(alerts[:10])
            if 'timestamp' in alerts_df.columns:
                alerts_df['timestamp'] = pd.to_datetime(alerts_df['timestamp']).dt.strftime('%H:%M:%S')
            alerts_table = alerts_df[['timestamp', 'essieu', 'type_alerte', 'temperature']].to_html(
                classes='table table-warning table-striped table-hover',
                index=False,
                float_format=lambda x: f'{x:.1f}' if isinstance(x, float) else str(x)
            )

        html = f"""
        <!DOCTYPE html>
        <html lang="fr">
        <head>
            <meta charset="UTF-8">
            <meta name="viewport" content="width=device-width, initial-scale=1.0">
            <title>ONCF - Rapport Exécutif de Monitoring</title>
            <link href="https://cdn.jsdelivr.net/npm/bootstrap@5.2.3/dist/css/bootstrap.min.css" rel="stylesheet">
            <link href="https://cdnjs.cloudflare.com/ajax/libs/font-awesome/6.4.0/css/all.min.css" rel="stylesheet">
            <style>
                :root {{
                    --primary-color: #2c3e50;
                    --success-color: #2ecc71;
                    --warning-color: #f39c12;
                    --danger-color: #e74c3c;
                    --info-color: #3498db;
                }}

                body {{
                    font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
                    background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
                    min-height: 100vh;
                    padding: 20px 0;
                }}

                .main-container {{
                    max-width: 1400px;
                    margin: 0 auto;
                    background: white;
                    border-radius: 20px;
                    box-shadow: 0 20px 60px rgba(0,0,0,0.3);
                    overflow: hidden;
                }}

                .header {{
                    background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
                    color: white;
                    padding: 40px;
                    text-align: center;
                }}

                .header h1 {{
                    font-size: 2.5rem;
                    font-weight: 700;
                    margin-bottom: 10px;
                    text-shadow: 2px 2px 4px rgba(0,0,0,0.2);
                }}

                .status-banner {{
                    background: {status_color};
                    color: white;
                    padding: 20px;
                    text-align: center;
                    font-size: 1.3rem;
                    font-weight: 600;
                }}

                .kpi-section {{
                    padding: 40px;
                    background: #f8f9fa;
                }}

                .kpi-card {{
                    background: white;
                    border-radius: 15px;
                    padding: 25px;
                    text-align: center;
                    box-shadow: 0 5px 15px rgba(0,0,0,0.08);
                    transition: transform 0.3s, box-shadow 0.3s;
                    height: 100%;
                }}

                .kpi-card:hover {{
                    transform: translateY(-5px);
                    box-shadow: 0 10px 25px rgba(0,0,0,0.15);
                }}

                .kpi-value {{
                    font-size: 2.5rem;
                    font-weight: 700;
                    margin: 10px 0;
                }}

                .kpi-label {{
                    color: #7f8c8d;
                    font-size: 0.9rem;
                    text-transform: uppercase;
                    letter-spacing: 1px;
                }}

                .section-title {{
                    font-size: 1.8rem;
                    font-weight: 600;
                    color: var(--primary-color);
                    margin-bottom: 25px;
                    padding-bottom: 10px;
                    border-bottom: 3px solid var(--info-color);
                }}

                .data-section {{
                    padding: 40px;
                }}

                .table {{
                    font-size: 0.95rem;
                }}

                .table th {{
                    background: var(--primary-color);
                    color: white;
                    font-weight: 600;
                    text-transform: uppercase;
                    font-size: 0.85rem;
                    letter-spacing: 1px;
                }}

                .recommendations {{
                    background: #f0f3f7;
                    border-left: 5px solid var(--info-color);
                    padding: 20px;
                    margin: 20px 0;
                    border-radius: 5px;
                }}

                .recommendation-item {{
                    padding: 10px 0;
                    border-bottom: 1px solid #dee2e6;
                }}

                .recommendation-item:last-child {{
                    border-bottom: none;
                }}

                .footer {{
                    background: var(--primary-color);
                    color: white;
                    text-align: center;
                    padding: 20px;
                    font-size: 0.9rem;
                }}

                .status-ok {{ color: var(--success-color); }}
                .status-warning {{ color: var(--warning-color); }}
                .status-critical {{ color: var(--danger-color); }}

                .chart-container {{
                    background: white;
                    border-radius: 10px;
                    padding: 20px;
                    margin: 20px 0;
                    box-shadow: 0 3px 10px rgba(0,0,0,0.1);
                }}

                @media print {{
                    body {{ background: white; }}
                    .main-container {{ box-shadow: none; }}
                }}
            </style>
        </head>
        <body>
            <div class="main-container">
                <!-- En-tête -->
                <div class="header">
                    <h1><i class="fas fa-train"></i> ONCF - Système de Monitoring Intelligent</h1>
                    <p class="mb-0">Détection des Freins Serrés - Rapport Exécutif</p>
                    <p class="mt-2">{datetime.now().strftime('%d %B %Y - %H:%M:%S')}</p>
                </div>

                <!-- Bannière de statut -->
                <div class="status-banner">
                    {status_icon} STATUT SYSTÈME : {global_status}
                    <div class="mt-2" style="font-size: 1rem; font-weight: 400;">
                        {status_message}
                    </div>
                </div>

                <!-- Section KPIs -->
                <div class="kpi-section">
                    <div class="container-fluid">
                        <div class="row g-4">
                            <div class="col-md-3">
                                <div class="kpi-card">
                                    <div class="kpi-label">Total Essieux</div>
                                    <div class="kpi-value text-primary">{kpi.get('total_essieux', 0)}</div>
                                    <small class="text-muted">Sous surveillance</small>
                                </div>
                            </div>
                            <div class="col-md-3">
                                <div class="kpi-card">
                                    <div class="kpi-label">État Normal</div>
                                    <div class="kpi-value status-ok">{kpi.get('essieux_ok', 0)}</div>
                                    <small class="text-muted">{kpi.get('pct_ok', 0):.1f}%</small>
                                </div>
                            </div>
                            <div class="col-md-3">
                                <div class="kpi-card">
                                    <div class="kpi-label">Surveillance</div>
                                    <div class="kpi-value status-warning">{kpi.get('essieux_surveillance', 0)}</div>
                                    <small class="text-muted">{kpi.get('pct_surveillance', 0):.1f}%</small>
                                </div>
                            </div>
                            <div class="col-md-3">
                                <div class="kpi-card">
                                    <div class="kpi-label">Critique</div>
                                    <div class="kpi-value status-critical">{kpi.get('essieux_critiques', 0)}</div>
                                    <small class="text-muted">{kpi.get('pct_critique', 0):.1f}%</small>
                                </div>
                            </div>
                        </div>

                        <div class="row g-4 mt-3">
                            <div class="col-md-4">
                                <div class="kpi-card">
                                    <div class="kpi-label"><i class="fas fa-thermometer-half"></i> Température Moyenne</div>
                                    <div class="kpi-value">{kpi.get('temp_moyenne', 0):.1f}°C</div>
                                </div>
                            </div>
                            <div class="col-md-4">
                                <div class="kpi-card">
                                    <div class="kpi-label"><i class="fas fa-exclamation-triangle"></i> Température Max</div>
                                    <div class="kpi-value {'status-critical' if kpi.get('temp_max', 0) > 80 else 'status-warning' if kpi.get('temp_max', 0) > 60 else 'status-ok'}">{kpi.get('temp_max', 0):.1f}°C</div>
                                </div>
                            </div>
                            <div class="col-md-4">
                                <div class="kpi-card">
                                    <div class="kpi-label"><i class="fas fa-clock"></i> RUL Moyen</div>
                                    <div class="kpi-value">{kpi.get('rul_moyen', 0):.0f}h</div>
                                </div>
                            </div>
                        </div>
                    </div>
                </div>

                <!-- Section Données -->
                <div class="data-section">
                    <div class="container-fluid">
                        <!-- Essieux Critiques -->
                        {'<div class="mb-5"><h2 class="section-title"><i class="fas fa-exclamation-circle text-danger"></i> Essieux en État Critique</h2>' + critical_table + '</div>' if critical_table else ''}

                        <!-- Alertes Récentes -->
                        {'<div class="mb-5"><h2 class="section-title"><i class="fas fa-bell text-warning"></i> Alertes Récentes</h2>' + alerts_table + '</div>' if alerts_table else ''}

                        <!-- Recommandations -->
                        <div class="mb-5">
                            <h2 class="section-title"><i class="fas fa-clipboard-check"></i> Recommandations d'Action</h2>
                            <div class="recommendations">
                                {self._generate_recommendations_html(kpi, analysis_results)}
                            </div>
                        </div>
                    </div>
                </div>

                <!-- Footer -->
                <div class="footer">
                    <p class="mb-1">© 2025 ONCF - Système de Monitoring Intelligent</p>
                    <p class="mb-0">Rapport généré automatiquement | Contact: monitoring@oncf.ma</p>
                </div>
            </div>

            <script src="https://cdn.jsdelivr.net/npm/bootstrap@5.2.3/dist/js/bootstrap.bundle.min.js"></script>
        </body>
        </html>
        """

        return html

    def _generate_recommendations_html(self, kpi, analysis_results):
        """Génère les recommandations HTML basées sur l'analyse"""
        recommendations = []

        if kpi.get('essieux_critiques', 0) > 0:
            recommendations.append(
                '<div class="recommendation-item"><strong class="text-danger">🔴 URGENT:</strong> '
                f'Arrêt immédiat et inspection requise pour {kpi.get("essieux_critiques")} essieu(x) en état critique.</div>'
            )

        if kpi.get('essieux_surveillance', 0) > 0:
            recommendations.append(
                '<div class="recommendation-item"><strong class="text-warning">🟠 MAINTENANCE:</strong> '
                f'Planifier une maintenance préventive pour {kpi.get("essieux_surveillance")} essieu(x) sous surveillance.</div>'
            )

        if kpi.get('temp_max', 0) > 90:
            recommendations.append(
                '<div class="recommendation-item"><strong class="text-warning">⚠️ TEMPÉRATURE:</strong> '
                f'Température maximale détectée: {kpi.get("temp_max", 0):.1f}°C. Vérifier le système de refroidissement.</div>'
            )

        if kpi.get('rul_moyen', 0) < 50:
            recommendations.append(
                '<div class="recommendation-item"><strong class="text-info">⏱️ DURÉE DE VIE:</strong> '
                f'RUL moyen faible ({kpi.get("rul_moyen", 0):.0f}h). Prévoir un remplacement des composants usés.</div>'
            )

        if not recommendations:
            recommendations.append(
                '<div class="recommendation-item"><strong class="text-success">✅ SYSTÈME OK:</strong> '
                'Aucune action immédiate requise. Continuer la surveillance normale.</div>'
            )

        return '\n'.join(recommendations)

    def _save_all_outputs(self, fig_main, fig_alerts, fig_interactive, html_report):
        """Sauvegarde tous les outputs générés"""
        outputs = {}

        # Dashboard principal
        main_path = self.output_dir / f"dashboard_principal_{self.timestamp}.png"
        fig_main.savefig(main_path, dpi=150, bbox_inches='tight', facecolor='white')
        outputs['dashboard_principal'] = main_path

        # Dashboard alertes
        alerts_path = self.output_dir / f"dashboard_alertes_{self.timestamp}.png"
        fig_alerts.savefig(alerts_path, dpi=150, bbox_inches='tight', facecolor='white')
        outputs['dashboard_alertes'] = alerts_path

        # Dashboard interactif
        interactive_path = self.output_dir / f"dashboard_interactif_{self.timestamp}.html"
        fig_interactive.write_html(str(interactive_path))
        outputs['dashboard_interactif'] = interactive_path

        # Rapport HTML
        report_path = self.output_dir / f"rapport_executif_{self.timestamp}.html"
        with open(report_path, 'w', encoding='utf-8') as f:
            f.write(html_report)
        outputs['rapport_executif'] = report_path

        print("\n" + "=" * 60)
        print("📊 RAPPORTS GÉNÉRÉS AVEC SUCCÈS")
        print("=" * 60)
        for key, path in outputs.items():
            print(f"✓ {key}: {path.name}")
        print("=" * 60)

        return outputs


def calculate_extended_kpis(
        measurements: pd.DataFrame,
        analysis_results: pd.DataFrame,
        alerts: List[Dict]
) -> Dict[str, Any]:
    """Calcule les KPIs étendus pour le reporting"""

    kpi = {
        'total_essieux': 0,
        'essieux_ok': 0,
        'essieux_surveillance': 0,
        'essieux_critiques': 0,
        'temp_moyenne': 0,
        'temp_max': 0,
        'temp_std': 0,
        'nombre_alertes': len(alerts),
        'rul_moyen': 0,
        'pct_ok': 0,
        'pct_surveillance': 0,
        'pct_critique': 0
    }

    if not analysis_results.empty:
        kpi['total_essieux'] = len(analysis_results)

        if 'etat_seuil' in analysis_results.columns:
            kpi['essieux_ok'] = int((analysis_results['etat_seuil'] == 'OK').sum())
            kpi['essieux_surveillance'] = int((analysis_results['etat_seuil'] == 'SURVEILLANCE').sum())
            kpi['essieux_critiques'] = int((analysis_results['etat_seuil'] == 'CRITIQUE').sum())

            # Pourcentages
            if kpi['total_essieux'] > 0:
                kpi['pct_ok'] = (kpi['essieux_ok'] / kpi['total_essieux']) * 100
                kpi['pct_surveillance'] = (kpi['essieux_surveillance'] / kpi['total_essieux']) * 100
                kpi['pct_critique'] = (kpi['essieux_critiques'] / kpi['total_essieux']) * 100

        if 'temp_actuelle' in analysis_results.columns:
            kpi['temp_moyenne'] = float(analysis_results['temp_actuelle'].mean())
            kpi['temp_max'] = float(analysis_results['temp_actuelle'].max())
            kpi['temp_std'] = float(analysis_results['temp_actuelle'].std())

        if 'rul_hours' in analysis_results.columns:
            kpi['rul_moyen'] = float(analysis_results['rul_hours'].mean())

    elif not measurements.empty:
        # Fallback sur measurements si pas d'analysis_results
        kpi['total_essieux'] = measurements['essieu'].nunique()
        kpi['temp_moyenne'] = float(measurements['temp_essieu'].mean())
        kpi['temp_max'] = float(measurements['temp_essieu'].max())
        kpi['temp_std'] = float(measurements['temp_essieu'].std())

    return kpi