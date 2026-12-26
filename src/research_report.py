"""Automatic Markdown research report and skeptical discovery alert generator."""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from src.config import resolve_safe_path


def _load_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        data = json.load(handle)
    if not isinstance(data, dict):
        raise ValueError(f"Expected JSON object in {path}.")
    return data


def _fmt_float(val: Any, digits: int = 4) -> str:
    if val is None:
        return "N/A"
    return f"{float(val):.{digits}f}"


def generate_reports(
    anomaly_results_path: str | Path,
    reports_dir: str | Path = "reports",
    baseline_history_path: str | Path | None = None,
    vae_history_path: str | Path | None = None,
) -> dict[str, Path]:
    """Write ``RESEARCH_REPORT.md`` and, if triggered, ``DISCOVERY_ALERT.md``."""
    res_path = resolve_safe_path(anomaly_results_path)
    out_dir = resolve_safe_path(reports_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    res = _load_json(res_path)
    base_hist = _load_json(resolve_safe_path(baseline_history_path)) if baseline_history_path else None
    vae_hist = _load_json(resolve_safe_path(vae_history_path)) if vae_history_path else None

    timestamp = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    is_synthetic = bool(res.get("is_synthetic", False))
    mode_banner = (
        "> **AVISO DE VALIDAÇÃO:** Execução realizada em dados **SINTÉTICOS** "
        "(`source=synthetic`). Nenhum resultado abaixo constitui descoberta física real no LIGO."
        if is_synthetic
        else "> **MODO DE PESQUISA:** Execução em dados públicos do *Gravity Spy* (Zenodo 1486046)."
    )

    lines: list[str] = [
        "# Gravity Spy — Relatório Científico Automatizado",
        "",
        f"**Gerado em:** {timestamp}  ",
        f"**Fonte de dados:** `{res.get('source', 'unknown')}`  ",
        f"**Backend de clustering:** `{res.get('cluster_backend', 'unknown')}`",
        "",
        mode_banner,
        "",
        "## 1. Integridade do Dataset & Anti-Leakage",
        "",
    ]

    leak = res.get("leakage_report", {})
    lines.extend(
        [
            f"- Verificação de *data leakage*: **{'APROVADA' if leak.get('passed') else 'PENDENTE'}**",
            f"- Janela temporal mínima exigida entre splits (mesmo IFO): `{leak.get('min_time_gap_sec_required')}` s",
            f"- Menor distância temporal observada entre splits: `{_fmt_float(leak.get('min_cross_split_gap_sec'), 3)}` s",
            f"- Contagem por split: `{leak.get('split_counts')}`",
            "",
        ]
    )

    if base_hist is not None:
        raw_m = base_hist.get("test_metrics_uncalibrated", {})
        cal_m = base_hist.get("test_metrics_calibrated", {})
        lines.extend(
            [
                "## 2. Classificação Supervisionada (Baseline)",
                "",
                f"- Run: `{base_hist.get('run_name')}` | Melhor época: `{base_hist.get('best_epoch')}` | Temperatura calibrada: `{_fmt_float(base_hist.get('temperature'), 3)}`",
                "",
                "| Métrica (Teste) | Não Calibrado | Calibrado (Temp. Scaling) |",
                "| :--- | :---: | :---: |",
                f"| PR-AUC Macro | {_fmt_float(raw_m.get('pr_auc_macro'))} | {_fmt_float(cal_m.get('pr_auc_macro'))} |",
                f"| F1 Macro | {_fmt_float(raw_m.get('f1_macro'))} | {_fmt_float(cal_m.get('f1_macro'))} |",
                f"| Acurácia | {_fmt_float(raw_m.get('accuracy'))} | {_fmt_float(cal_m.get('accuracy'))} |",
                f"| ECE (Erro de Calibração) | {_fmt_float(raw_m.get('ece'))} | {_fmt_float(cal_m.get('ece'))} |",
                "",
            ]
        )

    if vae_hist is not None:
        last_rec = (vae_hist.get("history") or [{}])[-1]
        lines.extend(
            [
                "## 3. Modelagem Latente (β-VAE)",
                "",
                f"- Run: `{vae_hist.get('run_name')}` | Melhor época: `{vae_hist.get('best_epoch')}`",
                f"- Melhor erro de reconstrução (val): `{_fmt_float(vae_hist.get('best_val_recon'), 5)}`",
                f"- Divergência KL (última época): `{_fmt_float(last_rec.get('kl_loss'), 4)}` (raw: `{_fmt_float(last_rec.get('kl_raw'), 2)}`)",
                f"- Unidades latentes ativas (última época): `{last_rec.get('active_units', 'N/A')}`",
                "",
            ]
        )

    sep = res.get("anomaly_score_separation", {})
    lines.extend(
        [
            "## 4. Detecção de Anomalias & Clustering (UMAP + HDBSCAN)",
            "",
            f"- Amostras avaliadas (val + test): `{res.get('num_evaluated')}`",
            f"- Modo de erro de reconstrução: `{res.get('score_mode', 'raw_mse')}`",
            f"- Clusters encontrados: `{res.get('num_clusters')}` | Pontos de ruído (`-1`): `{res.get('num_noise_points')}`",
            f"- Silhouette score global: `{_fmt_float(res.get('silhouette_score'))}`",
            f"- Limiar de reconstrução (`p{res.get('recon_percentile_trigger')}`): `{_fmt_float(res.get('recon_cutoff'), 6)}`",
            f"- Gatilhos extremos (recon + entropia/densidade): `{res.get('num_extreme_triggers')}`",
            f"- Separação média de score (anômalas − base): `{_fmt_float(sep.get('mean_diff'), 3)}` (IC 95%: `{sep.get('ci95')}`)",
            f"- Gatilho de descoberta disparado: **`{res.get('discovery_triggered')}`**",
            "",
        ]
    )

    abl = res.get("ablation_extremely_loud")
    if isinstance(abl, dict):
        lines.extend(
            [
                "### Ablação: MSE Bruto vs. Erro Normalizado por Morfologia",
                "",
                "| Métrica (`top 10%` anomalias) | Taxa Base | MSE Bruto | Morfologia (nMSE + Grad) | Redução Relativa |",
                "| :--- | :---: | :---: | :---: | :---: |",
                f"| Fração `{abl.get('target_class')}` | {_fmt_float(abl.get('base_rate'), 3)} | "
                f"{_fmt_float(abl.get('raw_mse_fraction'), 3)} | {_fmt_float(abl.get('morphology_fraction'), 3)} | "
                f"{_fmt_float(abl.get('relative_reduction_pct'), 1)}% |",
                "",
            ]
        )

    o3b = res.get("o3b_analysis")
    ens_m = res.get("ensemble_test_metrics")
    if isinstance(ens_m, dict):
        lines.extend(
            [
                "### Ensemble Multi-Visão (Teste O1/O2 Held-Out)",
                "",
                f"- Membros: `{ens_m.get('members')}`",
                f"- **Acurácia:** `{_fmt_float(ens_m.get('accuracy'))}` | **F1 Macro:** `{_fmt_float(ens_m.get('f1_macro'))}` | **PR-AUC Macro:** `{_fmt_float(ens_m.get('pr_auc_macro'))}` | **ECE:** `{_fmt_float(ens_m.get('ece'))}`",
                "",
            ]
        )

    if isinstance(o3b, dict):
        lines.extend(
            [
                "## 5. Benchmark Cego Inter-Campanha: LIGO H1 O3b (`Zenodo 5649212`)",
                "",
                f"- Amostras O3b avaliadas: `{o3b.get('num_evaluated')}` | Views: `{o3b.get('views')}` | Alinhamento HDF5↔PNG: `{o3b.get('align_to_hdf5')}`",
                f"- Clusters HDBSCAN em O3b: `{o3b.get('num_clusters')}` | Silhouette: `{_fmt_float(o3b.get('silhouette_score'))}`",
                "",
                "### Benchmark OOD Completo (`Fast_Scattering` & `Blip_Low_Frequency` vs. Classes O1/O2)",
                "",
                "| Método OOD (cego, ajustado apenas em O1/O2) | AUROC (IC 95%) | PR-AUC | FPR@95%TPR | AUROC `Fast_Scattering` | AUROC `Blip_Low_Freq` |",
                "| :--- | :---: | :---: | :---: | :---: | :---: |",
            ]
        )
        fast_m = o3b.get("per_class_novelty_fast_scattering", {})
        blf_m = o3b.get("per_class_novelty_blip_low_freq", {})
        for sname, sm in o3b.get("positive_control_novelty_metrics", {}).items():
            ci = sm.get("auroc_ci95")
            ci_str = f"[{ci[0]:.3f}, {ci[1]:.3f}]" if isinstance(ci, list) and len(ci) == 2 else ""
            f_auc = _fmt_float((fast_m.get(sname) or {}).get("auroc"))
            b_auc = _fmt_float((blf_m.get(sname) or {}).get("auroc"))
            fpr95 = _fmt_float(sm.get("fpr_at_95_tpr"))
            lines.append(
                f"| `{sname}` | {_fmt_float(sm.get('auroc'))} {ci_str} | {_fmt_float(sm.get('pr_auc'))} | {fpr95} | {f_auc} | {b_auc} |"
            )

        attn_o3 = o3b.get("attention_profiles_o3b", {})
        if attn_o3:
            lines.extend(
                [
                    "",
                    "### Perfis de Atenção Multi-Escala (Gated Attention: `0.5s | 1.0s | 2.0s | 4.0s`)",
                    "",
                    "| Subgrupo O3b | `0.5 s` | `1.0 s` | `2.0 s` | `4.0 s` |",
                    "| :--- | :---: | :---: | :---: | :---: |",
                ]
            )
            for gname, ws in attn_o3.items():
                if len(ws) == 4:
                    lines.append(
                        f"| `{gname}` | {ws[0]:.3f} | {ws[1]:.3f} | {ws[2]:.3f} | {ws[3]:.3f} |"
                    )

        lines.extend(
            [
                "",
                "### Resumo por Subgrupo O3b",
                "",
                "| Subgrupo O3b | N | Score Primário | ViM (med) | Mahalanobis VAE | Entropia (med) | SNR (med) | `f_peak` (Hz) | `Q` |",
                "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
            ]
        )
        for gname, gs in o3b.get("group_summary", {}).items():
            lines.append(
                f"| `{gname}` | {gs.get('count')} | {_fmt_float(gs.get('mean_primary_score'), 2)} | "
                f"{_fmt_float(gs.get('median_vim'), 2)} | {_fmt_float(gs.get('median_vae_mahal'), 2)} | "
                f"{_fmt_float(gs.get('median_entropy'), 3)} | {_fmt_float(gs.get('mean_snr'), 1)} | "
                f"{_fmt_float(gs.get('mean_peak_freq'), 1)} | {_fmt_float(gs.get('mean_q_value'), 1)} |"
            )

        lines.extend(
            [
                "",
                "### Top Candidatos Anômalos em O3b (para inspeção no Gravity Spy Talk)",
                "",
                "| `gravityspy_id` | Grupo O3b | `ml_label` (Catálogo O3b) | Conf. | Score | ViM | Cross-JSD | Entropia | `f_peak` (Hz) | Duração (s) |",
                "| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
            ]
        )
        for s in o3b.get("top_anomalous_o3b", [])[:12]:
            lines.append(
                f"| `{s['gravityspy_id']}` | `{s['o3_group']}` | `{s['ml_label']}` | "
                f"{_fmt_float(s.get('ml_confidence'), 2)} | {_fmt_float(s.get('composite_score'), 2)} | "
                f"{_fmt_float(s.get('vim'), 2)} | {_fmt_float(s.get('cross_jsd'), 2)} | "
                f"{_fmt_float(s.get('entropy'), 3)} | {_fmt_float(s.get('peak_frequency'), 1)} | {_fmt_float(s.get('duration'), 3)} |"
            )
        lines.append("")

    err = res.get("error_analysis", {})
    if err.get("classifier_loaded"):
        sec_num = 6 if isinstance(o3b, dict) else 5
        lines.extend(
            [
                f"## {sec_num}. Análise de Erro do Classificador",
                "",
                f"- Erros no conjunto avaliado: `{err.get('num_errors')}` (taxa: `{_fmt_float(err.get('error_rate'), 3)}`)",
                f"- Taxa de erro em alta entropia: `{_fmt_float(err.get('high_entropy_error_rate'), 3)}`",
                "",
            ]
        )
        top_conf = err.get("top_confusions", [])
        if top_conf:
            lines.append("| Par de Confusão (Real -> Predito) | Contagem |")
            lines.append("| :--- | :---: |")
            for item in top_conf:
                lines.append(f"| `{item['pair']}` | {item['count']} |")
            lines.append("")

    report_path = out_dir / "RESEARCH_REPORT.md"
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    written = {"research_report": report_path}

    if bool(res.get("discovery_triggered", False)):
        alert_tag = (
            "[SYNTHETIC_VALIDATION_ONLY]" if is_synthetic else "[CANDIDATO A NOVA CLASSE / OOD]"
        )
        alert_lines: list[str] = [
            f"# DISCOVERY ALERT {alert_tag}",
            "",
            f"**Gerado em:** {timestamp} | **Fonte:** `{res.get('source')}`",
            "",
        ]
        if is_synthetic:
            alert_lines.extend(
                [
                    "> **NOTA CÉTICA:** Este alerta foi gerado sobre **dados sintéticos** apenas "
                    "para validar o gatilho computacional do pipeline. **Não representa anomalia real do LIGO.**",
                    "",
                ]
            )

        alert_lines.extend(
            [
                "## 1. Evidência Estatística",
                "",
                f"- Clusters candidatos: `{len(res.get('candidate_clusters', []))}`",
                f"- Gatilhos extremos (`recon >= p{res.get('recon_percentile_trigger')}`): `{res.get('num_extreme_triggers')}`",
                f"- Silhouette score global: `{_fmt_float(res.get('silhouette_score'))}`",
                f"- Diferença média de score (IC 95% bootstrap): `{_fmt_float(sep.get('mean_diff'), 3)}` (`{sep.get('ci95')}`)",
                "",
                "## 2. Hipótese Física (Bandas de Frequência, Duração e SNR)",
                "",
                "| Parâmetro Físico | Mediana Anômalas | Mediana Base | Dif. Média | IC 95% | p-value (Mann-Whitney U) |",
                "| :--- | :---: | :---: | :---: | :---: | :---: |",
            ]
        )

        for param, st in res.get("physical_stats", {}).items():
            ci = [round(float(v), 3) for v in st.get("ci95", [0.0, 0.0])]
            alert_lines.append(
                f"| `{param}` | {_fmt_float(st.get('anomaly_median'), 2)} | "
                f"{_fmt_float(st.get('baseline_median'), 2)} | {_fmt_float(st.get('mean_diff'), 2)} | "
                f"{ci} | {st.get('p_value', 1.0):.3e} |"
            )

        alert_lines.extend(
            [
                "",
                "## 3. Amostras Anômalas Prioritárias",
                "",
                "| `gravityspy_id` | IFO | `event_time` | Classe Original | Cluster | Score | Recon | Mahalanobis | `f_peak` (Hz) | Duração (s) |",
                "| :--- | :---: | :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
            ]
        )
        for sample in res.get("top_anomalous_samples", [])[:15]:
            alert_lines.append(
                f"| `{sample['gravityspy_id']}` | {sample['ifo']} | {sample['event_time']:.2f} | "
                f"{sample['label']} | {sample['cluster_id']} | {_fmt_float(sample['anomaly_score'], 2)} | "
                f"{_fmt_float(sample['recon_error'], 5)} | {_fmt_float(sample['mahalanobis'], 2)} | "
                f"{_fmt_float(sample.get('peak_frequency'), 1)} | {_fmt_float(sample.get('duration'), 3)} |"
            )

        alert_lines.extend(
            [
                "",
                "## 4. Avaliação Cética: Causas Instrumentais vs. Falsos Positivos",
                "",
                "- [ ] Verificar se o alto erro de reconstrução resulta de recorte/rescaling (`crop_box`) ou saturação de pixel no espectrograma.",
                "- [ ] Checar se o cluster corresponde apenas a uma sub-morfologia rara já conhecida (ex.: *Blip* de alta energia ou *Scattered Light* múltiplo).",
                "- [ ] Inspecionar correlação com canais auxiliares (sísmicos, acústicos, magnéticos, controle de suspensão).",
                "- [ ] Conferir se as amostras estão concentradas em um único `event_time`/turno de operação (ex.: manutenção ou tempestade local).",
                "",
                "## 5. Próximos Passos de Validação Científica",
                "",
                "1. Pesquisar os `gravityspy_id`s no fórum **Gravity Spy Talk (Zooniverse)** para verificar discussões prévias de voluntários e especialistas do LIGO.",
                "2. Inspecionar os 4 tempos de janela *Omega-scan* (`0.5s`, `1.0s`, `2.0s`, `4.0s`) para confirmar morfologia temporal completa.",
                "3. Re-treinar o β-VAE com semente diferente e conjunto completo (`trainingsetv1d1.h5`) para testar estabilidade do cluster.",
                "4. Executar teste de veto em canais auxiliares antes de propor nova subclasse.",
                "",
            ]
        )

        alert_path = out_dir / "DISCOVERY_ALERT.md"
        alert_path.write_text("\n".join(alert_lines) + "\n", encoding="utf-8")
        written["discovery_alert"] = alert_path
        print(f"[REPORT] Discovery alert written to {alert_path}")

    print(f"[REPORT] Research report written to {report_path}")
    return written


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate Gravity Spy scientific Markdown reports.")
    parser.add_argument("--results", required=True, help="Path to anomaly_results.json.")
    parser.add_argument("--reports-dir", default="reports", help="Output directory for reports.")
    parser.add_argument("--baseline-history", default=None, help="Optional baseline history.json.")
    parser.add_argument("--vae-history", default=None, help="Optional VAE history.json.")
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    generate_reports(
        anomaly_results_path=args.results,
        reports_dir=args.reports_dir,
        baseline_history_path=args.baseline_history,
        vae_history_path=args.vae_history,
    )


if __name__ == "__main__":
    main()
