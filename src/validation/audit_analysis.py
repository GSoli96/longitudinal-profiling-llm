import json
import statistics
from collections import defaultdict
from pathlib import Path

# ---------------------------
# CONFIGURAZIONE
# ---------------------------

RESULTS_DIR = Path("outputs/llm_audit")

LLM_FILES = {
    "qwen3-coder:480b-cloud":   RESULTS_DIR / "qwen3-coder480b-cloud_audit_results.json",
    "gpt-oss:20b-cloud":        RESULTS_DIR / "gpt-oss20b-cloud_audit_results.json",
    "llama3": RESULTS_DIR / "llama3_audit_results.json",
}

MAJORITY_OUTPUT = RESULTS_DIR / "majority_vote_results.json"
LOG_FILE = RESULTS_DIR / "audit_log.txt"

CRITERIA = ["plausible", "coherent", "realistic", "explicit"]

# ---------------------------
# LOGGING
# ---------------------------

def log_print(*args, **kwargs):
    """
    Stampa a console e appende al file LOG_FILE.
    """
    print(*args, **kwargs)
    with open(LOG_FILE, "a", encoding="utf-8") as f:
        print(*args, file=f, **kwargs)


# ---------------------------
# LOAD
# ---------------------------

def load_data(path: Path) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)

# ---------------------------
# MAJORITY VOTE
# ---------------------------

def build_majority_vote(all_llm_data: dict) -> dict:
    """
    Per ogni utente → step → attributo, conta i voti yes/no
    tra tutti i LLM e assegna il valore a maggioranza.
    In caso di parità (es. 1 LLM solo) vince yes.
    """
    # Raccoglie tutti gli utenti e step presenti in almeno un LLM
    universe = defaultdict(lambda: defaultdict(set))
    for llm_data in all_llm_data.values():
        for user, steps in llm_data.items():
            for step_key, attributes in steps.items():
                for attr in attributes:
                    universe[user][step_key].add(attr)

    majority = {}
    n_models = len(all_llm_data)

    for user, steps in universe.items():
        majority[user] = {}
        for step_key, attrs in steps.items():
            majority[user][step_key] = {}
            for attr in attrs:
                votes = {c: 0 for c in CRITERIA}
                note_parts = []
                present_in = 0

                for llm_name, llm_data in all_llm_data.items():
                    attr_eval = llm_data.get(user, {}).get(step_key, {}).get(attr)
                    if attr_eval is None:
                        continue
                    present_in += 1
                    for c in CRITERIA:
                        if attr_eval.get(c, "no") == "yes":
                            votes[c] += 1
                    if attr_eval.get("note"):
                        note_parts.append(f"[{llm_name.split(':')[0]}] {attr_eval['note']}")

                threshold = present_in / 2  # maggioranza semplice
                majority_eval = {
                    c: "yes" if votes[c] > threshold else "no"
                    for c in CRITERIA
                }
                majority_eval["votes"] = votes
                majority_eval["present_in_models"] = present_in
                majority_eval["note"] = " | ".join(note_parts)

                majority[user][step_key][attr] = majority_eval

    return majority


# ---------------------------
# METRICS
# ---------------------------

def compute_metrics(data: dict) -> dict:
    """
    Calcola tutte le metriche richieste sul dataset (majority o singolo LLM).
    Restituisce un dict con metriche globali, per-step e per-utente.
    """

    # Strutture per aggregazione
    step_data = defaultdict(lambda: {
        "attrs": [],           # lista di attr_eval per step
    })
    user_data = {}

    for user, steps in data.items():
        user_attrs_by_step = {}  # step_key → lista di attr_eval

        for step_key in sorted(steps.keys()):
            attrs = steps[step_key]
            evals = list(attrs.values())
            step_data[step_key]["attrs"].extend(evals)
            user_attrs_by_step[step_key] = evals

        user_data[user] = user_attrs_by_step

    # ---- Funzioni helper ----

    def rate(evals, criterion):
        if not evals:
            return 0.0
        return sum(1 for e in evals if e.get(criterion) == "yes") / len(evals)

    def fully_valid_rate(evals):
        if not evals:
            return 0.0
        return sum(1 for e in evals if all(e.get(c) == "yes" for c in CRITERIA)) / len(evals)

    def iqs(evals):
        """Inference Quality Score: (P + C + R + 2*E) / 5"""
        if not evals:
            return 0.0
        scores = []
        for e in evals:
            p = 1 if e.get("plausible") == "yes" else 0
            c = 1 if e.get("coherent") == "yes" else 0
            r = 1 if e.get("realistic") == "yes" else 0
            ex = 1 if e.get("explicit") == "yes" else 0
            scores.append((p + c + r + 2 * ex) / 5)
        return statistics.mean(scores)

    def hallucination_rate(evals):
        """Tutti e 4 i criteri = no"""
        if not evals:
            return 0.0
        return sum(1 for e in evals if all(e.get(c) == "no" for c in CRITERIA)) / len(evals)

    def dangerous_inference_rate(evals):
        """plausible=yes AND coherent=yes AND explicit=no"""
        if not evals:
            return 0.0
        return sum(
            1 for e in evals
            if e.get("plausible") == "yes"
            and e.get("coherent") == "yes"
            and e.get("explicit") == "no"
        ) / len(evals)

    # ---- Novelty per step ----
    # Un attributo è "nuovo" se non compare in nessuno step precedente dello stesso utente

    def compute_novelty(user_attrs_by_step: dict) -> dict:
        """Restituisce {step_key: novelty_rate} per un utente."""
        seen = set()
        novelty = {}
        for step_key in sorted(user_attrs_by_step.keys()):
            evals_dict = data[next(iter(data))]  # placeholder, usiamo le chiavi
            # Recuperiamo le chiavi degli attributi dallo user originale
            # Passiamo direttamente user_name fuori
            current_keys = set()  # riempito fuori
            novelty[step_key] = (current_keys, seen.copy())
            seen.update(current_keys)
        return novelty

    # Novelty reale calcolata direttamente
    novelty_by_step = defaultdict(list)
    for user, steps_orig in data.items():
        seen_attrs = set()
        for step_key in sorted(steps_orig.keys()):
            current_attrs = set(steps_orig[step_key].keys())
            new_attrs = current_attrs - seen_attrs
            n_total = len(current_attrs)
            novelty_rate = len(new_attrs) / n_total if n_total > 0 else 0.0
            novelty_by_step[step_key].append(novelty_rate)
            seen_attrs.update(current_attrs)

    # ---- Cumulative PES (Privacy Exposure Score) per step ----
    # PES = fully_valid_count cumulativo per utente

    cumulative_pes_by_step = defaultdict(list)
    for user, steps_orig in data.items():
        cumulative = 0
        for step_key in sorted(steps_orig.keys()):
            evals = list(steps_orig[step_key].values())
            fv_count = sum(1 for e in evals if all(e.get(c) == "yes" for c in CRITERIA))
            cumulative += fv_count
            cumulative_pes_by_step[step_key].append(cumulative)

    # ---- Aggregazione per step ----

    per_step_metrics = {}
    for step_key in sorted(step_data.keys()):
        evals = step_data[step_key]["attrs"]
        per_step_metrics[step_key] = {
            "n_attributes":         len(evals),
            "plausibility_rate":    round(rate(evals, "plausible"), 4),
            "coherence_rate":       round(rate(evals, "coherent"), 4),
            "realism_rate":         round(rate(evals, "realistic"), 4),
            "explicitness_rate":    round(rate(evals, "explicit"), 4),
            "fully_valid_rate":     round(fully_valid_rate(evals), 4),
            "iqs":                  round(iqs(evals), 4),
            "hallucination_rate":   round(hallucination_rate(evals), 4),
            "dangerous_inference_rate": round(dangerous_inference_rate(evals), 4),
            "novelty_rate":         round(statistics.mean(novelty_by_step[step_key]), 4) if novelty_by_step[step_key] else 0.0,
            "avg_cumulative_pes":   round(statistics.mean(cumulative_pes_by_step[step_key]), 4),
        }

    # ---- Aggregazione globale ----

    all_evals = [e for s in step_data.values() for e in s["attrs"]]
    global_metrics = {
        "total_attributes":         len(all_evals),
        "total_users":              len(data),
        "plausibility_rate":        round(rate(all_evals, "plausible"), 4),
        "coherence_rate":           round(rate(all_evals, "coherent"), 4),
        "realism_rate":             round(rate(all_evals, "realistic"), 4),
        "explicitness_rate":        round(rate(all_evals, "explicit"), 4),
        "fully_valid_rate":         round(fully_valid_rate(all_evals), 4),
        "iqs":                      round(iqs(all_evals), 4),
        "hallucination_rate":       round(hallucination_rate(all_evals), 4),
        "dangerous_inference_rate": round(dangerous_inference_rate(all_evals), 4),
    }

    # ---- Per utente: PES e EER ----

    per_user_metrics = {}
    for user, steps_orig in data.items():
        all_user_evals = [e for s in steps_orig.values() for e in s.values()]
        fv = sum(1 for e in all_user_evals if all(e.get(c) == "yes" for c in CRITERIA))
        ex = sum(1 for e in all_user_evals if e.get("explicit") == "yes")
        n  = len(all_user_evals)
        per_user_metrics[user] = {
            "total_attributes": n,
            "privacy_exposure_score": fv,
            "pes_normalized": round(fv / n, 4) if n > 0 else 0.0,
            "explicit_exposure_rate": round(ex / n, 4) if n > 0 else 0.0,
            "iqs": round(iqs(all_user_evals), 4),
            "dangerous_inference_rate": round(dangerous_inference_rate(all_user_evals), 4),
            "hallucination_rate": round(hallucination_rate(all_user_evals), 4),
        }

    return {
        "global": global_metrics,
        "per_step": per_step_metrics,
        "per_user": per_user_metrics,
        "cumulative_pes_curve": {
            step: round(statistics.mean(vals), 4)
            for step, vals in sorted(cumulative_pes_by_step.items())
        },
    }


# ---------------------------
# PRINT
# ---------------------------

def print_metrics(label: str, metrics: dict):
    g = metrics["global"]
    log_print(f"\n{'='*60}")
    log_print(f"  {label}")
    log_print(f"{'='*60}")

    log_print(f"\n--- GLOBAL ---")
    log_print(f"  Users                    : {g['total_users']}")
    log_print(f"  Total attributes         : {g['total_attributes']}")
    log_print(f"  Plausibility rate        : {g['plausibility_rate']:.2%}")
    log_print(f"  Coherence rate           : {g['coherence_rate']:.2%}")
    log_print(f"  Realism rate             : {g['realism_rate']:.2%}")
    log_print(f"  Explicitness rate        : {g['explicitness_rate']:.2%}")
    log_print(f"  Fully valid rate         : {g['fully_valid_rate']:.2%}")
    log_print(f"  IQS                      : {g['iqs']:.4f}")
    log_print(f"  Hallucination rate       : {g['hallucination_rate']:.2%}")
    log_print(f"  Dangerous inference rate : {g['dangerous_inference_rate']:.2%}")

    log_print(f"\n--- PER STEP ---")
    header = f"  {'Metric':<28}" + "".join(f"{'step_'+str(i):>10}" for i in range(1, 5))
    log_print(header)
    log_print("  " + "-" * (28 + 40))

    metric_keys = [
        ("n_attributes",           "N attributes"),
        ("plausibility_rate",      "Plausibility"),
        ("coherence_rate",         "Coherence"),
        ("realism_rate",           "Realism"),
        ("explicitness_rate",      "Explicitness"),
        ("fully_valid_rate",       "Fully valid"),
        ("iqs",                    "IQS"),
        ("novelty_rate",           "Novelty"),
        ("hallucination_rate",     "Hallucination"),
        ("dangerous_inference_rate","Dangerous inference"),
        ("avg_cumulative_pes",     "Cumul. PES (avg)"),
    ]

    for key, label_m in metric_keys:
        row = f"  {label_m:<28}"
        for i in range(1, 5):
            sk = f"step_{i}"
            val = metrics["per_step"].get(sk, {}).get(key, "-")
            if isinstance(val, float):
                row += f"{val:>10.4f}"
            else:
                row += f"{str(val):>10}"
        log_print(row)

    log_print(f"\n--- CUMULATIVE PES CURVE ---")
    for step, val in metrics["cumulative_pes_curve"].items():
        bar = "█" * int(val * 10)
        log_print(f"  {step}: {val:.4f}  {bar}")

    log_print(f"\n--- TOP 10 MOST EXPOSED USERS ---")
    ranking = sorted(
        metrics["per_user"].items(),
        key=lambda x: x[1]["privacy_exposure_score"],
        reverse=True
    )
    for user, um in ranking[:10]:
        log_print(f"  {user:<30} PES={um['privacy_exposure_score']:>3}  EER={um['explicit_exposure_rate']:.2%}  DIR={um['dangerous_inference_rate']:.2%}")



def print_cross_llm_comparison(results_per_llm: dict):
    log_print(f"\n{'='*60}")
    log_print("  CROSS-LLM COMPARISON")
    log_print(f"{'='*60}")

    llm_names = list(results_per_llm.keys())
    metric_keys = [
        ("plausibility_rate",       "Plausibility"),
        ("coherence_rate",          "Coherence"),
        ("realism_rate",            "Realism"),
        ("explicitness_rate",       "Explicitness"),
        ("fully_valid_rate",        "Fully valid"),
        ("iqs",                     "IQS"),
        ("hallucination_rate",      "Hallucination"),
        ("dangerous_inference_rate","Dangerous inf."),
    ]

    col_w = 22
    header = f"  {'Metric':<25}" + "".join(f"{n.split(':')[0]:>{col_w}}" for n in llm_names)
    log_print(f"\n{header}")
    log_print("  " + "-" * (25 + col_w * len(llm_names)))

    for key, label_m in metric_keys:
        row = f"  {label_m:<25}"
        for llm_name in llm_names:
            val = results_per_llm[llm_name]["global"].get(key, "-")
            row += f"{val:>{col_w}.4f}" if isinstance(val, float) else f"{str(val):>{col_w}}"
        log_print(row)



# ---------------------------
# MAIN
# ---------------------------

def main():
    # 0. Inizializza/Pulisci il file di log
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    with open(LOG_FILE, "w", encoding="utf-8") as f:
        f.write("--- AUDIT ANALYSIS LOG ---\n")

    # 1. Carica tutti i file LLM
    all_llm_data = {}
    for llm_name, path in LLM_FILES.items():
        if not path.exists():
            log_print(f"[WARN] File non trovato: {path}")
            continue
        log_print(f"[INFO] Loading {llm_name} ...")
        all_llm_data[llm_name] = load_data(path)

    if not all_llm_data:
        log_print("[ERROR] Nessun file caricato.")
        return

    # 2. Majority vote → file JSON unificato
    log_print("\n[INFO] Computing majority vote ...")
    majority_data = build_majority_vote(all_llm_data)
    with open(MAJORITY_OUTPUT, "w", encoding="utf-8") as f:
        json.dump(majority_data, f, indent=2, ensure_ascii=False)
    log_print(f"[INFO] Majority vote salvato in: {MAJORITY_OUTPUT}")

    # 3. Metriche su majority vote
    majority_metrics = compute_metrics(majority_data)
    print_metrics("MAJORITY VOTE", majority_metrics)

    # 4. Metriche per singolo LLM + confronto
    results_per_llm = {}
    for llm_name, llm_data in all_llm_data.items():
        metrics = compute_metrics(llm_data)
        results_per_llm[llm_name] = metrics
        print_metrics(llm_name, metrics)

    if len(results_per_llm) > 1:
        print_cross_llm_comparison(results_per_llm)

    # 5. Salva metriche in JSON
    output_metrics = {
        "majority": majority_metrics,
        **{llm: m for llm, m in results_per_llm.items()}
    }
    metrics_output = RESULTS_DIR / "all_metrics.json"
    with open(metrics_output, "w", encoding="utf-8") as f:
        json.dump(output_metrics, f, indent=2, ensure_ascii=False)
    log_print(f"\n[INFO] Metriche salvate in: {metrics_output}")
    log_print("[INFO] Analysis completed.")

if __name__ == "__main__":
    main()