#!/usr/bin/env python3
"""
Error Taxonomy Analysis for LogiMed-RoB
Generates LaTeX tables for systematic error decomposition.
"""
import json, os, glob
from pathlib import Path

DATA_DIR = Path(__file__).parent.parent / "data"
MODELS = [
    ("openai_gpt-5.1", "GPT 5.1"),
    ("anthropic_claude-sonnet-4.5", "Claude Sonnet 4.5"),
    ("google_gemini-3-flash-preview", "Gemini 3 Flash"),
    ("google_gemini-3.1-pro-preview", "Gemini 3.1 Pro"),
    ("deepseek_deepseek-v3.2", "DeepSeek V3.2"),
    ("meta-llama_llama-3.3-70b-instruct", "Llama 3.3 70B"),
    ("qwen_qwen3-32b", "Qwen3 32B"),
    ("meta-llama_llama-4-maverick", "Llama 4 Maverick"),
    ("Baichuan-M2", "Baichuan M2"),
    ("Baichuan-M3", "Baichuan M3"),
]
DOMAINS = ["intended_interventions", "missing_outcome_data", "measurement_outcome"]
DOMAIN_LABELS = ["D2", "D3", "D4"]
ALL_DOMAINS = ["randomisation_process", "intended_interventions", "missing_outcome_data",
               "measurement_outcome", "selection_reported_result"]
ALL_DOMAIN_LABELS = ["D1", "D2", "D3", "D4", "D5"]


def load_json(fname):
    with open(fname) as f:
        return json.load(f)


def extract_atomic_errors(model_dir):
    """E1: Atomic errors - incorrect signaling question answers per domain."""
    fpath = DATA_DIR / f"atomic_consistency_{model_dir}.json"
    if not fpath.exists():
        return None
    d = load_json(fpath)
    er = d["evaluation_results"]
    result = {}
    for domain in DOMAINS:
        if domain in er:
            info = er[domain]
            result[domain] = {
                "total": info["total_cases"],
                "correct": info["correct"],
                "incorrect": info["incorrect"],
                "car": info["car"]
            }
    # overall
    if "overall" in er:
        info = er["overall"]
        result["overall"] = {
            "total": info["total_cases"],
            "correct": info["correct"],
            "incorrect": info["incorrect"],
            "car": info["car"]
        }
    return result


def extract_domain_errors(model_dir):
    """E2: Domain errors - McNemar discordant pairs per domain."""
    fpath = DATA_DIR / f"domain_consistency_{model_dir}.json"
    if not fpath.exists():
        return None
    d = load_json(fpath)
    er = d["evaluation_results"]
    result = {}
    for domain in ALL_DOMAINS + ["overall"]:
        if domain in er:
            info = er[domain]
            lf = info["logical_fidelity"]
            la = info["logical_accuracy"]
            llm = info["llm_accuracy"]
            mc = info["mcnemar_test"]
            dp = mc["discordant_pairs"]
            result[domain] = {
                "total": info["total_cases"],
                "lf_correct": lf["correct"],
                "lf_accuracy": lf["accuracy"],
                "la_correct": la["correct"],
                "la_accuracy": la["accuracy"],
                "llm_correct": llm["correct"],
                "llm_accuracy": llm["accuracy"],
                "nc_sw": dp["b_nc_sw"],  # Neural Correct, Symbolic Wrong
                "nw_sc": dp["c_nw_sc"],  # Neural Wrong, Symbolic Correct
                "asymmetry": dp["asymmetry"],
                "mcnemar_p": mc["p_value"],
            }
    return result


def extract_aggregation_errors(model_dir):
    """E3: Aggregation errors - VR violations."""
    fpath = DATA_DIR / f"aggregation_consistency_{model_dir}.json"
    if not fpath.exists():
        return None
    d = load_json(fpath)
    er = d["evaluation_result"]
    return {
        "total": er["total_cases"],
        "correct": er["correct_matches"],
        "incorrect": er["incorrect_matches"],
        "vr": er["vr"],
        "kappa": er["cohen_kappa"]["value"],
    }


def extract_evidence_errors(model_dir):
    """E4: Evidential errors - BGR and RFR at tau=0.8."""
    summary_path = DATA_DIR / "evidence_strength" / model_dir / "summary.json"
    if not summary_path.exists():
        return None
    d = load_json(summary_path)
    jaccard = d.get("retrieval_metrics", {}).get("jaccard_mean", None)
    f1 = d.get("retrieval_metrics", {}).get("f1_mean", None)
    for t in d.get("all_tau_stats", []):
        if abs(t["tau"] - 0.8) < 0.01:
            return {
                "jaccard": jaccard,
                "f1": f1,
                "n_total": t["n_total"],
                "n_low": t["n_low"],   # Jaccard < tau
                "n_high": t["n_high"], # Jaccard >= tau
                "low_correct": t["low_correct"],   # E4a: blind guess
                "low_wrong": t["low_wrong"],
                "high_correct": t["high_correct"],
                "high_wrong": t["high_wrong"],     # E4b: reasoning failure
                "new_bgr": t["new_bgr"],
                "rfr": t["reasoning_error_rate"],
            }
    return None


def main():
    all_data = {}
    for model_dir, model_name in MODELS:
        atomic = extract_atomic_errors(model_dir)
        domain = extract_domain_errors(model_dir)
        aggregation = extract_aggregation_errors(model_dir)
        evidence = extract_evidence_errors(model_dir)
        if atomic and domain and aggregation and evidence:
            all_data[model_name] = {
                "atomic": atomic,
                "domain": domain,
                "aggregation": aggregation,
                "evidence": evidence,
            }
        else:
            print(f"WARNING: Incomplete data for {model_name} "
                  f"(atomic={atomic is not None}, domain={domain is not None}, "
                  f"agg={aggregation is not None}, evidence={evidence is not None})")

    # === Table 1: Error Taxonomy Summary ===
    print("\n" + "="*80)
    print("TABLE 1: Error Taxonomy (counts and percentages)")
    print("="*80)
    print(f"{'Model':<20} {'E1(Atomic)':>12} {'E2(Domain)':>14} {'E3(Agg)':>10} {'E4a(BGR)':>10} {'E4b(RFR)':>10}")
    print("-"*80)
    for m, d in all_data.items():
        # E1: total atomic incorrect (D2+D3+D4 only)
        e1_total = sum(d["atomic"][dom]["incorrect"] for dom in DOMAINS)
        e1_pct = e1_total / d["atomic"]["overall"]["total"] * 100

        # E2: McNemar discordant pairs across all 5 domains
        nc_sw_total = sum(d["domain"][dom]["nc_sw"] for dom in ALL_DOMAINS)
        nw_sc_total = sum(d["domain"][dom]["nw_sc"] for dom in ALL_DOMAINS)
        e2_total = nc_sw_total + nw_sc_total
        e2_pct = e2_total / d["domain"]["overall"]["total"] * 100

        # E3: aggregation errors
        e3_total = d["aggregation"]["incorrect"]
        e3_pct = e3_total / d["aggregation"]["total"] * 100

        # E4a: blind guess (correct but Jaccard < tau)
        e4a_pct = d["evidence"]["new_bgr"] * 100

        # E4b: reasoning failure (Jaccard >= tau but wrong)
        e4b_pct = d["evidence"]["rfr"] * 100

        print(f"{m:<20} {e1_total:>5} ({e1_pct:>4.1f}%) {e2_total:>5} ({e2_pct:>4.1f}%) {e3_total:>5} ({e3_pct:>4.1f}%) {e4a_pct:>9.1f}% {e4b_pct:>9.1f}%")

    # === Table 2: McNemar Discordant Pairs (Direction Analysis) ===
    print("\n" + "="*80)
    print("TABLE 2: McNemar Discordant Pairs per Domain (Nc,Sw | Nw,Sc)")
    print("="*80)
    header = f"{'Model':<20}"
    for dl in ALL_DOMAIN_LABELS:
        header += f" {dl:>12}"
    header += f" {'Overall':>12}"
    print(header)
    print("-"*100)
    for m, d in all_data.items():
        row = f"{m:<20}"
        for dom in ALL_DOMAINS:
            nc_sw = d["domain"][dom]["nc_sw"]
            nw_sc = d["domain"][dom]["nw_sc"]
            row += f" {nc_sw:>4}+{nw_sc:<4}  "
        ov = d["domain"]["overall"]
        row += f" {ov['nc_sw']:>4}+{ov['nw_sc']:<4}"
        print(row)

    # === Table 3: Stage Failure Localization ===
    print("\n" + "="*80)
    print("TABLE 3: Reasoning Stage Failure Rate (%)")
    print("="*80)
    print(f"{'Model':<20} {'Atomic':>10} {'Domain':>10} {'Aggreg':>10} {'Evid(BGR)':>12} {'Evid(RFR)':>12}")
    print("-"*80)
    for m, d in all_data.items():
        atomic_fail = (1 - d["atomic"]["overall"]["car"]) * 100
        domain_fail = (1 - d["domain"]["overall"]["lf_accuracy"]) * 100
        agg_fail = (1 - d["aggregation"]["vr"]) * 100
        bgr = d["evidence"]["new_bgr"] * 100
        rfr = d["evidence"]["rfr"] * 100
        print(f"{m:<20} {atomic_fail:>9.2f}% {domain_fail:>9.2f}% {agg_fail:>9.2f}% {bgr:>11.2f}% {rfr:>11.2f}%")

    # === Table 4: Domain-Specific Error Distribution ===
    print("\n" + "="*80)
    print("TABLE 4: Domain-Specific McNemar Asymmetry")
    print("="*80)
    header = f"{'Model':<20}"
    for dl in ALL_DOMAIN_LABELS:
        header += f" {dl:>10}"
    print(header)
    print("-"*80)
    for m, d in all_data.items():
        row = f"{m:<20}"
        for dom in ALL_DOMAINS:
            asym = d["domain"][dom]["asymmetry"]
            row += f" {asym:>+9d} "
        print(row)

    # === Generate LaTeX Tables ===
    generate_latex_error_taxonomy(all_data)
    generate_latex_stage_failure(all_data)
    generate_latex_mcnemar_detail(all_data)
    generate_latex_domain_error(all_data)


def generate_latex_error_taxonomy(all_data):
    """Generate LaTeX table for error taxonomy."""
    print("\n\n% === LaTeX: Error Taxonomy Table ===")
    print(r"\begin{table*}[t]")
    print(r"\centering")
    print(r"\small")
    print(r"\begin{tabular}{l r@{\,}r r@{\,}r r@{\,}r r@{\,}r}")
    print(r"\toprule")
    print(r"\textbf{Model} & \multicolumn{2}{c}{\textbf{E1: Atomic}} & \multicolumn{2}{c}{\textbf{E2: Domain}} & \multicolumn{2}{c}{\textbf{E3: Agg.}} & \multicolumn{2}{c}{\textbf{E4: Evidential}} \\")
    print(r"\cmidrule(lr){2-3} \cmidrule(lr){4-5} \cmidrule(lr){6-7} \cmidrule(lr){8-9}")
    print(r" & \multicolumn{2}{c}{(rule violations)} & \multicolumn{2}{c}{(logic misalignment)} & \multicolumn{2}{c}{(worst-of errors)} & \multicolumn{2}{c}{(BGR / RFR)} \\")
    print(r"\midrule")

    for m, d in all_data.items():
        e1_total = sum(d["atomic"][dom]["incorrect"] for dom in DOMAINS)
        e1_pct = e1_total / d["atomic"]["overall"]["total"] * 100

        nc_sw_total = sum(d["domain"][dom]["nc_sw"] for dom in ALL_DOMAINS)
        nw_sc_total = sum(d["domain"][dom]["nw_sc"] for dom in ALL_DOMAINS)
        e2_total = nc_sw_total + nw_sc_total
        e2_pct = e2_total / d["domain"]["overall"]["total"] * 100

        e3_total = d["aggregation"]["incorrect"]
        e3_pct = e3_total / d["aggregation"]["total"] * 100

        e4a_pct = d["evidence"]["new_bgr"] * 100
        e4b_pct = d["evidence"]["rfr"] * 100

        print(f"{m} & {e1_total} & ({e1_pct:.1f}\\%) & {e2_total} & ({e2_pct:.1f}\\%) & {e3_total} & ({e3_pct:.1f}\\%) & {e4a_pct:.1f}\\% & / {e4b_pct:.1f}\\% \\\\")

    print(r"\bottomrule")
    print(r"\end{tabular}")
    print(r"\caption{Systematic error taxonomy across the HLC framework. ")
    print(r"E1: signaling question rule violations. E2: McNemar discordant pairs (Nc,Sw + Nw,Sc). ")
    print(r"E3: Worst-of Principle aggregation failures. E4: Blind Guess Rate (BGR) and Reasoning Failure Rate (RFR) at $\tau{=}0.8$.}")
    print(r"\label{tab:error_taxonomy}")
    print(r"\end{table*}")


def generate_latex_stage_failure(all_data):
    """Generate LaTeX table for reasoning stage failure localization."""
    print("\n\n% === LaTeX: Stage Failure Localization Table ===")
    print(r"\begin{table}[t]")
    print(r"\centering")
    print(r"\small")
    print(r"\begin{tabular}{l cccc}")
    print(r"\toprule")
    print(r"\textbf{Model} & \textbf{Atomic} & \textbf{Domain} & \textbf{Agg.} & \textbf{Evid.} \\")
    print(r"\midrule")

    for m, d in all_data.items():
        atomic_fail = (1 - d["atomic"]["overall"]["car"]) * 100
        domain_fail = (1 - d["domain"]["overall"]["lf_accuracy"]) * 100
        agg_fail = (1 - d["aggregation"]["vr"]) * 100
        # Evidential: combine BGR and RFR into single metric
        evid_fail = (d["evidence"]["new_bgr"] + d["evidence"]["rfr"]) * 100

        # Mark bottleneck (highest failure rate)
        fails = [atomic_fail, domain_fail, agg_fail, d["evidence"]["rfr"]*100]
        bottleneck = fails.index(max(fails))

        vals = [f"{atomic_fail:.1f}\\%", f"{domain_fail:.1f}\\%",
                f"{agg_fail:.1f}\\%", f"{d['evidence']['rfr']*100:.1f}\\%"]
        # Bold the bottleneck
        if bottleneck < 4:
            vals[bottleneck] = r"\textbf{" + vals[bottleneck] + "}"

        print(f"{m} & {' & '.join(vals)} \\\\")

    print(r"\bottomrule")
    print(r"\end{tabular}")
    print(r"\caption{Reasoning stage failure rates (\%). \textit{Atomic}: $1 - \text{CAR}$. \textit{Domain}: $1 - \text{LF}$. \textit{Agg.}: $1 - \text{VR}$. \textit{Evid.}: RFR at $\tau{=}0.8$. Bold marks each model's bottleneck stage.}")
    print(r"\label{tab:stage_failure}")
    print(r"\end{table}")


def generate_latex_mcnemar_detail(all_data):
    """Generate LaTeX table for McNemar discordant pairs detail."""
    print("\n\n% === LaTeX: McNemar Detail Table ===")
    print(r"\begin{table*}[t]")
    print(r"\centering")
    print(r"\small")
    print(r"\begin{tabular}{l ccc ccc ccc ccc ccc}")
    print(r"\toprule")
    print(r" & \multicolumn{3}{c}{\textbf{D1}} & \multicolumn{3}{c}{\textbf{D2}} & \multicolumn{3}{c}{\textbf{D3}} & \multicolumn{3}{c}{\textbf{D4}} & \multicolumn{3}{c}{\textbf{D5}} \\")
    print(r"\cmidrule(lr){2-4} \cmidrule(lr){5-7} \cmidrule(lr){8-10} \cmidrule(lr){11-13} \cmidrule(lr){14-16}")
    print(r"\textbf{Model} & Nc,Sw & Nw,Sc & $\Delta$ & Nc,Sw & Nw,Sc & $\Delta$ & Nc,Sw & Nw,Sc & $\Delta$ & Nc,Sw & Nw,Sc & $\Delta$ & Nc,Sw & Nw,Sc & $\Delta$ \\")
    print(r"\midrule")

    for m, d in all_data.items():
        row = m
        for dom in ALL_DOMAINS:
            nc_sw = d["domain"][dom]["nc_sw"]
            nw_sc = d["domain"][dom]["nw_sc"]
            asym = d["domain"][dom]["asymmetry"]
            row += f" & {nc_sw} & {nw_sc} & {asym:+d}"
        row += r" \\"
        print(row)

    print(r"\bottomrule")
    print(r"\end{tabular}")
    print(r"\caption{McNemar discordant pairs per RoB~2.0 domain. Nc,Sw: model correct but rule derivation wrong (spurious comprehension). Nw,Sc: model wrong but rule derivation correct. $\Delta$: asymmetry direction.}")
    print(r"\label{tab:mcnemar_detail}")
    print(r"\end{table*}")


def generate_latex_domain_error(all_data):
    """Generate LaTeX table for domain-specific error distribution."""
    print("\n\n% === LaTeX: Domain Error Table ===")
    print(r"\begin{table*}[t]")
    print(r"\centering")
    print(r"\small")

    # For each domain, show LF and error counts
    print(r"\begin{tabular}{l cc cc cc cc cc}")
    print(r"\toprule")
    print(r" & \multicolumn{2}{c}{\textbf{D1}} & \multicolumn{2}{c}{\textbf{D2}} & \multicolumn{2}{c}{\textbf{D3}} & \multicolumn{2}{c}{\textbf{D4}} & \multicolumn{2}{c}{\textbf{D5}} \\")
    print(r"\cmidrule(lr){2-3} \cmidrule(lr){4-5} \cmidrule(lr){6-7} \cmidrule(lr){8-9} \cmidrule(lr){10-11}")
    print(r"\textbf{Model} & LF & Err & LF & Err & LF & Err & LF & Err & LF & Err \\")
    print(r"\midrule")

    for m, d in all_data.items():
        row = m
        for dom in ALL_DOMAINS:
            lf_acc = d["domain"][dom]["lf_accuracy"] * 100
            err_total = d["domain"][dom]["nc_sw"] + d["domain"][dom]["nw_sc"]
            row += f" & {lf_acc:.1f}\\% & {err_total}"
        row += r" \\"
        print(row)

    print(r"\bottomrule")
    print(r"\end{tabular}")
    print(r"\caption{Domain-level Logical Fidelity (LF) and total McNemar errors per domain. Err = Nc,Sw + Nw,Sc discordant pairs.}")
    print(r"\label{tab:domain_error}")
    print(r"\end{table*}")


if __name__ == "__main__":
    main()
