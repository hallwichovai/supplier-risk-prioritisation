"""
multi_agent_system.py

Pipeline orchestrator for the supplier sustainability assessment framework.
Chains four stages in sequence:
    1. Retrieval  — finds and scrapes relevant public supplier pages
    2. Processing — extracts grounded evidence from retrieved content
    3. Evaluation — scores suppliers against the disclosure framework
    4. Scoring    — combines disclosure score with contextual risk factors

Usage:
    python multi_agent_system.py
    (prompts for input file path)
"""

from pathlib import Path
from typing import Optional

from crawler_agent import run_batch as run_retrieval_batch
from reader_agent import run_reader_batch
from scorer_agent import run_scorer_batch
from composite_scoring import run_composite_scoring


def run_pipeline(
    input_file: str,
    top_n_candidates: int = 20,
    crawl_delay_seconds: int = 2,
    model_name: str = "gemini-2.5-flash",
    max_suppliers: Optional[int] = None,
):
    input_path = Path(input_file).expanduser().resolve()
    if not input_path.exists():
        raise FileNotFoundError(f"Input file not found: {input_path}")

    print("\nRetrieval stage...")
    run_retrieval_batch(
        input_file=str(input_path),
        top_n_candidates=top_n_candidates,
        crawl_delay_seconds=crawl_delay_seconds,
        model_name=model_name,
        max_suppliers=max_suppliers,
    )

    retrieval_output = input_path.parent / f"{input_path.stem}_retrieval_agent_results.xlsx"
    if not retrieval_output.exists():
        raise FileNotFoundError(f"Retrieval output not found: {retrieval_output}")

    print("\nProcessing stage...")
    run_reader_batch(input_file=str(retrieval_output), model_name=model_name)

    processing_output = retrieval_output.parent / f"{retrieval_output.stem}_processing_agent_extracted.xlsx"
    if not processing_output.exists():
        raise FileNotFoundError(f"Processing output not found: {processing_output}")

    print("\nEvaluation stage...")
    run_scorer_batch(input_file=str(processing_output), model_name=model_name)

    scorer_output = retrieval_output.parent / f"{retrieval_output.stem}_evaluation_agent_scores.xlsx"
    if not scorer_output.exists():
        raise FileNotFoundError(f"Scorer output not found: {scorer_output}")

    print("\nComposite scoring...")
    run_composite_scoring(
        scores_file=str(scorer_output),
        suppliers_file=str(input_path),
        retrieval_file=str(retrieval_output),
    )

    print("\nDone.")


if __name__ == "__main__":
    input_file = input("Enter supplier input file path: ").strip()
    run_pipeline(input_file)