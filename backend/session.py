"""Multi-cycle LLM Council orchestration with iterative refinement."""

from typing import Dict, Any, List
from .council import (
    stage1_collect_responses,
    stage2_collect_rankings,
    stage3_synthesize_final,
)
from .openrouter import query_model
from .config import CHAIRMAN_MODEL


async def stage4_reflect_and_challenge(
    user_query: str,
    synthesis: str,
) -> str:
    """
    Ask the chairman model to produce focus areas and critiques to guide the next cycle.

    Returns:
        A short text block with 3-5 focus areas and explicit gaps to address.
    """
    prompt = f"""You are guiding an iterative LLM council to improve answers over multiple cycles.

Original question: {user_query}

Most recent synthesis:
{synthesis}

Provide 3-5 concise focus areas and critiques the council should address in the next cycle.
Be specific about missing depth, evidence, counterpoints, or failure cases to explore.
Keep it short and scannable."""

    messages = [{"role": "user", "content": prompt}]
    response = await query_model(CHAIRMAN_MODEL, messages)
    if response is None:
        return "No additional guidance generated."
    return response.get("content", "") or "No additional guidance generated."


async def run_council_cycles(
    user_query: str,
    cycles: int = 2,
) -> Dict[str, Any]:
    """
    Run the council for multiple cycles with iterative refinement.

    Args:
        user_query: The original user question.
        cycles: Number of cycles (>=1).

    Returns:
        Dict containing per-cycle artifacts and final synthesis.
    """
    assert cycles >= 1, "cycles must be >= 1"

    all_cycles: List[Dict[str, Any]] = []
    context = None
    final_synthesis = None

    for idx in range(cycles):
        # Stage 1: responses (optionally with context from previous cycles)
        stage1_results = await stage1_collect_responses(user_query, context=context)

        # Stage 2: peer rankings
        stage2_results, label_to_model = await stage2_collect_rankings(
            user_query, stage1_results
        )

        # Stage 3: synthesis
        stage3_result = await stage3_synthesize_final(
            user_query, stage1_results, stage2_results
        )
        final_synthesis = stage3_result

        # Stage 4: reflection to guide next cycle (skip after last)
        reflection = None
        if idx < cycles - 1:
            reflection = await stage4_reflect_and_challenge(
                user_query, stage3_result.get("response", "")
            )
            # Provide previous synthesis + reflection as context for the next cycle
            context = (
                f"Previous synthesis:\n{stage3_result.get('response', '')}\n\n"
                f"Focus for next cycle:\n{reflection}"
            )

        all_cycles.append(
            {
                "cycle": idx + 1,
                "stage1_results": stage1_results,
                "stage2_results": stage2_results,
                "label_to_model": label_to_model,
                "stage3_result": stage3_result,
                "reflection": reflection,
            }
        )

    return {
        "final_synthesis": final_synthesis,
        "cycles": all_cycles,
    }
