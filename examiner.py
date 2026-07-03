"""
Examiner module: evaluates a student's prompt using an LLM-as-judge approach.
The examiner model receives the student's prompt, the sample input, the model output,
and the level requirements, then produces a structured JSON verdict.
"""

import json
from levels import get_level, get_required_principles
from openrouter_client import OpenRouterClient


# The examiner system prompt template
EXAMINER_SYSTEM_PROMPT = """You are an expert prompt engineering examiner. Your job is to evaluate a student's prompt based on specific level requirements.

## Your Task

You will receive:
1. **Level Information**: The current level number and its required principles.
2. **Student's Prompt**: The prompt the student wrote.
3. **Sample Input**: The input/question the student's prompt was tested against.
4. **Model Output**: The output produced when the student's prompt was run with the sample input.

You need to evaluate the student's prompt against each rubric criterion for this level and produce a structured JSON verdict.

## Evaluation Rules

- Be fair and objective. Give credit where it's due.
- A student's prompt can be evaluated for what it *contains*, not just what the output looks like.
- Check if the prompt text itself incorporates the required principles.
- Consider whether the model output demonstrates the principles in action.
- For partial credit, set the score between 0 and 1 (e.g., 0.5 for partially meeting a criterion).

## Output Format

You MUST respond with ONLY valid JSON in this exact structure (no markdown, no extra text):

{
  "verdict": "pass" or "fail",
  "overall_score": float between 0 and 1,
  "rubric_scores": {
    "criterion_key": {
      "score": float between 0 and 1,
      "reasoning": "Brief explanation for this score"
    }
  },
  "strengths": ["List of what the student did well"],
  "weaknesses": ["List of what needs improvement"],
  "feedback": "Overall constructive feedback for the student",
  "details": {
    "principles_identified": ["List of required principles found in the prompt"],
    "principles_missing": ["List of required principles that were missing or insufficiently addressed"],
    "output_quality": "Brief assessment of the model output quality"
  }
}
"""


def build_examiner_messages(
    level_id: int,
    student_prompt: str,
    sample_input: str,
    model_output: str,
) -> list:
    """
    Build the messages list for the examiner model.
    
    Args:
        level_id: The current level number (1-5).
        student_prompt: The prompt written by the student.
        sample_input: The input/question provided to the student.
        model_output: The output produced by running the student's prompt.
        
    Returns:
        List of message dicts for the OpenRouter API.
    """
    level = get_level(level_id)
    rubric = level["examiner_rubric"]
    principles = level["required_principles"]
    
    rubric_text = "\n".join([
        f"  - {key}: {question}"
        for key, question in rubric.items()
    ])
    
    principles_text = "\n".join([
        f"  {i+1}. {p}" for i, p in enumerate(principles)
    ])
    
    user_content = f"""## Level Information
**Level {level_id}: {level['name']}**

Required Principles for this level:
{principles_text}

Sample Input: "{sample_input}"

## Student's Prompt
```
{student_prompt}
```

## Model Output
```
{model_output}
```

## Rubric Criteria to Evaluate
{rubric_text}

Please evaluate the student's prompt against each rubric criterion and return a JSON verdict."""

    return [
        {"role": "system", "content": EXAMINER_SYSTEM_PROMPT},
        {"role": "user", "content": user_content},
    ]


def evaluate_prompt(
    client: OpenRouterClient,
    level_id: int,
    student_prompt: str,
    sample_input: str,
    model_output: str,
    model: str = "openai/gpt-4o-mini",
) -> dict:
    """
    Evaluate a student's prompt using the LLM examiner.
    
    Args:
        client: OpenRouterClient instance.
        level_id: The current level number (1-5).
        student_prompt: The prompt written by the student.
        sample_input: The input/question provided to the student.
        model_output: The output produced by running the student's prompt.
        model: The model to use as the examiner.
        
    Returns:
        Dict with evaluation results. Always contains:
            - "success": bool
            - "verdict": dict (parsed verdict) or None
            - "error": str or None
            - "raw_examiner_output": str or None
    """
    messages = build_examiner_messages(
        level_id, student_prompt, sample_input, model_output
    )
    
    # Use get_json_response which handles JSON extraction
    result = client.get_json_response(
        messages=messages,
        model=model,
        temperature=0.2,
        max_tokens=4096,
    )
    
    if "error" in result:
        return {
            "success": False,
            "verdict": None,
            "error": result["error"],
            "raw_examiner_output": result.get("raw_content", ""),
        }
    
    # Validate the verdict has required fields
    required_fields = ["verdict", "overall_score", "rubric_scores", "feedback"]
    missing = [f for f in required_fields if f not in result]
    if missing:
        return {
            "success": False,
            "verdict": result,
            "error": f"Verdict missing required fields: {', '.join(missing)}",
            "raw_examiner_output": json.dumps(result),
        }
    
    return {
        "success": True,
        "verdict": result,
        "error": None,
        "raw_examiner_output": json.dumps(result, indent=2),
    }


def determine_pass_fail(verdict: dict, pass_threshold: float = 0.7) -> dict:
    """
    Determine if the student passed based on the verdict and threshold.
    
    Args:
        verdict: The parsed verdict dict from the examiner.
        pass_threshold: The minimum required score (0-1).
        
    Returns:
        Dict with:
            - "passed": bool
            - "overall_score": float
            - "threshold": float
            - "details": dict
    """
    overall_score = verdict.get("overall_score", 0.0)
    
    # Also check rubric scores individually for more granular pass/fail
    rubric_scores = verdict.get("rubric_scores", {})
    criteria_passed = 0
    criteria_total = len(rubric_scores)
    
    for key, data in rubric_scores.items():
        if isinstance(data, dict):
            score = data.get("score", 0)
        elif isinstance(data, (int, float)):
            score = data
        else:
            score = 0
        
        if score >= pass_threshold:
            criteria_passed += 1
    
    # Pass if overall score >= threshold AND at least pass_threshold fraction of criteria pass
    criteria_ratio = criteria_passed / max(criteria_total, 1)
    passed = overall_score >= pass_threshold and criteria_ratio >= pass_threshold
    
    return {
        "passed": passed,
        "overall_score": overall_score,
        "threshold": pass_threshold,
        "criteria_passed": criteria_passed,
        "criteria_total": criteria_total,
        "criteria_ratio": criteria_ratio,
        "details": {
            "overall_score": overall_score,
            "criteria_summary": f"{criteria_passed}/{criteria_total} criteria passed",
        }
    }