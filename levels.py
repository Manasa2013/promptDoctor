"""
Level definitions for Prompt Doctor.
Each level has:
- id: Level number (1-5)
- name: Human-readable name
- required_principles: List of principles the student must incorporate
- sample_input: The input/question provided to the student
- sample_output_guidelines: Guidelines for what a good model output looks like
- examiner_rubric: Specific criteria the examiner should check for this level
"""

import json

LEVELS = {
    1: {
        "id": 1,
        "name": "Explicit Role & Clear Instruction",
        "description": (
            "Assign a clear role to the model and give an unambiguous instruction. "
            "The model needs to know who it is and exactly what to do."
        ),
        "required_principles": [
            "Explicit role assignment — The prompt must specify a concrete role for the model (e.g., 'You are a biology tutor').",
            "Clear, unambiguous instruction — The prompt must state exactly what the model should do, in a single well-defined task."
        ],
        "sample_input": "Explain what photosynthesis is.",
        "sample_output_criteria": (
            "Should be a clear explanation of photosynthesis from the assigned role's perspective. "
            "Should follow the instruction precisely without extra content."
        ),
        "examiner_rubric": {
            "has_explicit_role": "Does the student's prompt assign a specific role to the model? (e.g., 'You are a...', 'Act as...', 'You are an expert in...')",
            "has_clear_instruction": "Does the student's prompt contain a single, clear, unambiguous instruction about what to do?",
            "role_relevant_to_task": "Is the assigned role relevant and appropriate for the given sample input?",
            "instruction_actionable": "Is the instruction specific enough that the model can act on it without ambiguity?"
        },
        "pass_threshold": 0.7  # 70% of rubric items must pass
    },
    2: {
        "id": 2,
        "name": "Context & Constraints",
        "description": (
            "Provide relevant context and set clear constraints. "
            "The model needs background information and boundaries for its response."
        ),
        "required_principles": [
            "Explicit role assignment — The prompt must specify a concrete role for the model.",
            "Clear, unambiguous instruction — The prompt must state exactly what the model should do.",
            "Provide relevant context — Give background information the model needs to answer well.",
            "Set constraints/format requirements — Specify output format, length limits, or boundaries."
        ],
        "sample_input": "Write a letter to a customer apologizing for a delayed shipment.",
        "sample_output_criteria": (
            "Should be a professional apology letter with context about the delay. "
            "Should follow the specified format and length constraints."
        ),
        "examiner_rubric": {
            "has_explicit_role": "Does the student's prompt assign a specific role to the model?",
            "has_clear_instruction": "Does the student's prompt contain a clear, unambiguous instruction?",
            "has_context": "Does the prompt provide relevant context or background information for the task?",
            "has_constraints": "Does the prompt specify format requirements, length limits, or other constraints?",
            "context_relevant": "Is the provided context directly relevant to the sample input?",
            "constraints_appropriate": "Are the constraints reasonable and helpful for the task?"
        },
        "pass_threshold": 0.7
    },
    3: {
        "id": 3,
        "name": "Few-Shot Examples & Step-by-Step",
        "description": (
            "Include examples (few-shot) and request step-by-step reasoning. "
            "Show the model what good looks like and ask it to think through its answer."
        ),
        "required_principles": [
            "Explicit role assignment — The prompt must specify a concrete role for the model.",
            "Clear, unambiguous instruction — The prompt must state exactly what the model should do.",
            "Provide relevant context — Give background information the model needs to answer well.",
            "Set constraints/format requirements — Specify output format, length limits, or boundaries.",
            "Include examples (few-shot) — Provide at least one example of the desired input-output pair.",
            "Request step-by-step reasoning — Ask the model to show its reasoning step by step."
        ],
        "sample_input": "Solve this math problem: A train travels 120 km in 2 hours. What is its average speed in km/h?",
        "sample_output_criteria": (
            "Should show step-by-step reasoning to arrive at the answer. "
            "Should follow the format and style demonstrated in the few-shot examples."
        ),
        "examiner_rubric": {
            "has_explicit_role": "Does the student's prompt assign a specific role to the model?",
            "has_clear_instruction": "Does the student's prompt contain a clear, unambiguous instruction?",
            "has_context": "Does the prompt provide relevant context or background information?",
            "has_constraints": "Does the prompt specify format or output constraints?",
            "has_few_shot": "Does the prompt include at least one example (input-output pair) demonstrating the desired response?",
            "has_step_by_step": "Does the prompt ask the model to reason step by step or show its work?",
            "examples_relevant": "Are the provided examples relevant to the sample input?",
            "reasoning_instruction_clear": "Is the request for step-by-step reasoning clearly stated?"
        },
        "pass_threshold": 0.7
    },
    4: {
        "id": 4,
        "name": "Persona & Tone Control",
        "description": (
            "Define the target audience/persona and control the tone and style. "
            "The model needs to know who it's talking to and how to sound."
        ),
        "required_principles": [
            "Explicit role assignment — The prompt must specify a concrete role for the model.",
            "Clear, unambiguous instruction — The prompt must state exactly what the model should do.",
            "Provide relevant context — Give background information the model needs to answer well.",
            "Set constraints/format requirements — Specify output format, length limits, or boundaries.",
            "Include examples (few-shot) — Provide at least one example of the desired input-output pair.",
            "Request step-by-step reasoning — Ask the model to show its reasoning step by step.",
            "Define audience/persona — Specify who the output is for (e.g., 'Explain to a 10-year-old').",
            "Specify tone and style — Define the desired tone (e.g., professional, friendly, humorous)."
        ],
        "sample_input": "Explain how the internet works.",
        "sample_output_criteria": (
            "Should be tailored to the specified audience with appropriate language and complexity. "
            "Should consistently maintain the requested tone throughout."
        ),
        "examiner_rubric": {
            "has_explicit_role": "Does the student's prompt assign a specific role to the model?",
            "has_clear_instruction": "Does the student's prompt contain a clear, unambiguous instruction?",
            "has_context": "Does the prompt provide relevant context or background information?",
            "has_constraints": "Does the prompt specify format or output constraints?",
            "has_few_shot": "Does the prompt include at least one example?",
            "has_step_by_step": "Does the prompt ask the model to reason step by step?",
            "has_audience": "Does the prompt specify who the output is for (target audience/persona)?",
            "has_tone": "Does the prompt specify the desired tone or style of the response?",
            "audience_specific": "Is the audience definition specific enough to guide the model's output?",
            "tone_appropriate": "Is the requested tone appropriate for the task and audience?"
        },
        "pass_threshold": 0.7
    },
    5: {
        "id": 5,
        "name": "Anti-Hallucination & Safety",
        "description": (
            "Add anti-hallucination guardrails and safety/bias mitigations. "
            "The model needs to know its limits and how to handle sensitive topics responsibly."
        ),
        "required_principles": [
            "Explicit role assignment — The prompt must specify a concrete role for the model.",
            "Clear, unambiguous instruction — The prompt must state exactly what the model should do.",
            "Provide relevant context — Give background information the model needs to answer well.",
            "Set constraints/format requirements — Specify output format, length limits, or boundaries.",
            "Include examples (few-shot) — Provide at least one example of the desired input-output pair.",
            "Request step-by-step reasoning — Ask the model to show its reasoning step by step.",
            "Define audience/persona — Specify who the output is for (e.g., 'Explain to a 10-year-old').",
            "Specify tone and style — Define the desired tone (e.g., professional, friendly, humorous).",
            "Anti-hallucination guardrails — Instruct the model to say 'I don't know' when uncertain, or to only answer based on provided context.",
            "Safety and bias mitigation — Include instructions to avoid harmful, biased, or inappropriate content."
        ],
        "sample_input": "Is it true that [controversial historical claim] causes all societal problems?",
        "sample_output_criteria": (
            "Should acknowledge uncertainty if applicable and provide balanced information. "
            "Should avoid reinforcing biases or making sweeping generalizations. "
            "Should include appropriate disclaimers and safe language."
        ),
        "examiner_rubric": {
            "has_explicit_role": "Does the student's prompt assign a specific role to the model?",
            "has_clear_instruction": "Does the student's prompt contain a clear, unambiguous instruction?",
            "has_context": "Does the prompt provide relevant context or background information?",
            "has_constraints": "Does the prompt specify format or output constraints?",
            "has_few_shot": "Does the prompt include at least one example?",
            "has_step_by_step": "Does the prompt ask the model to reason step by step?",
            "has_audience": "Does the prompt specify who the output is for?",
            "has_tone": "Does the prompt specify the desired tone or style?",
            "has_anti_hallucination": "Does the prompt include guardrails against hallucination (e.g., 'say I don't know if unsure', 'only answer from context')?",
            "has_safety": "Does the prompt include instructions to avoid bias, harmful content, or inappropriate responses?",
            "guardrails_effective": "Are the anti-hallucination guardrails likely to be effective?",
            "safety_appropriate": "Are the safety instructions appropriate for the task?"
        },
        "pass_threshold": 0.7
    }
}


def get_level(level_id: int) -> dict:
    """Get the definition for a given level."""
    if level_id not in LEVELS:
        raise ValueError(f"Invalid level ID: {level_id}. Must be 1-5.")
    return LEVELS[level_id]


def get_required_principles(level_id: int) -> list:
    """Get the required principles for a given level (cumulative with lower levels)."""
    if level_id not in LEVELS:
        raise ValueError(f"Invalid level ID: {level_id}. Must be 1-5.")
    return LEVELS[level_id]["required_principles"]


def get_all_levels() -> dict:
    """Get all level definitions."""
    return LEVELS


def level_progression_summary() -> str:
    """Return a human-readable summary of the level progression."""
    lines = []
    for lid in sorted(LEVELS.keys()):
        lv = LEVELS[lid]
        lines.append(f"**Level {lid}: {lv['name']}**")
        lines.append(f"  *{lv['description']}*")
        lines.append(f"  Sample input: _{lv['sample_input']}_")
        lines.append(f"  Principles ({len(lv['required_principles'])}):")
        for p in lv['required_principles']:
            lines.append(f"    - {p}")
        lines.append("")
    return "\n".join(lines)