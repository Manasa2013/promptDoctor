"""
Prompt Doctor — Streamlit Application
A prompt engineering tutor with 5-level progression using OpenRouter.
"""

import os
import json
import streamlit as st

from levels import (
    get_level,
    get_required_principles,
    get_all_levels,
    level_progression_summary,
)
from openrouter_client import OpenRouterClient, AVAILABLE_MODELS
from runner import run_prompt
from examiner import evaluate_prompt, determine_pass_fail

# ── Page Configuration ──────────────────────────────────────────────────────

st.set_page_config(
    page_title="Prompt Doctor",
    page_icon="🩺",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Session State Initialization ───────────────────────────────────────────

DEFAULT_SESSION = {
    "current_level": 1,
    "api_key": "",
    "run_model": "openai/gpt-4o-mini",
    "evaluate_model": "openai/gpt-4o-mini",
    "student_prompt": "",
    "last_run_result": None,
    "last_eval_result": None,
    "last_pass_fail": None,
    "level_history": {},  # level_id -> {"passed": bool, "attempts": int, "best_score": float}
    "running": False,
    "evaluating": False,
}

for key, default in DEFAULT_SESSION.items():
    if key not in st.session_state:
        st.session_state[key] = default

# ── Helper Functions ────────────────────────────────────────────────────────

def get_client() -> OpenRouterClient:
    """Get or create the OpenRouter client."""
    if "client" not in st.session_state:
        api_key = st.session_state.api_key or os.environ.get("OPENROUTER_API_KEY", "")
        if not api_key:
            return None
        try:
            st.session_state.client = OpenRouterClient(api_key=api_key)
        except ValueError as e:
            st.error(str(e))
            return None
    return st.session_state.client


def reset_client():
    """Force client re-creation on next use."""
    if "client" in st.session_state:
        del st.session_state.client


def run_student_prompt():
    """Execute the student's prompt and evaluate it."""
    if not st.session_state.student_prompt.strip():
        st.error("Please enter your prompt before running.")
        return

    client = get_client()
    if client is None:
        st.error("Please configure your OpenRouter API key in the sidebar.")
        return

    level = get_level(st.session_state.current_level)
    sample_input = level["sample_input"]

    # Step 1: Run the prompt
    st.session_state.running = True
    with st.status("🚀 Running your prompt...", expanded=True) as status:
        run_result = run_prompt(
            client=client,
            student_prompt=st.session_state.student_prompt,
            sample_input=sample_input,
            model=st.session_state.run_model,
        )

        if not run_result["success"]:
            status.update(label="❌ Run failed", state="error")
            st.error(f"Run failed: {run_result.get('error', 'Unknown error')}")
            st.session_state.running = False
            return

        st.session_state.last_run_result = run_result
        status.update(
            label="✅ Prompt executed successfully",
            state="complete",
        )

    # Step 2: Evaluate
    st.session_state.evaluating = True
    with st.status("🔍 Evaluating your prompt...", expanded=True) as status:
        eval_result = evaluate_prompt(
            client=client,
            level_id=st.session_state.current_level,
            student_prompt=st.session_state.student_prompt,
            sample_input=sample_input,
            model_output=run_result["model_output"],
            model=st.session_state.evaluate_model,
        )

        if not eval_result["success"]:
            status.update(label="❌ Evaluation failed", state="error")
            st.error(f"Evaluation failed: {eval_result.get('error', 'Unknown error')}")
            st.session_state.evaluating = False
            return

        st.session_state.last_eval_result = eval_result
        verdict = eval_result["verdict"]

        # Determine pass/fail
        pass_fail = determine_pass_fail(
            verdict,
            pass_threshold=level["pass_threshold"],
        )
        st.session_state.last_pass_fail = pass_fail

        # Update level history
        level_id = st.session_state.current_level
        if level_id not in st.session_state.level_history:
            st.session_state.level_history[level_id] = {
                "passed": False,
                "attempts": 0,
                "best_score": 0.0,
            }

        hist = st.session_state.level_history[level_id]
        hist["attempts"] += 1
        if pass_fail["passed"]:
            hist["passed"] = True
        hist["best_score"] = max(
            hist["best_score"],
            pass_fail["overall_score"],
        )

        status.update(
            label="✅ Evaluation complete" if pass_fail["passed"] else "❌ Needs improvement",
            state="complete" if pass_fail["passed"] else "error",
        )

    st.session_state.running = False
    st.session_state.evaluating = False


def advance_level():
    """Move to the next level if current level is passed."""
    if st.session_state.current_level < 5:
        st.session_state.current_level += 1
        st.session_state.student_prompt = ""
        st.session_state.last_run_result = None
        st.session_state.last_eval_result = None
        st.session_state.last_pass_fail = None
        st.rerun()


# ── Sidebar ────────────────────────────────────────────────────────────────

with st.sidebar:
    st.markdown("## 🩺 Prompt Doctor")
    st.markdown("### Settings")

    # API Key
    api_key = st.text_input(
        "OpenRouter API Key",
        type="password",
        value=st.session_state.api_key,
        help="Enter your OpenRouter API key. Stored only in session for this browser tab.",
        placeholder="sk-or-v1-...",
    )
    if api_key != st.session_state.api_key:
        st.session_state.api_key = api_key
        reset_client()

    # Model selection
    st.markdown("#### Models")
    run_model = st.selectbox(
        "Model for running prompts",
        options=AVAILABLE_MODELS,
        index=AVAILABLE_MODELS.index(st.session_state.run_model)
        if st.session_state.run_model in AVAILABLE_MODELS
        else 0,
        help="The model that will execute the student's prompt.",
    )
    if run_model != st.session_state.run_model:
        st.session_state.run_model = run_model

    evaluate_model = st.selectbox(
        "Model for evaluation",
        options=AVAILABLE_MODELS,
        index=AVAILABLE_MODELS.index(st.session_state.evaluate_model)
        if st.session_state.evaluate_model in AVAILABLE_MODELS
        else 1
        if len(AVAILABLE_MODELS) > 1
        else 0,
        help="The model that will evaluate/grade the student's prompt.",
    )
    if evaluate_model != st.session_state.evaluate_model:
        st.session_state.evaluate_model = evaluate_model

    st.divider()

    # Level Progress
    st.markdown("### 📊 Progress")
    for lid in range(1, 6):
        hist = st.session_state.level_history.get(lid, None)
        is_current = lid == st.session_state.current_level
        if hist and hist["passed"]:
            status_icon = "✅"
        elif hist and not hist["passed"]:
            status_icon = "🔄"
        else:
            status_icon = "⬜"

        label = f"{status_icon} Level {lid}"
        if is_current:
            label = f"👉 **{label}**"
        if hist:
            label += f" (Best: {hist['best_score']:.0%}, Attempts: {hist['attempts']})"

        st.markdown(label)

    st.divider()

    # Reset
    if st.button("🔄 Reset All Progress", type="secondary", use_container_width=True):
        for key in DEFAULT_SESSION:
            st.session_state[key] = DEFAULT_SESSION[key]
        reset_client()
        st.rerun()

    st.divider()

    # Info
    st.markdown("### ℹ️ About")
    st.markdown(
        "**Prompt Doctor** helps you learn prompt engineering "
        "through 5 progressive levels. Craft your prompt, run it "
        "against a sample input, and get AI-powered feedback."
    )

# ── Main Content ───────────────────────────────────────────────────────────

# Title and level indicator
current_level = get_level(st.session_state.current_level)
col_title, col_level = st.columns([3, 1])
with col_title:
    st.markdown(f"# 🩺 Prompt Doctor")
with col_level:
    st.markdown(
        f"### Level {st.session_state.current_level}/5"
    )

st.markdown(
    f"## {current_level['name']}"
)
st.markdown(f"*{current_level['description']}*")

# Layout: Two panels
col_left, col_right = st.columns(2)

# ── LEFT PANEL: Level Info + Student Input ────────────────────────────────

with col_left:
    # Level requirements
    with st.expander("📋 Required Principles for This Level", expanded=True):
        principles = get_required_principles(st.session_state.current_level)
        for i, principle in enumerate(principles, 1):
            st.markdown(f"{i}. {principle}")

    # Sample input
    st.markdown("### 🎯 Sample Input")
    st.info(f"_{current_level['sample_input']}_")
    st.caption(
        "Your prompt will be run against this sample input. "
        "Make sure your prompt instructs the model to respond to it."
    )

    # Student prompt input
    st.markdown("### ✍️ Your Prompt")
    st.caption(
        "Write your prompt here. It will be used as a **system message** "
        "with the sample input above as the user message."
    )

    prompt_placeholder = (
        f"Write your Level {st.session_state.current_level} prompt here...\n\n"
        f"Tip: Start with a role assignment, e.g.:\n"
        f'"You are a..."'
    )
    student_prompt = st.text_area(
        label="Student Prompt",
        label_visibility="collapsed",
        placeholder=prompt_placeholder,
        height=250,
        value=st.session_state.student_prompt,
    )
    if student_prompt != st.session_state.student_prompt:
        st.session_state.student_prompt = student_prompt

    # Run button
    is_processing = st.session_state.running or st.session_state.evaluating
    run_button = st.button(
        "🚀 Run & Evaluate",
        type="primary",
        use_container_width=True,
        disabled=is_processing or not st.session_state.student_prompt.strip(),
    )

    if run_button:
        run_student_prompt()

    if is_processing:
        st.markdown(
            "*Processing... this may take up to 30 seconds.*"
        )

# ── RIGHT PANEL: Results ──────────────────────────────────────────────────

with col_right:
    st.markdown("### 📤 Model Output")

    if st.session_state.last_run_result:
        output = st.session_state.last_run_result["model_output"]
        st.text_area(
            label="Model Output",
            label_visibility="collapsed",
            value=output,
            height=250,
            disabled=True,
        )

        # Show token usage if available
        usage = st.session_state.last_run_result.get("usage")
        if usage:
            col_t1, col_t2, col_t3 = st.columns(3)
            with col_t1:
                st.metric("Input Tokens", usage.get("prompt_tokens", "N/A"))
            with col_t2:
                st.metric("Output Tokens", usage.get("completion_tokens", "N/A"))
            with col_t3:
                st.metric("Total Tokens", usage.get("total_tokens", "N/A"))
    else:
        st.info(
            "Run your prompt to see the model output here."
        )

    st.divider()

    # ── Evaluation Results ──────────────────────────────────────────────

    st.markdown("### 📊 Evaluation Verdict")

    if st.session_state.last_eval_result and st.session_state.last_pass_fail:
        verdict = st.session_state.last_eval_result["verdict"]
        pass_fail = st.session_state.last_pass_fail

        # Pass/Fail banner
        if pass_fail["passed"]:
            st.success(
                f"✅ **PASSED!** Score: {pass_fail['overall_score']:.1%} "
                f"(threshold: {pass_fail['threshold']:.0%})",
            )
        else:
            st.error(
                f"❌ **NEEDS IMPROVEMENT** Score: {pass_fail['overall_score']:.1%} "
                f"(threshold: {pass_fail['threshold']:.0%})",
            )

        # Criteria breakdown
        with st.expander("📋 Rubric Criteria Breakdown", expanded=True):
            rubric_scores = verdict.get("rubric_scores", {})
            for key, data in rubric_scores.items():
                if isinstance(data, dict):
                    score = data.get("score", 0)
                    reasoning = data.get("reasoning", "")
                else:
                    score = data
                    reasoning = ""

                # Format the criterion key as a readable label
                label = key.replace("_", " ").title()
                score_pct = f"{score:.0%}" if isinstance(score, float) else str(score)

                if score >= pass_fail["threshold"]:
                    st.markdown(f"✅ **{label}**: {score_pct}")
                else:
                    st.markdown(f"❌ **{label}**: {score_pct}")

                if reasoning:
                    st.caption(reasoning)
                st.markdown("---")

        # Strengths and Weaknesses
        col_s, col_w = st.columns(2)
        with col_s:
            st.markdown("#### 💪 Strengths")
            strengths = verdict.get("strengths", [])
            if strengths:
                for s in strengths:
                    st.markdown(f"- {s}")
            else:
                st.caption("None identified")

        with col_w:
            st.markdown("#### 🔧 Areas to Improve")
            weaknesses = verdict.get("weaknesses", [])
            if weaknesses:
                for w in weaknesses:
                    st.markdown(f"- {w}")
            else:
                st.caption("None identified")

        # Overall feedback
        st.markdown("#### 📝 Feedback")
        feedback = verdict.get("feedback", "")
        st.info(feedback)

        # Principles identified/missing
        details = verdict.get("details", {})
        if details:
            col_pi, col_pm = st.columns(2)
            with col_pi:
                st.markdown("#### ✅ Principles Found")
                identified = details.get("principles_identified", [])
                if identified:
                    for p in identified:
                        st.markdown(f"- {p}")
                else:
                    st.caption("None identified")

            with col_pm:
                st.markdown("#### ❌ Principles Missing")
                missing = details.get("principles_missing", [])
                if missing:
                    for p in missing:
                        st.markdown(f"- {p}")
                else:
                    st.caption("None missing")

            if details.get("output_quality"):
                st.markdown("#### 📈 Output Quality")
                st.caption(details["output_quality"])

        # Pass count info
        st.caption(
            f"Criteria passed: {pass_fail['criteria_passed']}/{pass_fail['criteria_total']} "
            f"({pass_fail['criteria_ratio']:.0%})"
        )

        # Advance level button (if passed and not at max level)
        if pass_fail["passed"] and st.session_state.current_level < 5:
            st.divider()
            st.success(
                f"You passed Level {st.session_state.current_level}! "
                f"Ready to advance to Level {st.session_state.current_level + 1}."
            )
            if st.button(
                f"➡️ Advance to Level {st.session_state.current_level + 1}",
                type="primary",
                use_container_width=True,
            ):
                advance_level()

        elif pass_fail["passed"] and st.session_state.current_level == 5:
            st.divider()
            st.balloons()
            st.success(
                "🎉 **Congratulations!** You've completed all 5 levels of Prompt Doctor!"
            )
            st.markdown(
                "You've mastered the art of prompt engineering:\n"
                "1. ✅ Explicit Role & Clear Instruction\n"
                "2. ✅ Context & Constraints\n"
                "3. ✅ Few-Shot Examples & Step-by-Step\n"
                "4. ✅ Persona & Tone Control\n"
                "5. ✅ Anti-Hallucination & Safety\n\n"
                "Keep practicing to refine your skills!"
            )

    elif st.session_state.last_eval_result and not st.session_state.last_eval_result["success"]:
        st.error(f"Evaluation failed: {st.session_state.last_eval_result.get('error')}")
    else:
        st.info(
            "After running your prompt, the evaluation verdict will appear here."
        )

# Force a rerun if needed to refresh state
if st.session_state.running or st.session_state.evaluating:
    st.rerun()