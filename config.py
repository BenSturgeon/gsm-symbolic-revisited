"""
Configuration for GSM-Symbolic evaluation.

Models, API routing, and evaluation parameters.
"""

# --- Models ---

ANTHROPIC_MODELS = {
    "claude-opus-4-6": "Claude Opus 4.6",
    "claude-opus-4-5-20251101": "Claude Opus 4.5",
    "claude-sonnet-4-6": "Claude Sonnet 4.6",
    "claude-sonnet-4-5-20250929": "Claude Sonnet 4.5",
    "claude-haiku-4-5-20251001": "Claude Haiku 4.5",
}

OPENAI_MODELS = {
    "gpt-5.4": "GPT 5.4",
}

OPENROUTER_MODELS = {
    "google/gemini-3.1-pro-preview-20260219": "Gemini 3.1 Pro",
    "google/gemini-3.1-flash-lite-preview-20260303": "Gemini 3.1 Flash Lite",
}

ALL_MODELS = {**ANTHROPIC_MODELS, **OPENAI_MODELS, **OPENROUTER_MODELS}

# --- Evaluation parameters ---

TEMPERATURE = 0.0
TOP_P = 1.0
MAX_TOKENS = 4096  # extra generous for verbose models
STOP_SEQUENCES = ["Q:", "</s>", "<|im_end|>", "<|endoftext|>"]

# --- 8-shot examples (from lm-evaluation-harness, standard GSM8K CoT shots) ---

EIGHT_SHOTS = [
    {
        "question": "There are 15 trees in the grove. Grove workers will plant trees in the grove today. After they are done, there will be 21 trees. How many trees did the grove workers plant today?",
        "answer": "There are 15 trees originally. Then there were 21 trees after some more were planted. So there must have been 21 - 15 = 6. The answer is 6.",
        "final_answer": "6",
    },
    {
        "question": "If there are 3 cars in the parking lot and 2 more cars arrive, how many cars are in the parking lot?",
        "answer": "There are originally 3 cars. 2 more cars arrive. 3 + 2 = 5. The answer is 5.",
        "final_answer": "5",
    },
    {
        "question": "Leah had 32 chocolates and her sister had 42. If they ate 35, how many pieces do they have left in total?",
        "answer": "Originally, Leah had 32 chocolates. Her sister had 42. So in total they had 32 + 42 = 74. After eating 35, they had 74 - 35 = 39. The answer is 39.",
        "final_answer": "39",
    },
    {
        "question": "Jason had 20 lollipops. He gave Denny some lollipops. Now Jason has 12 lollipops. How many lollipops did Jason give to Denny?",
        "answer": "Jason started with 20 lollipops. Then he had 12 after giving some to Denny. So he gave Denny 20 - 12 = 8. The answer is 8.",
        "final_answer": "8",
    },
    {
        "question": "Shawn has five toys. For Christmas, he got two toys each from his mom and dad. How many toys does he have now?",
        "answer": "Shawn started with 5 toys. If he got 2 toys each from his mom and dad, then that is 4 more toys. 5 + 4 = 9. The answer is 9.",
        "final_answer": "9",
    },
    {
        "question": "There were nine computers in the server room. Five more computers were installed each day, from monday to thursday. How many computers are now in the server room?",
        "answer": "There were originally 9 computers. For each of 4 days, 5 more computers were added. So 5 * 4 = 20 computers were added. 9 + 20 is 29. The answer is 29.",
        "final_answer": "29",
    },
    {
        "question": "Michael had 58 golf balls. On tuesday, he lost 23 golf balls. On wednesday, he lost 2 more. How many golf balls did he have at the end of wednesday?",
        "answer": "Michael started with 58 golf balls. After losing 23 on tuesday, he had 58 - 23 = 35. After losing 2 more, he had 35 - 2 = 33 golf balls. The answer is 33.",
        "final_answer": "33",
    },
    {
        "question": "Olivia has $23. She bought five bagels for $3 each. How much money does she have left?",
        "answer": "Olivia had 23 dollars. 5 bagels for 3 dollars each will be 5 x 3 = 15 dollars. So she has 23 - 15 dollars left. 23 - 15 is 8. The answer is 8.",
        "final_answer": "8",
    },
]

# --- Prompt template (matching paper's Figure 9 exactly) ---

SYSTEM_PROMPT = "As an expert problem solver, solve step by step the following mathematical questions."


def build_prompt(target_question: str) -> str:
    """Build the full 8-shot CoT prompt for a target question."""
    lines = [SYSTEM_PROMPT, ""]
    for shot in EIGHT_SHOTS:
        lines.append(f"Q: {shot['question']}")
        lines.append(f"A: Let's think step by step. {shot['answer']}. The final answer is {shot['final_answer']}.")
        lines.append("")
    lines.append(f"Q: {target_question}")
    lines.append("A: Let's think step by step.")
    return "\n".join(lines)


# --- Data paths ---

DATA_DIR = "/workspace/gsm_symbolic_eval/data/generated_data"
RESULTS_DIR = "/workspace/gsm_symbolic_eval/results"
