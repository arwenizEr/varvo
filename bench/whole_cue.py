"""When should a context give faded conversations whole? The caller's own model decides, not a phrase
list: the reader model is asked of each LongMemEval-S question whether it asks what the assistant said,
and the answer is scored against the data's own label (single-session-assistant). Accuracy is then the
fade benchmark's per-question results recombined: whole rounds where the model said yes, the user's
words (`Dialogue`) elsewhere (bench/fade_llm.py, forms "verbatim" and "user only").
    VARVO_LLM=mlx:mlx-community/Qwen2.5-7B-Instruct-4bit python3 bench/run.py whole_cue 120
"""
import json

import answer

PROMPT = (
    "Question: {q}\n"
    "Does this question ask about something the assistant itself said, suggested, recommended or wrote "
    "earlier in the conversation, rather than about the user or the world? Answer only yes or no."
)


def whole_cue(n="120"):
    data = answer.dataset()
    said = {x["question_id"]: answer.ask(PROMPT.format(q=x["question"]), 4)[0].strip().lower().startswith("yes") for x in data}
    asks = {x["question_id"] for x in data if x["question_type"] == "single-session-assistant"}
    yes = {q for q, v in said.items() if v}
    whole = json.loads((answer.LME / f"details_fade_verbatim_{n}.json").read_text())
    users = json.loads((answer.LME / f"details_fade_user_only_{n}.json").read_text())
    score = lambda pick: round(sum(whole[q] if pick(q) else users[q] for q in users) / len(users), 4)
    out = {
        "questions": len(data),
        "assistant_questions": len(asks),
        "model_caught": len(asks & yes),
        "model_false_alarms": len(yes - asks),
        "accuracy_on_fade_set": {
            "model_decides": score(lambda q: q in yes),
            "the_data_label": score(lambda q: q in asks),
            "never_whole": score(lambda q: False),
            "always_whole": score(lambda q: True),
        },
        "fade_set": len(users),
    }
    print(out, flush=True)
    return out
