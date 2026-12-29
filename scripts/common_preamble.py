#!/usr/bin/env python3
"""Begins conversations of the same system prompt with a running `et-llama serve`.

    common_preamble.py [address]

The address is 127.0.0.1:11434 by default. For each answer the number of prompt
tokens, the number of them taken from the cache, the time of the evaluation of
the others and the answer are printed. From the second conversation the system
prompt is taken from the cache. It contains a number that differs in each run, so
that the first conversation evaluates it.
"""

import json
import sys
import time
import urllib.request

ADDRESS = sys.argv[1] if len(sys.argv) > 1 else "127.0.0.1:11434"
RULES = [
    "Answer in one short sentence.",
    "Name no source unless the question asks for one.",
    "Write numbers below twenty as words.",
    "Use the metric system for every quantity.",
    "State plainly when the answer is not known.",
    "Give the common name of a place before any other name.",
    "Keep to the language of the question.",
    "Do not repeat the question.",
]
QUESTIONS = [
    "Which river flows through Vienna?",
    "How many legs has a spider?",
    "What is the highest mountain of Scotland?",
    "Which gas do plants take from the air?",
]


def request(path, body=None):
    """The JSON answer to `body`, or to a GET request without one."""
    data = None if body is None else json.dumps(body).encode()
    headers = {"Content-Type": "application/json"}
    message = urllib.request.Request(f"http://{ADDRESS}{path}", data, headers)
    with urllib.request.urlopen(message) as answer:
        return json.load(answer)


def main():
    model = request("/api/tags")["models"][0]["name"]
    rules = [f"Rule {index}: {rule}" for index, rule in enumerate(RULES * 5, 1)]
    system = "\n".join([f"These are the rules of session {time.time_ns()}.", *rules])
    for question in QUESTIONS:
        body = {
            "model": model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": question},
            ],
            "stream": False,
            "think": False,
            "options": {"num_predict": 40},
        }
        start = time.monotonic()
        answer = request("/api/chat", body)
        elapsed = time.monotonic() - start
        print(
            f"{answer['prompt_eval_count']} prompt tokens, "
            f"{answer.get('prompt_eval_cached_count', 0)} from the cache, others in "
            f"{answer['prompt_eval_duration'] / 1e6:.0f} ms, {elapsed:.2f} s in all: "
            f"{answer['message']['content']!r}"
        )


if __name__ == "__main__":
    main()
