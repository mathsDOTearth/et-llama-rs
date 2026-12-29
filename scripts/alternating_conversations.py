#!/usr/bin/env python3
"""Holds two conversations in alternation with a running `et-llama serve`.

    alternating_conversations.py [address]

The address is 127.0.0.1:11434 by default. For each answer the number of prompt
tokens, the number of them taken from the cache and the answer are printed. From
the second turn of each conversation the cached number is above zero if the
server retains both conversations (`--conversations`), and zero if it retains
one.
"""

import json
import sys
import urllib.request

ADDRESS = sys.argv[1] if len(sys.argv) > 1 else "127.0.0.1:11434"
QUESTIONS = [
    [
        "Name the capital of Norway in one sentence.",
        "And which sea is nearest to it?",
        "Repeat your first answer.",
    ],
    [
        "Name three prime numbers above twenty.",
        "Add the first two of them.",
        "Repeat your first answer.",
    ],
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
    conversations = [[] for _ in QUESTIONS]
    for turn in range(len(QUESTIONS[0])):
        for index, messages in enumerate(conversations):
            messages.append({"role": "user", "content": QUESTIONS[index][turn]})
            answer = request(
                "/api/chat",
                {
                    "model": model,
                    "stream": False,
                    "think": False,
                    "messages": messages,
                    "options": {"num_predict": 48},
                },
            )
            messages.append(answer["message"])
            print(
                f"conversation {index}, turn {turn + 1}: "
                f"{answer['prompt_eval_count']} prompt tokens, "
                f"{answer['prompt_eval_cached_count']} cached: "
                f"{answer['message']['content']!r}",
                flush=True,
            )


main()
