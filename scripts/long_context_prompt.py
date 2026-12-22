#!/usr/bin/env python3
"""Prints a long retrieval prompt in the Llama 3 chat template.

The prompt lists what each of a number of lockers holds (a colour and an
object, chosen by a fixed linear congruential sequence, so that the text is
the same on every host) and then asks what three of them hold: one near the
start, one near the middle and one near the end. Answering requires attention
over thousands of positions, at which the rotary frequency factors of Llama 3
(`rope_freqs.weight`) change the angles of the low-frequency pairs by radians.

Command substitution removes the trailing blank line of the template, so the
caller appends it:

    prompt="$(python3 scripts/long_context_prompt.py)"$'\\n\\n'
"""

import argparse
import sys

COLOURS = [
    "red", "orange", "yellow", "green", "blue", "purple", "brown", "black",
    "white", "grey", "silver", "golden",
]
OBJECTS = [
    "umbrella", "teapot", "compass", "lantern", "violin", "hammer", "kettle",
    "telescope", "candle", "basket", "helmet", "notebook", "scarf", "clock",
    "bicycle bell", "chess set", "saucepan", "paintbrush", "fishing rod",
    "camera", "globe", "harmonica", "trowel", "padlock",
]


def contents(count):
    """Colour and object of each locker, from a fixed sequence."""
    state = 12345
    result = []
    for _ in range(count):
        state = (1103515245 * state + 12345) % 2**31
        colour = COLOURS[(state >> 8) % len(COLOURS)]
        state = (1103515245 * state + 12345) % 2**31
        thing = OBJECTS[(state >> 8) % len(OBJECTS)]
        result.append((colour, thing))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--lockers", type=int, default=480,
                        help="number of lockers listed (default: 480)")
    arguments = parser.parse_args()
    count = arguments.lockers
    if count < 3:
        parser.error("--lockers must be at least 3")
    lockers = contents(count)
    asked = [2, count // 2, count - 3]
    lines = [
        f"The following register lists the contents of {count} lockers.",
        "",
    ]
    lines += [
        f"Locker {number}: one {colour} {thing}."
        for number, (colour, thing) in enumerate(lockers, start=1)
    ]
    lines += [
        "",
        "Using only the register above, state what lockers "
        f"{asked[0] + 1}, {asked[1] + 1} and {asked[2] + 1} contain, "
        "one locker per line.",
    ]
    body = "\n".join(lines)
    print(
        "<|start_header_id|>user<|end_header_id|>\n\n"
        + body
        + "<|eot_id|><|start_header_id|>assistant<|end_header_id|>",
        end="",
    )
    expected = ", ".join(
        f"{index + 1}: {lockers[index][0]} {lockers[index][1]}" for index in asked
    )
    print(f"expected answer: {expected}", file=sys.stderr)


if __name__ == "__main__":
    main()
