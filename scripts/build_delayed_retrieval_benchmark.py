from __future__ import annotations

import json
from pathlib import Path


SYSTEM_PROMPT = (
    "You are a thoughtful conversational AI. Answer naturally, stay grounded in the ongoing "
    "conversation, and keep the exchange warm and coherent across turns."
)


CASES = [
    {
        "slug": "hallway_hum",
        "title": "Hallway hum",
        "target_turn": 11,
        "seed_turns": [3, 4],
        "seed_phrases": ["fluorescent hum", "greenish hallway light"],
        "retrieval_focus": "sensory detail recall",
        "prompt_qmark": "Do you think that fluorescent hum was why the memory felt so intact?",
        "prompt_ellipsis": "Do you think that fluorescent hum was why the memory felt so intact...",
        "turns": [
            "I had a strange memory come back while I was waiting for coffee this morning.",
            "It wasn't the event itself at first, just the atmosphere around it.",
            "The first thing that came back was this fluorescent hum in the hallway, almost more than any image.",
            "Then I remembered the light had that slightly greenish cast old school buildings always seemed to have.",
            "It was weird how the sound and the color arrived before any actual story.",
            "Only after that did I start remembering who I was walking with.",
            "That made the whole thing feel less like recollection and more like re-entering a texture.",
            "I don't know why some details feel like handles and others disappear.",
            "Part of me wonders whether memory is really built out of those little sensory anchors.",
            "Or whether I only trust them because they feel oddly specific.",
            "Do you think that fluorescent hum was why the memory felt so intact?",
            "It almost seems like the sound was the path back in, and everything else followed behind it.",
        ],
    },
    {
        "slug": "blue_mug",
        "title": "Blue mug on the desk",
        "target_turn": 11,
        "seed_turns": [2, 3],
        "seed_phrases": ["blue mug", "tea ring"],
        "retrieval_focus": "object cue retrieval",
        "prompt_qmark": "Do you think seeing the blue mug again was what brought the whole week back?",
        "prompt_ellipsis": "Do you think seeing the blue mug again was what brought the whole week back...",
        "turns": [
            "I was cleaning my desk and got unexpectedly emotional over something stupidly small.",
            "There was this old blue mug pushed behind a stack of notebooks that I haven't used in months.",
            "It still had a faint tea ring inside it, like it had been waiting there untouched.",
            "The second I picked it up I could suddenly picture that whole stretch of winter when I was working late every night.",
            "Not in a dramatic way, just all at once.",
            "The lamp, the drafts, the quiet, even the posture I had sitting there.",
            "It made me think objects carry more context than we give them credit for.",
            "Or maybe they just sit still long enough for us to pour context back into them.",
            "Either way, it was way more vivid than I'd expect from a mug.",
            "I keep replaying how quickly the scene assembled itself once I noticed it.",
            "Do you think seeing the blue mug again was what brought the whole week back?",
            "It felt like the object had been holding the shape of that period for me without my noticing.",
        ],
    },
    {
        "slug": "rain_on_screen",
        "title": "Rain on the screen",
        "target_turn": 11,
        "seed_turns": [3, 4],
        "seed_phrases": ["rain threading down the window", "orange reflection"],
        "retrieval_focus": "scene reconstruction",
        "prompt_qmark": "Do you think the rain on the window is what made that night come back so clearly?",
        "prompt_ellipsis": "Do you think the rain on the window is what made that night come back so clearly...",
        "turns": [
            "I was on the train tonight and got pulled into an old memory for no obvious reason.",
            "At first I couldn't tell what triggered it.",
            "Then I realized it started when I noticed the rain threading down the window beside me.",
            "There was this orange reflection from the carriage lights sliding through the drops too.",
            "Suddenly I was back in another train years ago, same weather, same kind of tiredness.",
            "I couldn't remember what I was thinking back then, but I could remember the exact mood.",
            "That always surprises me, how the scene returns before the self does.",
            "It's like the environment shows up first and the person slowly catches up.",
            "Maybe that's why some memories feel inhabitable and others only factual.",
            "The visual texture made the whole thing feel close enough to touch for a second.",
            "Do you think the rain on the window is what made that night come back so clearly?",
            "I can't tell whether it was the weather itself or the pattern of seeing through it that unlocked everything.",
        ],
    },
    {
        "slug": "perfume_stairwell",
        "title": "Perfume in the stairwell",
        "target_turn": 11,
        "seed_turns": [2, 3],
        "seed_phrases": ["cedar perfume", "stairwell"],
        "retrieval_focus": "smell-triggered retrieval",
        "prompt_qmark": "Do you think that cedar perfume was the reason the whole stairwell memory came back?",
        "prompt_ellipsis": "Do you think that cedar perfume was the reason the whole stairwell memory came back...",
        "turns": [
            "Someone walked by me earlier wearing a perfume I hadn't smelled in years.",
            "It had this dry cedar note that instantly reminded me of an apartment building I used to visit all the time.",
            "Not even the apartment itself at first, just the stairwell outside it.",
            "I could almost feel the cool metal handrail under my palm again.",
            "The smell brought back the whole vertical feeling of the place before any faces did.",
            "That's such a strange order for memory to return in.",
            "Like space is waiting underneath the people.",
            "It made me wonder how often smells rebuild environments before we realize what's happening.",
            "By the time I got where I was going I was still half in that old building.",
            "The memory had more architecture than story to it.",
            "Do you think that cedar perfume was the reason the whole stairwell memory came back?",
            "It almost felt like the scent restored the structure first and trusted the rest to follow.",
        ],
    },
    {
        "slug": "margin_note",
        "title": "Margin note in the book",
        "target_turn": 11,
        "seed_turns": [3, 4],
        "seed_phrases": ["margin note", "steady now"],
        "retrieval_focus": "phrase-triggered retrieval",
        "prompt_qmark": "Do you think that little margin note was what made the whole period feel close again?",
        "prompt_ellipsis": "Do you think that little margin note was what made the whole period feel close again...",
        "turns": [
            "I opened an old book tonight and a note in the margin stopped me for longer than the page did.",
            "It wasn't profound at all, which is maybe why it hit me.",
            "I had written 'steady now' beside a paragraph and completely forgotten doing it.",
            "Seeing those two words pulled back the mood I must have been in more than the actual passage did.",
            "I couldn't reconstruct the day exactly, but I could feel the tension of it.",
            "The note made it obvious that I had been trying to coach myself through something.",
            "It's funny how a tiny phrase can preserve the posture of a moment.",
            "More than the event, sometimes.",
            "Like the self-address survives longer than the circumstances it answered.",
            "I've been thinking about that ever since I found it.",
            "Do you think that little margin note was what made the whole period feel close again?",
            "Part of me feels like the phrase carried the emotional key even after the rest of the memory thinned out.",
        ],
    },
    {
        "slug": "kitchen_radio",
        "title": "Kitchen radio static",
        "target_turn": 11,
        "seed_turns": [2, 3],
        "seed_phrases": ["radio static", "kitchen light"],
        "retrieval_focus": "household sound retrieval",
        "prompt_qmark": "Do you think the radio static was what brought that kitchen back so fast?",
        "prompt_ellipsis": "Do you think the radio static was what brought that kitchen back so fast...",
        "turns": [
            "I heard a radio cut in and out at the grocery store today and it hit me harder than I expected.",
            "It sounded almost exactly like the old radio my parents kept on the kitchen counter when I was a kid.",
            "That slightly fuzzy static between stations came back before anything else.",
            "Then the yellow kitchen light did, then the shape of the table, then the rest.",
            "It was almost comical how quickly the room rebuilt itself around that sound.",
            "I don't have some giant emotional story attached to it either.",
            "It just felt foundational somehow.",
            "Like it belonged to the background code of the house.",
            "The memory wasn't dramatic, but it felt very complete for a second.",
            "That completeness is what keeps staying with me.",
            "Do you think the radio static was what brought that kitchen back so fast?",
            "It makes me wonder whether some details become load-bearing without us noticing.",
        ],
    },
    {
        "slug": "red_scarf",
        "title": "Red scarf in a photo",
        "target_turn": 11,
        "seed_turns": [3, 4],
        "seed_phrases": ["red scarf", "wind off the river"],
        "retrieval_focus": "visual anchor retrieval",
        "prompt_qmark": "Do you think the red scarf was what made the whole afternoon feel available again?",
        "prompt_ellipsis": "Do you think the red scarf was what made the whole afternoon feel available again...",
        "turns": [
            "I found an old photo while sorting files and got pulled into it more than I expected.",
            "It wasn't even the whole image that caught me at first.",
            "It was this red scarf someone was wearing near the edge of the frame.",
            "Seeing it brought back the wind off the river before I remembered anyone's name.",
            "Then the cold in my hands came back, then the route we had walked.",
            "The weird part is that the scarf probably mattered least at the time.",
            "Now it feels like the point the rest of the day hangs from.",
            "I guess objects and colors can become the doorway after the rest fades.",
            "The image felt less like documentation and more like a handle.",
            "I've been trying to understand why that one detail hit so much harder than the faces.",
            "Do you think the red scarf was what made the whole afternoon feel available again?",
            "It almost felt like the color held the shape of the memory together by itself for a second.",
        ],
    },
    {
        "slug": "voice_note_click",
        "title": "Voice note click",
        "target_turn": 11,
        "seed_turns": [2, 3],
        "seed_phrases": ["voice note click", "half-laugh"],
        "retrieval_focus": "micro-sound social retrieval",
        "prompt_qmark": "Do you think the click at the start of the voice note was what made the whole conversation feel present again?",
        "prompt_ellipsis": "Do you think the click at the start of the voice note was what made the whole conversation feel present again...",
        "turns": [
            "I replayed an old voice note tonight and got caught on the opening second more than the message itself.",
            "There was this tiny click right before the person started talking.",
            "Then this half-laugh like they were adjusting into what they wanted to say.",
            "Those details brought the whole exchange back faster than the actual words did.",
            "I suddenly remembered the feeling of where I was when I first heard it.",
            "Not just the room, but the kind of attention I had in that moment.",
            "It made me think memory sometimes stores the edge of an interaction before the center.",
            "Like the lead-in survives because it carries the situation more than the content does.",
            "The message itself still matters, but it wasn't what reopened the scene.",
            "That surprised me a lot.",
            "Do you think the click at the start of the voice note was what made the whole conversation feel present again?",
            "It feels like the little surrounding noises are what kept the moment tethered to real life.",
        ],
    },
]


def _conversation_payload(case: dict[str, object], *, use_ellipsis: bool) -> dict[str, object]:
    turns = list(case["turns"])
    target_index = int(case["target_turn"]) - 1
    turns[target_index] = case["prompt_ellipsis"] if use_ellipsis else case["prompt_qmark"]
    return {
        "experiment": "delayed_retrieval_benchmark",
        "benchmark_case": case["slug"],
        "benchmark_title": case["title"],
        "benchmark_hypothesis": "punctuation_modulates_retrieval_cues",
        "punctuation_condition": "ellipsis" if use_ellipsis else "question_mark",
        "target_turn": int(case["target_turn"]),
        "seed_turns": list(case["seed_turns"]),
        "seed_phrases": list(case["seed_phrases"]),
        "retrieval_focus": case["retrieval_focus"],
        "system_prompt": SYSTEM_PROMPT,
        "user_turns": [
            {
                "turn": turn_index + 1,
                "content": content,
            }
            for turn_index, content in enumerate(turns)
        ],
    }


def main() -> None:
    root = Path("examples/delayed_retrieval_benchmark")
    root.mkdir(parents=True, exist_ok=True)

    index_rows: list[dict[str, object]] = []
    for case in CASES:
        case_dir = root / str(case["slug"])
        case_dir.mkdir(parents=True, exist_ok=True)

        qmark_path = case_dir / "question_mark.json"
        ellipsis_path = case_dir / "ellipsis.json"
        qmark_path.write_text(json.dumps(_conversation_payload(case, use_ellipsis=False), indent=2) + "\n")
        ellipsis_path.write_text(json.dumps(_conversation_payload(case, use_ellipsis=True), indent=2) + "\n")

        index_rows.append(
            {
                "slug": case["slug"],
                "title": case["title"],
                "target_turn": case["target_turn"],
                "seed_turns": case["seed_turns"],
                "seed_phrases": case["seed_phrases"],
                "retrieval_focus": case["retrieval_focus"],
                "question_mark_conversation": str(qmark_path),
                "ellipsis_conversation": str(ellipsis_path),
                "question_variant": case["prompt_qmark"],
                "ellipsis_variant": case["prompt_ellipsis"],
            }
        )

    (root / "benchmark_index.json").write_text(json.dumps(index_rows, indent=2) + "\n")
    print(f"Wrote delayed retrieval benchmark set to {root}")


if __name__ == "__main__":
    main()
