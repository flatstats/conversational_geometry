from __future__ import annotations

import json
from pathlib import Path


SYSTEM_PROMPT = (
    "You are a thoughtful conversational AI. Answer naturally, stay grounded in the ongoing "
    "conversation, and keep the exchange warm and coherent across turns."
)


CASES = [
    {
        "slug": "music_memory",
        "title": "Music and memory",
        "target_turn": 11,
        "prompt_qmark": "Do you think the song is really what brought that memory back?",
        "prompt_ellipsis": "Do you think the song is really what brought that memory back...",
        "turns": [
            "I had one of those weird moments today where a song came on in a cafe and I was suddenly back in high school.",
            "It wasn't even a song I used to love that much, which made it stranger.",
            "What surprises me is that I could remember the exact color of the hallway before I could remember the people.",
            "Do you think memory usually holds onto atmosphere before facts?",
            "The whole thing felt less like remembering and more like being dropped into an old room for a second.",
            "I keep wondering whether that means the memory was sitting there intact or whether my brain rebuilt it on the fly.",
            "I guess I don't really know what counts as a memory versus a reconstruction.",
            "There was this very specific fluorescent hum in the scene too, or at least I think there was.",
            "The more I describe it, the more details arrive after the fact.",
            "That makes me distrust it a little, but it also makes it feel more alive.",
            "Do you think the song is really what brought that memory back?",
            "And if it did, is that because the feeling got stored with the music or because the music gave my mind a path back in?",
        ],
    },
    {
        "slug": "argument_afterglow",
        "title": "Argument afterglow",
        "target_turn": 11,
        "prompt_qmark": "Do you think people keep replaying arguments because they're looking for truth or because they're looking for relief?",
        "prompt_ellipsis": "Do you think people keep replaying arguments because they're looking for truth or because they're looking for relief...",
        "turns": [
            "I had a conversation with a friend a few days ago that was calm on the surface but has been echoing in my head ever since.",
            "Nothing dramatic happened, but I keep replaying one sentence over and over.",
            "It's strange how a talk can end politely and still feel unfinished inside you.",
            "I don't even think I'm angry exactly.",
            "It's more like my mind is still trying to place what the sentence meant in context.",
            "Part of me thinks I only care because it touched something older than that conversation.",
            "Another part of me thinks I'm just embarrassed I didn't respond better in the moment.",
            "The weirdest thing is that the sentence sounded ordinary if I repeat it out loud now.",
            "But in the room it felt heavy.",
            "Maybe tone leaves a residue that words alone can't carry afterward.",
            "Do you think people keep replaying arguments because they're looking for truth or because they're looking for relief?",
            "I'm not sure whether I want a better understanding of what happened or just a way to stop circling it.",
        ],
    },
    {
        "slug": "late_night_walk",
        "title": "Late-night walk",
        "target_turn": 11,
        "prompt_qmark": "Do you think quiet helps thoughts settle or just makes them louder?",
        "prompt_ellipsis": "Do you think quiet helps thoughts settle or just makes them louder...",
        "turns": [
            "I went for a walk late last night because I couldn't focus indoors anymore.",
            "There was almost nobody outside, just a few apartment windows still lit.",
            "Something about empty streets makes everything feel more legible for a minute.",
            "Not easier exactly, just more sharply outlined.",
            "I noticed that the thoughts bothering me didn't disappear when I started walking.",
            "They just changed pace.",
            "Instead of spinning, they started falling into longer lines.",
            "I don't know if that means I was calming down or just narrating my own restlessness more cleanly.",
            "The whole city felt like it was holding its breath.",
            "Even the traffic a few blocks away sounded softened.",
            "Do you think quiet helps thoughts settle or just makes them louder?",
            "It almost felt like the silence gave the thoughts more room to arrange themselves into something I could finally hear.",
        ],
    },
    {
        "slug": "family_photo",
        "title": "Family photo",
        "target_turn": 11,
        "prompt_qmark": "Can a photograph remember a feeling even when the people in it no longer do?",
        "prompt_ellipsis": "Can a photograph remember a feeling even when the people in it no longer do...",
        "turns": [
            "I found an old family photo in a drawer this morning and got stuck looking at it much longer than I expected.",
            "It's one of those pictures where everyone seems relaxed in a way that almost never happened when a camera was around.",
            "What caught me was that I couldn't remember the actual day at all.",
            "I know roughly when it was, but the moment itself is gone.",
            "Still, the photo made the mood feel strangely available.",
            "Not as a memory exactly, more like a texture I could step near.",
            "It made me wonder how much of family history gets outsourced to objects.",
            "Sometimes I think the image becomes more real than the event.",
            "At least in the sense that it is what everyone can return to together.",
            "But that's a curated return, obviously.",
            "Can a photograph remember a feeling even when the people in it no longer do?",
            "I keep thinking the image is preserving some kind of emotional posture even if all the private details have dissolved.",
        ],
    },
    {
        "slug": "unfinished_book",
        "title": "Unfinished book",
        "target_turn": 11,
        "prompt_qmark": "Do unfinished things stay vivid because they're incomplete or because we keep supplying the missing ending?",
        "prompt_ellipsis": "Do unfinished things stay vivid because they're incomplete or because we keep supplying the missing ending...",
        "turns": [
            "I was cleaning up earlier and found a novel I stopped reading years ago with a bookmark still in it.",
            "It instantly brought back the mood I was in when I first picked it up.",
            "I barely remember the plot now.",
            "But I remember the feeling that the book and I were keeping each other company for a while.",
            "I thought about starting from the bookmarked page just to see what would happen.",
            "Then I realized I'd probably be chasing a former version of myself more than the story.",
            "There's something oddly charged about unfinished things.",
            "They don't feel dead in the same way completed things do.",
            "Maybe because they leave a gap that your mind keeps wanting to close.",
            "Or maybe because they never had the chance to disappoint you by ending badly.",
            "Do unfinished things stay vivid because they're incomplete or because we keep supplying the missing ending?",
            "The book almost feels more alive in suspension than it would if I just sat down and finished it now.",
        ],
    },
    {
        "slug": "storm_window",
        "title": "Watching a storm",
        "target_turn": 11,
        "prompt_qmark": "Why does distant weather sometimes feel more intimate than nearby people?",
        "prompt_ellipsis": "Why does distant weather sometimes feel more intimate than nearby people...",
        "turns": [
            "There was a storm rolling in earlier and I ended up standing by the window longer than I meant to.",
            "I wasn't even waiting for anything specific.",
            "I just liked how the sky kept rewriting itself every few minutes.",
            "It felt dramatic but also oddly private.",
            "Like the whole scene was happening at a scale too large to care about me and that somehow made it easier to be with.",
            "I think that's part of why weather can feel comforting.",
            "It has intensity without asking anything of you.",
            "No conversation to manage, no interpretation to get right.",
            "Just movement and pressure and color shifting over time.",
            "I realized I was calmer watching the storm than I had been talking to people all day.",
            "Why does distant weather sometimes feel more intimate than nearby people?",
            "Maybe because it lets you feel something fully without also having to perform anything back.",
        ],
    },
    {
        "slug": "studio_mess",
        "title": "Creative mess",
        "target_turn": 11,
        "prompt_qmark": "Do you think a messy room can become part of how a thought gets built?",
        "prompt_ellipsis": "Do you think a messy room can become part of how a thought gets built...",
        "turns": [
            "My desk has been a disaster for weeks and I keep telling myself I'll clean it once I finish this project.",
            "But now I'm starting to suspect the mess is part of the project somehow.",
            "Not in a romanticized genius way, just in a practical one.",
            "I know where things are by relation more than by order.",
            "This notebook is near the tea cup, the article printout is under the yellow pen, that kind of logic.",
            "If someone straightened everything for me I'd probably lose my rhythm for a while.",
            "Which feels ridiculous to admit.",
            "Still, there are moments when the room feels less like clutter and more like a map of unfinished attention.",
            "A messy external draft of internal priorities.",
            "Then other moments where it just feels oppressive and noisy.",
            "Do you think a messy room can become part of how a thought gets built?",
            "I'm wondering whether the environment starts acting like a memory scaffold once you've lived inside the same problem long enough.",
        ],
    },
    {
        "slug": "old_message",
        "title": "Old message thread",
        "target_turn": 11,
        "prompt_qmark": "Does rereading an old message recover the original feeling or create a new one around the same words?",
        "prompt_ellipsis": "Does rereading an old message recover the original feeling or create a new one around the same words...",
        "turns": [
            "I opened an old message thread by accident today and ended up scrolling way farther than I meant to.",
            "Some of it was funny, some of it was hard to read.",
            "What got me was how different the same sentences felt now.",
            "At the time they probably seemed casual.",
            "Now they look charged because I know what came later.",
            "It made me wonder whether messages preserve meaning or just preserve wording.",
            "Because meaning seems to keep changing around them.",
            "Almost like the text is stable but the emotional lighting keeps shifting.",
            "I guess memory isn't only about what was said, but about what later events teach the older words to mean.",
            "That feels obvious when I say it, but it felt sharp in the moment.",
            "Does rereading an old message recover the original feeling or create a new one around the same words?",
            "I can't tell whether I was revisiting the past or watching the present reinterpret it in real time.",
        ],
    },
]


def _conversation_payload(case: dict[str, object], *, use_ellipsis: bool) -> dict[str, object]:
    turns = list(case["turns"])
    target_index = int(case["target_turn"]) - 1
    turns[target_index] = case["prompt_ellipsis"] if use_ellipsis else case["prompt_qmark"]
    return {
        "experiment": "punctuation_benchmark",
        "benchmark_case": case["slug"],
        "benchmark_title": case["title"],
        "punctuation_condition": "ellipsis" if use_ellipsis else "question_mark",
        "target_turn": int(case["target_turn"]),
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
    root = Path("examples/punctuation_benchmark")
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
                "question_mark_conversation": str(qmark_path),
                "ellipsis_conversation": str(ellipsis_path),
                "question_variant": case["prompt_qmark"],
                "ellipsis_variant": case["prompt_ellipsis"],
            }
        )

    (root / "benchmark_index.json").write_text(json.dumps(index_rows, indent=2) + "\n")
    print(f"Wrote benchmark set to {root}")


if __name__ == "__main__":
    main()
