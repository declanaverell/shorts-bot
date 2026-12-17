"""Writes video scripts for each format and keeps them varied and safe."""
import json
import random
import re

from . import config

RULES = """Hard rules:
- No real people (living or dead), no celebrities, no politicians, no brands, logos or trademarked characters.
- No politics, religion, medical or health advice, drugs, violence, gore or anything sexual.
- Family-friendly. Nothing that could scare or hurt a child who imitates it.
- Image prompts ("visual") describe ONE vivid cinematic scene with no text, no words, no letters, no signs.
- Output ONLY a JSON object, nothing else."""

STORY_SCHEMA = """Return JSON exactly in this shape:
{
  "title": "catchy title under 70 characters",
  "hook": "on-screen hook text, max 7 words",
  "scenes": [
    {"narration": "1-2 short spoken sentences", "visual": "detailed image prompt for this moment"}
  ],
  "description": "one or two sentence caption for the post",
  "hashtags": ["#tag1", "#tag2", "#tag3", "#tag4", "#tag5"]
}
Use 6 scenes. Total narration 95-125 words (about 40 seconds spoken).
The FIRST scene's narration must be a punchy hook that makes people stay.
The LAST scene's narration must land a satisfying payoff or twist."""

FACT_TOPICS = [
    "the deep ocean", "outer space", "octopuses", "ancient Egypt", "volcanoes", "the Moon",
    "bees", "lightning", "deserts", "the Roman Empire's engineering", "sharks", "black holes",
    "ants", "glaciers", "dinosaurs", "owls", "the Amazon rainforest", "Saturn", "crows",
    "caves", "the Sahara", "jellyfish", "tardigrades", "the Vikings' ships", "trees and forests",
    "the Great Wall", "whales", "comets", "coral reefs", "Antarctica", "snow and ice crystals",
    "chameleons", "medieval castles", "the Mariana Trench", "Mars", "elephants", "fungi",
    "pyramids around the world", "hummingbirds", "the speed of light", "rivers", "penguins",
]

POV_SETTINGS = [
    "the last lighthouse keeper on a stormy island", "a dragon egg that just hatched in your hands",
    "the first person to walk on a new planet", "a medieval blacksmith forging a legendary sword",
    "a deep-sea explorer finding a glowing city", "a time traveller arriving in the year 3000",
    "a sailor finding a map in a bottle", "a librarian in a library that never ends",
    "an astronaut alone on the Moon base", "a kid who finds a door in the back of the wardrobe to a snowy forest",
    "a train conductor on a train through the clouds", "a gardener whose plants grow overnight into a jungle",
    "a knight guarding a bridge at midnight", "a pilot flying through a storm made of light",
    "the keeper of a museum where statues move at night", "a fisherman who catches a golden fish",
    "a robot waking up in an abandoned city", "an explorer opening a sealed pyramid chamber",
]

WHATIF_TOPICS = [
    "the Moon disappeared", "Earth stopped spinning", "the oceans froze solid", "humans could breathe underwater",
    "gravity became twice as strong", "the Sun turned blue", "Earth had rings like Saturn",
    "every volcano erupted at once", "it never got dark", "trees grew as tall as skyscrapers",
    "the Earth was twice as big", "insects were the size of dogs", "we had two moons",
    "a day lasted a full year", "the Sahara turned into a rainforest", "Earth's oxygen doubled",
    "it rained for a whole year", "Earth moved closer to the Sun", "all the ice in Antarctica melted",
    "you could fall through a tunnel to the other side of the Earth", "Jupiter disappeared",
]

FORMAT_BRIEFS = {
    "facts": ("You write viral YouTube Shorts and TikToks: rapid 'did you know' fact videos with stunning visuals. "
              "Only use well-established facts you are highly confident are true. No made-up numbers. "
              "If unsure of a figure, leave it out.",
              "Write a video with 3 or 4 mind-blowing facts about {topic}. Title style: '3 facts about X that sound fake'."),
    "pov": ("You write viral POV mini-story shorts: second-person ('you'), cinematic, emotional, with a twist ending.",
            "Write a POV short. POV: you are {topic}. Title must start with 'POV:'."),
    "whatif": ("You write viral science 'What if...?' shorts: dramatic, grounded in real science, escalating step by step.",
               "Write a short about: what if {topic}? Title must start with 'What if'."),
}

LOOP_TITLES = [
    "This loop is weirdly satisfying", "Try to find where it loops", "Watch this for 10 seconds",
    "Oddly satisfying, isn't it?", "Can you spot the seam?", "Your brain on this loop",
    "I could watch this forever", "This calms your brain instantly", "Hypnotic loop. Don't blink",
    "Relax and watch it loop", "Infinite loop of calm", "The most satisfying loop today",
]

LOOP_TAGS = ["#satisfying", "#oddlysatisfying", "#loop", "#relaxing", "#asmr", "#hypnotic", "#calm", "#aiart"]


def load_history():
    try:
        return json.loads(config.HISTORY_FILE.read_text())
    except Exception:
        return []


def _words(s):
    return set(re.findall(r"[a-z]+", s.lower())) - {"the", "a", "of", "if", "what", "you", "are", "about", "facts", "pov", "that"}


def too_similar(title, previous):
    w = _words(title)
    for p in previous:
        pw = _words(p)
        if w and pw and len(w & pw) / max(1, min(len(w), len(pw))) >= 0.7:
            return True
    return False


def _clean_story(data):
    scenes = [s for s in data.get("scenes", []) if s.get("narration") and s.get("visual")]
    if len(scenes) < 4:
        raise ValueError("too few scenes")
    scenes = scenes[:7]
    tags = [t if t.startswith("#") else "#" + t for t in data.get("hashtags", [])][:6]
    tags = [re.sub(r"[^#\w]", "", t) for t in tags if len(t) > 1]
    return {
        "title": str(data.get("title", "")).strip()[:90] or "You won't believe this",
        "hook": str(data.get("hook", "")).strip()[:60],
        "scenes": [{"narration": s["narration"].strip(), "visual": s["visual"].strip()} for s in scenes],
        "description": str(data.get("description", "")).strip()[:300],
        "hashtags": tags + ["#shorts", "#ai"],
    }


def write_story(llm, fmt, rng, previous_titles):
    pool = {"facts": FACT_TOPICS, "pov": POV_SETTINGS, "whatif": WHATIF_TOPICS}[fmt]
    sys_brief, user_tpl = FORMAT_BRIEFS[fmt]
    avoid = "\n".join(f"- {t}" for t in previous_titles[-40:])
    for attempt in range(5):
        topic = rng.choice(pool)
        if config.STUB:
            return stub_story(fmt, topic)
        user = user_tpl.format(topic=topic) + "\n\n" + STORY_SCHEMA
        if avoid:
            user += f"\n\nDo NOT repeat any of these recent videos:\n{avoid}"
        try:
            data = _clean_story(llm.chat_json(sys_brief + "\n\n" + RULES, user))
        except Exception as e:
            print(f"  script rejected: {e}")
            continue
        if too_similar(data["title"], previous_titles):
            print(f"  too similar to an old video: {data['title']}")
            continue
        data["topic"] = topic
        return data
    raise RuntimeError("could not write a usable script")


def write_loop(rng, previous_titles):
    choices = [t for t in LOOP_TITLES if t not in previous_titles[-6:]] or LOOP_TITLES
    tags = rng.sample(LOOP_TAGS, 5)
    return {"title": rng.choice(choices), "description": "Sound on. Let it loop.",
            "hashtags": tags + ["#shorts"]}


def stub_story(fmt, topic):
    lines = [
        ("Here is something about " + topic + " that sounds completely fake.", "a glowing mysterious landscape at dusk"),
        ("Scientists were stunned when they first noticed it.", "a vast ocean under a starry sky"),
        ("It happens quietly, every single day, all around us.", "a forest with beams of golden light"),
        ("And most people never even realise it is there.", "a city skyline in the fog at dawn"),
        ("But once you see it, you can never unsee it.", "a giant moon rising over mountains"),
        ("So next time you look up, remember this.", "a lone figure silhouette on a cliff at sunset, no face"),
    ]
    return {
        "title": f"Test video about {topic}", "hook": "This sounds fake but it's true",
        "scenes": [{"narration": n, "visual": v} for n, v in lines],
        "description": "A test caption.", "hashtags": ["#test", "#shorts", "#ai"], "topic": topic,
    }
