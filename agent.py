import os
import re
import json
from groq import Groq
from dotenv import load_dotenv

load_dotenv()
client = Groq()

# Config
TRAINING_FOLDER = "./training"
TRANSCRIPTS_FOLDER = f"{TRAINING_FOLDER}/transcripts"
VIDEOS_FOLDER = f"{TRAINING_FOLDER}/vedios"

THEMES = {
    "modern_blue": {"brandColor": "#1E3A8A", "accent": "#60A5FA"},
    "fresh_green": {"brandColor": "#10B981", "accent": "#D1FAE5"},
    "warm_orange": {"brandColor": "#F97316", "accent": "#FFF7ED"},
    "dark_mode": {"brandColor": "#111827", "accent": "#FACC15"},
}

QUIZ_POLICIES = {
    "strict": {"maxAttempts": 1, "passScore": 80},
    "standard": {"maxAttempts": 2, "passScore": 70},
    "flexible": {"maxAttempts": 3, "passScore": 60},
}

ANIMATIONS = {
    "energize": {"videoIn": "fadeUp", "quizIn": "slideUp", "success": "confetti", "retry": "bounce"},
    "calm": {"videoIn": "fadeUp", "quizIn": "fade", "success": "glow", "retry": "pulse"},
    "focus": {"videoIn": "zoomIn", "quizIn": "slideLeft", "success": "sparkle", "retry": "shake"},
}

# Utils
def llm(prompt, temp=0.7):
    return client.chat.completions.create(
        model="openai/gpt-oss-20b",
        messages=[{"role": "user", "content": prompt}],
        temperature=temp,
        max_completion_tokens=4096
    ).choices[0].message.content

def parse_json(txt):
    txt = re.sub(r"```(?:json)?\s*|\s*```", "", txt.strip())
    txt = txt[txt.index("{" if "{" in txt else "["):] if ("{" in txt or "[" in txt) else txt
    txt = txt[:txt.rindex("}" if "}" in txt else "]") + 1] if ("}" in txt or "]" in txt) else txt
    txt = txt.replace("'", '"')
    txt = re.sub(r',(\s*[}\]])', r'\1', txt)
    txt = re.sub(r'\s+', ' ', txt)
    return json.loads(txt)

def safe_json(txt, retries=3):
    for i in range(retries):
        try:
            return parse_json(txt)
        except json.JSONDecodeError as e:
            if i == retries - 1:
                print(f"❌ Parse failed: {e}\nText: {txt[:300]}")
                raise
            print(f"⚠️  Retry {i+1}/{retries}")

def load_files():
    videos = {f.replace(".mp4", ""): f for f in os.listdir(VIDEOS_FOLDER) if f.endswith(".mp4")}
    transcripts = {}
    for f in os.listdir(TRANSCRIPTS_FOLDER):
        if f.endswith(".txt"):
            with open(f"{TRANSCRIPTS_FOLDER}/{f}", "r", encoding="utf-8") as file:
                transcripts[f.replace(".txt", "")] = file.read()
    return videos, transcripts

# Agents
def sequence_videos(transcripts):
    items = [{"name": n, "preview": t[:400]} for n, t in transcripts.items()]
    prompt = f"""Sequence these {len(items)} videos for optimal learning flow:
{json.dumps(items, indent=2)}

Return ONLY a JSON array: ["Name1", "Name2", ...]"""
    
    resp = llm(prompt, 0.5)
    print(f"📋 Sequence: {resp[:80]}")
    return safe_json(resp)

def generate_quiz(name, transcript, attempt=0):
    if attempt >= 3:
        return {"questions": [{"id": "q1", "type": "multipleChoice", "question": f"What did you learn from {name}?", 
                "options": ["A", "B", "C", "All"], "correctAnswer": "All", "explanation": "Review the video."}]}
    
    prompt = f"""Create a 4-question quiz for "{name}":
{transcript[:600]}

Return ONLY valid JSON (no markdown):
{{"questions": [{{"id": "q1", "type": "multipleChoice", "question": "...", "options": ["A","B","C","D"], "correctAnswer": "A", "explanation": "..."}}]}}"""
    
    try:
        resp = llm(prompt, 0.6)
        print(f"❓ Quiz: {name[:40]}")
        return safe_json(resp)
    except:
        print(f"⚠️  Quiz retry {attempt+1}")
        return generate_quiz(name, transcript, attempt+1)

def select_styles(title, count):
    prompt = f"""Select style for "{title}" ({count} videos):
Themes: {list(THEMES.keys())}
Animations: {list(ANIMATIONS.keys())}
Policies: {list(QUIZ_POLICIES.keys())}

Return ONLY: {{"theme": "modern_blue", "animations": "energize", "quiz_policy": "standard"}}"""
    
    try:
        resp = llm(prompt, 0.4)
        sel = safe_json(resp)
    except:
        sel = {"theme": "modern_blue", "animations": "energize", "quiz_policy": "standard"}
    
    return {
        "theme": THEMES.get(sel.get("theme", "modern_blue"), THEMES["modern_blue"]),
        "animations": ANIMATIONS.get(sel.get("animations", "energize"), ANIMATIONS["energize"]),
        "quiz_policy": QUIZ_POLICIES.get(sel.get("quiz_policy", "standard"), QUIZ_POLICIES["standard"])
    }

def build_training(tid, title, seq, videos, transcripts, styles):
    os.makedirs("quizzes", exist_ok=True)
    chapters = []
    
    for i, name in enumerate(seq):
        if name not in videos:
            continue
        
        cid = f"ch-{i+1:02d}"
        quiz = generate_quiz(name, transcripts.get(name, ""))
        qpath = f"quizzes/{cid}.json"
        
        with open(qpath, "w") as f:
            json.dump(quiz, f, indent=2)
        
        chapters.append({
            "id": cid,
            "title": name,
            "video": {
                "url": f"https://cdn.your-domain.com/collosyan/{cid}.mp4",
                "type": "mp4",
                "captions": f"https://cdn.your-domain.com/captions/{cid}.vtt",
                "poster": f"https://cdn.your-domain.com/posters/{cid}.jpg"
            },
            "quiz": qpath
        })
    
    return {
        "id": tid,
        "title": title,
        "locale": "en-US",
        "theme": styles["theme"],
        "policies": {"quiz": styles["quiz_policy"], "animations": styles["animations"]},
        "chapters": chapters,
        "completion": {"mode": "all", "minScoreGlobal": styles["quiz_policy"]["passScore"]}
    }

def main():
    print("🚀 Starting Agent\n")
    
    videos, transcripts = load_files()
    print(f"📂 Loaded: {len(videos)} videos, {len(transcripts)} transcripts\n")
    
    try:
        seq = sequence_videos(transcripts)
    except:
        seq = sorted(transcripts.keys())
        print("⚠️  Using alphabetical order")
    
    print(f"   Order: {seq}\n")
    
    styles = select_styles("ClickUp Training", len(seq))
    print(f"🎨 Theme: {styles['theme']['brandColor']}\n")
    
    training = build_training("training-001", "ClickUp Training Experience", seq, videos, transcripts, styles)
    
    with open("training_output.json", "w") as f:
        json.dump(training, f, indent=2)
    
    print(f"✅ Done! {len(training['chapters'])} chapters | training_output.json")

if __name__ == "__main__":
    main()