"""Draft candidate "unaffected" questions with an LLM, for annotators to verify.

    pip install anthropic        # or: pip install openai
    set ANTHROPIC_API_KEY=...    # or OPENAI_API_KEY
    python annot_llm_draft.py --pack annotation_pack --provider anthropic --model <model-name>
    python annot_llm_draft.py --pack annotation_pack --provider openai --model <model-name>

Reads annotation_pack/llm_requests.jsonl, writes annotation_pack/llm_drafts.jsonl
(one line per item: {"custom_id", "questions": [...]}) and resumes if interrupted.
--with-images also sends the clean and misleading PNGs (the data table is always sent).
Then rebuild the pack with:  python annot_make_pack.py ... --drafts annotation_pack/llm_drafts.jsonl

Tip: use a different model from the ones you will evaluate, so drafts don't favour them.
"""
import argparse
import base64
import json
import os
import re
import time


def parse(text):
    text = re.sub(r"^```(?:json)?|```$", "", text.strip(), flags=re.M).strip()
    start, end = text.find("{"), text.rfind("}")
    return json.loads(text[start:end + 1])["questions"]


def call_anthropic(client, model, req, with_images):
    content = []
    if with_images:
        for p in req["images"]:
            if os.path.exists(p) and os.path.getsize(p):
                content.append({"type": "image", "source": {"type": "base64", "media_type": "image/png",
                                                            "data": base64.b64encode(open(p, "rb").read()).decode()}})
    content.append({"type": "text", "text": req["user"]})
    r = client.messages.create(model=model, max_tokens=2000, system=req["system"],
                               messages=[{"role": "user", "content": content}])
    return "".join(b.text for b in r.content if getattr(b, "type", "") == "text")


def call_openai(client, model, req, with_images):
    content = [{"type": "text", "text": req["user"]}]
    if with_images:
        for p in req["images"]:
            if os.path.exists(p) and os.path.getsize(p):
                content.append({"type": "image_url", "image_url": {
                    "url": "data:image/png;base64," + base64.b64encode(open(p, "rb").read()).decode()}})
    r = client.chat.completions.create(model=model, response_format={"type": "json_object"},
                                       messages=[{"role": "system", "content": req["system"]},
                                                 {"role": "user", "content": content}])
    return r.choices[0].message.content


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pack", default="annotation_pack")
    ap.add_argument("--provider", choices=["anthropic", "openai"], required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--with-images", action="store_true")
    ap.add_argument("--limit", type=int, default=0, help="only the first N items (for a trial run)")
    a = ap.parse_args()

    if a.provider == "anthropic":
        import anthropic
        client, call = anthropic.Anthropic(), call_anthropic
    else:
        import openai
        client, call = openai.OpenAI(), call_openai

    out_path = f"{a.pack}/llm_drafts.jsonl"
    done = set()
    if os.path.exists(out_path):
        done = {json.loads(l)["custom_id"] for l in open(out_path, encoding="utf-8")}
    reqs = [json.loads(l) for l in open(f"{a.pack}/llm_requests.jsonl", encoding="utf-8")]
    if a.limit:
        reqs = reqs[:a.limit]
    with open(out_path, "a", encoding="utf-8") as f:
        for i, req in enumerate(reqs, 1):
            if req["custom_id"] in done:
                continue
            for attempt in range(3):
                try:
                    qs = parse(call(client, a.model, req, a.with_images))
                    break
                except Exception as e:  # retry on API or JSON errors
                    print(f"  {req['custom_id']} attempt {attempt + 1} failed: {e}")
                    time.sleep(2 * (attempt + 1))
            else:
                qs = []
            f.write(json.dumps({"custom_id": req["custom_id"], "questions": qs}, ensure_ascii=False) + "\n")
            f.flush()
            print(f"{i}/{len(reqs)} {req['custom_id']}: {len(qs)} drafts")


if __name__ == "__main__":
    main()
