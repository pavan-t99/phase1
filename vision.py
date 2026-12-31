"""Describe figure pages with Qwen2.5-VL (needs GPU). Run: python vision.py   (before build_index.py)"""
import io, json
import config, parse

def main():
    import torch, fitz
    from PIL import Image
    from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration
    from common import sha256
    f = config.DATA / "image_text_by_hash.json"
    done = json.loads(f.read_text()) if f.exists() else {}
    proc = AutoProcessor.from_pretrained(config.VLM, max_pixels=1280 * 28 * 28)
    vlm = Qwen2_5_VLForConditionalGeneration.from_pretrained(config.VLM, torch_dtype=torch.float16, device_map="auto")
    ask = ("Describe only the diagrams, flowcharts, photos, screenshots and posters on this page. Write out words, "
           "numbers and steps inside them, and keep the order of arrows. Do not guess. If only logos, reply NONE.")
    for path in sorted(config.PDF_DIR.glob("*.pdf")):
        h = sha256(path)
        for n in parse.figure_pages(path):
            k = f"{h}|{n}"
            if k in done: continue
            pic = Image.open(io.BytesIO(fitz.open(path)[n-1].get_pixmap(dpi=150).tobytes("png"))).convert("RGB")
            msg = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": ask}]}]
            x = proc(text=[proc.apply_chat_template(msg, tokenize=False, add_generation_prompt=True)],
                     images=[pic], return_tensors="pt").to(vlm.device)
            y = vlm.generate(**x, max_new_tokens=500, do_sample=False)
            done[k] = proc.batch_decode(y[:, x["input_ids"].shape[1]:], skip_special_tokens=True)[0].strip()
            f.write_text(json.dumps(done, ensure_ascii=False)); print(path.name, n)

if __name__ == "__main__": main()
