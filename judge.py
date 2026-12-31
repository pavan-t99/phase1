"""RAGAS scores with a second model. Separate environment: pip install -r requirements-ragas.txt
   python judge.py data/outputs/answers_<...>.csv"""
import asyncio, sys
import numpy as np, pandas as pd, torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from langchain_core.outputs import Generation, LLMResult
from ragas.llms.base import BaseRagasLLM
from ragas.dataset_schema import SingleTurnSample
from ragas.metrics import Faithfulness, LLMContextPrecisionWithReference, LLMContextRecall

M = "microsoft/Phi-4-mini-instruct"
tok = AutoTokenizer.from_pretrained(M)
llm = AutoModelForCausalLM.from_pretrained(M, torch_dtype=torch.float16, device_map="auto")

class Judge(BaseRagasLLM):
    def generate_text(self, prompt, n=1, temperature=None, stop=None, callbacks=None):
        x = tok.apply_chat_template([{"role": "user", "content": prompt.to_string()}], add_generation_prompt=True,
                                    return_tensors="pt", return_dict=True).to(llm.device)
        y = llm.generate(**x, max_new_tokens=1500, do_sample=False)
        t = tok.decode(y[0][x["input_ids"].shape[1]:], skip_special_tokens=True)
        return LLMResult(generations=[[Generation(text=t) for _ in range(n)]])
    async def agenerate_text(self, prompt, n=1, temperature=None, stop=None, callbacks=None):
        return self.generate_text(prompt, n)
    def is_finished(self, response): return True

async def main(path):
    J = Judge(); A = pd.read_csv(path)
    ms = {"faithfulness": Faithfulness(llm=J), "context_precision": LLMContextPrecisionWithReference(llm=J),
          "context_recall": LLMContextRecall(llm=J)}
    for name, m in ms.items():
        col = []
        for r in A.itertuples():
            try:
                col.append(await m.single_turn_ascore(SingleTurnSample(user_input=r.question, response=str(r.answer),
                    reference=str(r.gold_answer), retrieved_contexts=str(r.contexts).split("\n---\n")))
                    if not r.should_abstain else np.nan)
            except Exception as e: col.append(np.nan); print(r.qid, name, type(e).__name__)
        A[name] = col; print(name, np.nanmean(col))
    A.to_csv(path.replace(".csv", "_judged.csv"), index=False)

asyncio.run(main(sys.argv[1]))
