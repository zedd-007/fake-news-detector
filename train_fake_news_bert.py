# Run locally: python train_fake_news_bert.py
# Needs WELFake_Dataset.csv in the same folder. If you run out of GPU memory, lower BATCH.
import os, re
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, f1_score, classification_report
from transformers import (AutoTokenizer, AutoModelForSequenceClassification,
                          Trainer, TrainingArguments)
from onnxruntime.quantization import quantize_dynamic, QuantType
import onnxruntime as ort

MODEL, MAX_LEN, OUT = "bert-base-uncased", 256, "fake_news_model"
BATCH = 8  # use 8 for a 4 GB GPU
print("GPU:", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "NONE - fix PyTorch first")
assert torch.cuda.is_available()

# 1. Load and clean
df = pd.read_csv("WELFake_Dataset.csv").dropna(subset=["text", "label"])
df["text"] = df["title"].fillna("") + ". " + df["text"]
# Remove the "CITY (Reuters) -" tag so the model can't cheat by spotting it
df["text"] = df["text"].str.replace(r"[A-Z][A-Za-z ,./]{0,40}\(Reuters\)\s*-?", "", regex=True)
df["text"] = df["text"].str.replace(r"\breuters\b", "", flags=re.I, regex=True).str.strip()
df = df[df["text"].str.len() > 100].drop_duplicates(subset="text")

# CHECK THIS: read the samples and confirm which number means fake
for value in (0, 1):
    print(f"\n===== label {value} =====")
    for t in df[df.label == value]["text"].sample(3, random_state=1):
        print("-", t[:250])
FAKE_VALUE = int(input("\nWhich label value is FAKE (0 or 1)? "))
df["y"] = (df.label == FAKE_VALUE).astype(int)          # 1 = fake

# 2. Split 80 / 10 / 10
train, temp = train_test_split(df, test_size=0.2, stratify=df.y, random_state=42)
val, test = train_test_split(temp, test_size=0.5, stratify=temp.y, random_state=42)

tok = AutoTokenizer.from_pretrained(MODEL)

class News(Dataset):
    def __init__(self, frame):
        self.enc = tok(frame.text.tolist(), truncation=True, max_length=MAX_LEN,
                       padding="max_length")
        self.y = frame.y.tolist()
    def __len__(self):
        return len(self.y)
    def __getitem__(self, i):
        return {**{k: torch.tensor(v[i]) for k, v in self.enc.items()},
                "labels": torch.tensor(self.y[i])}

def metrics(p):
    pred = p.predictions.argmax(1)
    return {"accuracy": accuracy_score(p.label_ids, pred),
            "f1": f1_score(p.label_ids, pred)}

# 3. Train
model = AutoModelForSequenceClassification.from_pretrained(
    MODEL, num_labels=2, attn_implementation="eager")
args = TrainingArguments(
    output_dir="checkpoints", num_train_epochs=2, learning_rate=2e-5,
    per_device_train_batch_size=BATCH, per_device_eval_batch_size=64,
    weight_decay=0.01, fp16=True, eval_strategy="epoch",
    save_strategy="no", logging_steps=200, report_to="none")
trainer = Trainer(model=model, args=args, train_dataset=News(train),
                  eval_dataset=News(val), compute_metrics=metrics)
trainer.train()

pred = trainer.predict(News(test)).predictions.argmax(1)
print(classification_report(test.y, pred, target_names=["real", "fake"], digits=4))

# 4. Export to ONNX and shrink to 8-bit so it can run on a small server
os.makedirs(OUT, exist_ok=True)
tok.save_pretrained(OUT)
model = model.cpu().eval()

class Logits(torch.nn.Module):
    def __init__(self, m):
        super().__init__()
        self.m = m
    def forward(self, input_ids, attention_mask, token_type_ids):
        return self.m(input_ids=input_ids, attention_mask=attention_mask,
                      token_type_ids=token_type_ids).logits

names = ["input_ids", "attention_mask", "token_type_ids"]
dummy = tok("example", return_tensors="pt")
torch.onnx.export(
    Logits(model), tuple(dummy[n] for n in names), "full.onnx",
    input_names=names, output_names=["logits"], opset_version=17, dynamo=False,
    dynamic_axes={n: {0: "batch", 1: "length"} for n in names} | {"logits": {0: "batch"}})
quantize_dynamic("full.onnx", f"{OUT}/model.onnx", weight_type=QuantType.QInt8)

# 5. Check the small model is still accurate
sess = ort.InferenceSession(f"{OUT}/model.onnx", providers=["CPUExecutionProvider"])
sample = test.sample(min(500, len(test)), random_state=1)
preds = []
for t in sample.text:
    enc = tok(t, truncation=True, max_length=MAX_LEN, return_tensors="np")
    preds.append(sess.run(None, {n: enc[n].astype(np.int64) for n in names})[0].argmax())
print("Quantized accuracy:", accuracy_score(sample.y, preds))
print("Size (MB):", round(os.path.getsize(f"{OUT}/model.onnx") / 1e6))

print("Done. Model saved in", os.path.abspath(OUT))
