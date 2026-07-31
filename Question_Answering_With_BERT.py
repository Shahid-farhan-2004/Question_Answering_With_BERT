import os
os.environ["HF_TOKEN"]=""
from transformers import BertForQuestionAnswering,BertTokenizer
import torch

model_name="bert-large-uncased-whole-word-masking-finetuned-squad"
tokenizer=BertTokenizer.from_pretrained(model_name)
model=BertForQuestionAnswering.from_pretrained(model_name)

context = """
PyTorch is an open source machine learning framework based on the Torch library, 
used for applications such as computer vision and natural language processing, 
primarily developed by Meta AI.
"""
question = "Who developed PyTorch?"

inputs=tokenizer._encode_plus(question,context,return_tensors="pt")
input_ids=inputs["input_ids"].tolist()[0]

with torch.no_grad():
  outputs=model(**inputs)
  start_scores=outputs.start_logits
  end_scores=outputs.end_logits

start=torch.argmax(start_scores)
end=torch.argmax(end_scores)

answer=tokenizer.convert_tokens_to_string(tokenizer.convert_ids_to_tokens(input_ids[start:end+1]))
print("question:",question)
print("answer:",answer)
