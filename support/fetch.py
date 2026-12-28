import requests,pathlib
url="https://huggingface.co/datasets/bitext/Bitext-customer-support-llm-chatbot-training-dataset/resolve/430d1a89bd93bd1fa23c16f29dd53e73f0087443/Bitext_Sample_Customer_Support_Training_Dataset_27K_responses-v11.csv"
r=requests.get(url,timeout=100)
r.raise_for_status()
print(len(r.content),r.content[:180])
pathlib.Path("source.csv").write_bytes(r.content)
