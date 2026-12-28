FROM python:3.11-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir torch==2.12.1 --index-url https://download.pytorch.org/whl/cpu && pip install --no-cache-dir -r requirements.txt
ENV HF_HOME=/opt/hf
RUN python -c "from transformers import AutoModel, AutoTokenizer; n='sentence-transformers/all-MiniLM-L6-v2'; AutoTokenizer.from_pretrained(n); AutoModel.from_pretrained(n)" && chmod -R a+rX /opt/hf && useradd -m projectrunner
COPY calibration.json centers.pt reliability.py bank_api.py fit.py encode.py compare.py probe.pt attention.pt categories.json benchmark.json dashboard.html ./
USER projectrunner
EXPOSE 8771
CMD ["uvicorn","bank_api:app","--host","0.0.0.0","--port","8771"]
